"""Tool image persistence and transfer for the React preview."""

import base64
from contextlib import redirect_stdout
from functools import partial
from hashlib import sha256
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from capx.cli.tron2_episode import PREFIX, forward, tool_attachment_publisher
from capx.web.dashboard_instrumentation import trace_evaluation
from capx.web.dashboard import DashboardHandler
from capx.web.preview_history import history_attempts
from capx.web.records import AttemptRecorder
from capx.web.tool_attachments import (
    WIRE_PREFIX, attachment_line, receive_attachment, recover_attachments, store_tool_images,
)


# A valid one-pixel PNG keeps the persistence regression independent of GPU/PIL.
PNG_BASE64 = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42m"
              "P8/x8AAwMCAO+jV2kAAAAASUVORK5CYII=")
PNG = base64.b64decode(PNG_BASE64)
NAME = f"{sha256(PNG).hexdigest()}.png"
TRIAL = "v2-M2-seed-003"
ATTEMPT = "tools:v2-M2-seed-003:attempt-001"


def recorded_attempt(root):
    output = root / "tools" / "episodes" / TRIAL / "attempt-001"
    output.mkdir(parents=True)
    return output, AttemptRecorder(output, "tools", TRIAL, seed=3, task="cube-stack", profile="M2", model="fixture")


class ToolAttachmentsTest(unittest.TestCase):
    def test_binary_storage_rejects_foreign_ref_and_bad_wire_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sender = root / "send"
            receiver = root / "receive"
            sender.mkdir()
            receiver.mkdir()
            self.assertEqual(store_tool_images(sender, [
                PNG_BASE64, "data:image/png;base64," + PNG_BASE64, "file:///tmp/example.png",
                "data:image/svg+xml;base64," + PNG_BASE64, f"attachments/../{NAME}",
            ]), [NAME])
            self.assertEqual((sender / "attachments" / NAME).read_bytes(), PNG)
            wire = attachment_line(sender, NAME)
            self.assertFalse(receive_attachment(receiver, wire.replace(NAME, "0" * 64 + ".png")))
            self.assertFalse(receive_attachment(receiver, wire.replace(NAME, "../" + NAME)))
            self.assertTrue(receive_attachment(receiver, wire))
            self.assertTrue(receive_attachment(receiver, wire))
            self.assertEqual(list((receiver / "attachments").iterdir()), [receiver / "attachments" / NAME])
            (receiver / "attachments" / NAME).unlink()
            recover_attachments(sender, receiver)
            self.assertEqual((receiver / "attachments" / NAME).read_bytes(), PNG)

    def test_supervisor_sends_image_once_and_json_frames_stay_small(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            worker = root / "worker"
            worker.mkdir()
            output, recorder = recorded_attempt(root)
            stream = io.StringIO()
            with trace_evaluation("http://127.0.0.1:1", None, None, ("fixture-secret",),
                                  stream, attachment_root=worker) as (_, _, observe):
                observe("tool.step", step_id="step", status="running", images=[PNG_BASE64], text="fixture-secret")
                observe("tool.step", step_id="step", status="complete", images=[PNG_BASE64])
            self.assertNotIn(PNG_BASE64, stream.getvalue())
            self.assertNotIn("fixture-secret", stream.getvalue())
            self.assertIn(f"attachments/{NAME}", stream.getvalue())
            stream.seek(0)
            wire = io.StringIO()
            with redirect_stdout(wire):
                forward(stream, None, publish_attachments=tool_attachment_publisher(worker))
            lines = wire.getvalue().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertTrue(lines[0].startswith(WIRE_PREFIX))
            self.assertTrue(receive_attachment(output, lines[0]))
            for line in lines[1:]:
                self.assertTrue(line.startswith(PREFIX))
                recorder.capture(json.loads(line[len(PREFIX):]))
            events = [json.loads((recorder.root / f"{n:08d}.json").read_text()) for n in (1, 2)]
            for event in events:
                self.assertEqual(event["data"]["images"], [f"/media/{quote(ATTEMPT, safe='')}/attachments/{NAME}"])
                self.assertNotIn(PNG_BASE64, json.dumps(event))

    def test_downloaded_log_recovers_unseen_updates_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            attempt, recorder = recorded_attempt(root)
            started = {"type": "observation", "kind": "tool.step", "attempt_id": ATTEMPT,
                       "step_id": "step", "status": "started"}
            complete = {**started, "status": "succeeded", "images": [f"attachments/{NAME}"]}
            foreign = {**complete, "attempt_id": "other:episode:attempt-001"}
            recorder.capture(started)
            store_tool_images(attempt, [PNG_BASE64])
            log = attempt / "dashboard-events.log"
            log.write_text("".join(PREFIX + json.dumps(event) + "\n" for event in (started, foreign, complete)))
            recorder.recover_tool_steps(log)
            recorder.recover_tool_steps(log)
            self.assertEqual(recorder.seq, 3)
            event = json.loads((recorder.root / "00000002.json").read_text())
            self.assertEqual(event["data"]["status"], "succeeded")
            self.assertEqual(event["data"]["images"], [f"/media/{quote(ATTEMPT, safe='')}/attachments/{NAME}"])

    def test_preview_limits_media_to_the_named_attempt_and_rewrites_archive_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            archive, live = root / "archive", root / "live"
            path, recorder = recorded_attempt(archive)
            other, _ = recorded_attempt(live)
            recorder.capture({"type": "observation", "kind": "tool.step", "tool_name": "observe_object",
                              "images": [PNG_BASE64], "text": "observed image"})
            entry, = history_attempts(root / "missing", (archive,))
            image, = entry.events(0)["events"][0]["data"]["images"]
            self.assertEqual(image, f"/media/{quote(entry.attempt_id, safe='')}/attachments/{NAME}")
            self.assertEqual(entry.asset(f"attachments/{NAME}"), path / "attachments" / NAME)
            self.assertIsNone(entry.asset(f"attachments/../attachments/{NAME}"))
            symlink = other / "attachments"
            symlink.symlink_to(path / "attachments", target_is_directory=True)
            handler = partial(DashboardHandler, runs_dir=live, archive_roots=(archive,))
            with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                base = f"http://127.0.0.1:{server.server_port}"
                try:
                    request = Request(base + image, headers={"Range": "bytes=0-7"})
                    with urlopen(request, timeout=5) as response:
                        self.assertEqual((response.status, response.read()), (206, PNG[:8]))
                        self.assertEqual(response.headers["Content-Type"], "image/png")
                    for invalid in (f"/media/{quote(ATTEMPT, safe='')}/attachments/{NAME}",
                                    image.replace("attachments/", "attachments/%2e%2e/attachments/"),
                                    image.replace(NAME, "missing.png")):
                        with self.assertRaises(HTTPError) as failure:
                            urlopen(base + invalid, timeout=5)
                        self.assertEqual(failure.exception.code, 404)
                        failure.exception.close()
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    unittest.main()
