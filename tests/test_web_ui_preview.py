"""Regression probes for the new observation path; no remote services or GPU."""

import base64
from functools import partial
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
from threading import Thread
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
from unittest.mock import patch

from capx.cli.tron2 import EVENT_PREFIX, record_event
from capx.web.dashboard import DashboardHandler
from capx.web.records import AttemptRecorder


def attempt_at(root, name="attempt-001"):
    attempt = root / "batch" / "episodes" / "seed-3" / name
    (attempt / "events").mkdir(parents=True)
    return attempt, AttemptRecorder(attempt, "batch", "seed-3", seed=3, task="unknown-task",
                                    profile="P1", model="recorded-model")


class PreviewHTTPTest(unittest.TestCase):
    def test_cursor_media_and_attempt_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            attempt, first = attempt_at(root)
            _, second = attempt_at(root, "attempt-002")
            old = root / "old" / "episodes" / "seed-3" / "attempt-001"
            old.mkdir(parents=True)
            (old / "latest.jpg").write_bytes(b"old")
            index = 0
            for i in range(103):
                index = record_event(attempt, index, {"type": "note", "text": f"line {i}"}, recorder=first)
            camera = base64.b64encode(b"\xff\xd8jpeg\xff\xd9").decode()
            record_event(attempt, index, {"type": "frame", "jpeg": camera}, recorder=first)
            (attempt / "evaluation").mkdir()
            (attempt / "evaluation" / "short.mp4").write_bytes(b"0123456789")
            first.finish("complete", {"video": "short.mp4", "metrics": [{"key": "never_seen", "value": 0, "unit": "mm"}]})
            second.finish("error", None)
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(DashboardHandler, runs_dir=root))
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                def fetch(path):
                    with urlopen(url + path, timeout=5) as response:
                        return json.load(response)

                rows = fetch("/api/attempts")
                self.assertEqual({r["attemptId"] for r in rows}, {first.ids["attemptId"], second.ids["attemptId"]})
                self.assertEqual({r["state"] for r in rows}, {"complete", "error"})
                a, b = (quote(x.ids["attemptId"], safe="") for x in (first, second))
                p1 = fetch(f"/api/attempts/{a}/events")
                p2 = fetch(f'/api/attempts/{a}/events?after={p1["next"]}')
                events = p1["events"] + p2["events"]
                self.assertEqual([e["seq"] for e in events], list(range(108)))
                self.assertEqual(len(fetch(f"/api/attempts/{b}/events")["events"]), 2)
                self.assertTrue(all(e["attemptId"] == first.ids["attemptId"] for e in events))
                self.assertEqual(events[-2]["data"]["metrics"][0], {"key": "never_seen", "value": 0, "unit": "mm"})
                with urlopen(url + f"/media/{a}/latest.jpg", timeout=5) as frame:
                    self.assertEqual(frame.read(), base64.b64decode(camera))
                with urlopen(Request(url + f"/media/{a}/evaluation/short.mp4",
                                     headers={"Range": "bytes=3-5"}), timeout=5) as movie:
                    self.assertEqual((movie.status, movie.read()), (206, b"345"))
                for path in ("/media/old:seed-3:attempt-001/latest.jpg",
                             f"/media/{a}/evaluation/%2e%2e/%2e%2e/private.mp4"):
                    with self.assertRaises(HTTPError) as err:
                        urlopen(url + path, timeout=5)
                    self.assertEqual(err.exception.code, 404)
                    err.exception.close()
            finally:
                server.shutdown()
                thread.join()
                server.server_close()


class HarnessBoundaryTest(unittest.TestCase):
    def test_same_request_code_and_reward_with_observation(self):
        import requests
        from capx.harness.settings import TrialOptions
        from capx.harness.trial import _run_single_trial
        from capx.llm.client import ModelRequestOptions
        from capx.utils import execution_logger
        from capx.web.dashboard_instrumentation import trace_evaluation

        model_url = "http://127.0.0.1:1/v1/chat/completions"
        expected_code = "print('fixture')"
        code_reply = "```python\n" + expected_code + "\n```"
        args = SimpleNamespace(model="fixture-qwen", server_url=model_url, api_key="test-secret",
                               max_tokens=200, temperature=0.0, reasoning_effort="medium", debug=False,
                               visual_differencing_model=None, visual_differencing_model_server_url=None,
                               visual_differencing_model_api_key=None)
        payloads, executed = [], []

        def reply(url, **request):
            payloads.append(json.loads(request["data"]))
            items = [
                {"id": "fixed", "choices": [{"index": 0, "delta": {"content": code_reply}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}},
            ]
            wire = "".join(f"data: {json.dumps(x)}\n\n" for x in items) + "data: [DONE]\n\n"
            response = requests.Response()
            response.status_code = 200
            response.headers["Content-Type"] = "text/event-stream"
            response.raw = io.BytesIO(wire.encode())
            return response

        class Env:
            low_level_env = object()

            def reset(self, **_):
                return {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": "fixed task"}]}]}, {}

            def step(self, code):
                executed.append(code)
                execution_logger.log_step("fixture tool", "Original diagnostic")
                execution_logger.log_step_update(text="Additional diagnostic")
                return {}, 0.75, True, False, {"sandbox_rc": 0, "stdout": "raw stdout",
                                              "stderr": "", "task_completed": True}

        def run(output, post, observer):
            return _run_single_trial(Env(), 3, args, dict(
                output_dir=str(output), record_video=False, use_oracle_code=False,
                use_visual_feedback=False, use_img_differencing=False, use_parallel_ensemble=False,
                trial_options=TrialOptions(
                    coding_request=ModelRequestOptions(post=post, payload_overrides={
                        "chat_template_kwargs": {"enable_thinking": True}}),
                    observer=observer,
                )), None)

        with tempfile.TemporaryDirectory() as tmp, patch("requests.post", reply):
            root = Path(tmp).resolve()
            results = []
            try:
                for capture in (False, True):
                    output = root / ("on" if capture else "off")
                    output.mkdir()
                    stream = io.StringIO()
                    execution_logger.clear_all_histories()
                    with trace_evaluation(model_url, None, None, ("test-secret",), stream, stream_qwen=True) as (
                        post, _frame, observe
                    ):
                        results.append(run(output, post, observe if capture else None))
                self.assertEqual(payloads[0], payloads[1])
                self.assertEqual(executed, [expected_code, expected_code])
                for field in ("success", "reward", "terminated", "truncated", "sandbox_rc", "task_completed"):
                    self.assertEqual(getattr(results[0], field), getattr(results[1], field))
                events = [json.loads(line[len(EVENT_PREFIX):]) for line in stream.getvalue().splitlines()]
                self.assertEqual([event["type"] for event in events[:3]], ["request", "delta", "reply"])
                steps = [e for e in events if e.get("kind") == "tool.step"]
                self.assertEqual([e["step_index"] for e in steps], [0, 0])
                self.assertEqual(steps[-1]["text"], "Original diagnostic\n\nAdditional diagnostic")
                self.assertNotIn("test-secret", stream.getvalue())
                attempt, recorder = attempt_at(root)
                index = 0
                for event in events:
                    index = record_event(attempt, index, event, recorder=recorder)
                new_events = [json.loads(file.read_text()) for file in sorted(recorder.root.glob("[0-9]*.json"))]
                self.assertEqual([e["kind"] for e in new_events], [
                    "attempt.state", "model.request", "model.delta", "model.response",
                    "execution.started", "tool.step", "tool.step", "execution.finished",
                ])
                self.assertNotIn("test-secret", json.dumps(new_events))
            finally:
                execution_logger.clear_all_histories()


if __name__ == "__main__":
    unittest.main()
