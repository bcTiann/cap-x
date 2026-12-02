"""Stage 3 immutable observations and bounded historical media projection."""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from capx.web.preview_history import history_attempts
from capx.web.records import AttemptRecorder


PNG = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42m"
       "P8/x8AAwMCAO+jV2kAAAAASUVORK5CYII=")
JPEG_A = b"\xff\xd8\xffcurrent-preview-a\xff\xd9"
JPEG_B = b"\xff\xd8\xffcurrent-preview-b\xff\xd9"


def make_attempt(root):
    path = root / "runs/batch/episodes/seed-003/attempt-001"
    path.mkdir(parents=True)
    return path, AttemptRecorder(path, "batch", "seed-003", seed=3, task="cube-stack",
                                 profile="M2", model="fixture")


class PreviewObservationTest(TestCase):
    def test_camera_snapshots_do_not_change_when_latest_frame_is_replaced(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path, recorder = make_attempt(root)
            (path / "latest.jpg").write_bytes(JPEG_A)
            recorder.capture({"type": "frame", "round": 1, "phase": "initial_observation"})
            recorder.last_frame = float("-inf")
            (path / "latest.jpg").write_bytes(JPEG_B)
            recorder.capture({"type": "frame"})
            entry, = history_attempts(root / "runs")
            first, second = entry.events(0)["events"]
            self.assertEqual(first["data"]["round"], 1)
            self.assertNotIn("round", second["data"])
            self.assertEqual(first["data"]["asset"], second["data"]["asset"])
            self.assertEqual(entry.asset(first["data"]["snapshotAsset"]).read_bytes(), JPEG_A)
            self.assertEqual(entry.asset(second["data"]["snapshotAsset"]).read_bytes(), JPEG_B)
            self.assertEqual(entry.asset("latest.jpg").read_bytes(), JPEG_B)

    def test_structured_request_saves_current_input_excluding_probe_and_prior_messages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path, recorder = make_attempt(root)
            def message(data):
                return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data}}]}
            earlier = "data:image/jpeg;base64," + base64.b64encode(JPEG_A).decode()
            current = "data:image/png;base64," + PNG
            model_event = {"type": "request", "body": {"messages": [message(earlier), message(current)]},
                           "request_id": "first", "round": 1, "phase": "coding", "purpose": "coding"}
            recorder.capture({**model_event, "purpose": "vision_probe"})
            recorder.capture(model_event)
            recorder.capture({**model_event, "request_id": "repeated"})
            recorder.capture({"type": "observation", "kind": "round.phase", "phase": "execution", "round": 1})
            files = list((path / "attachments").iterdir())
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].read_bytes(), base64.b64decode(PNG))
            entry, = history_attempts(root / "runs")
            events = entry.events(0)["events"]
            observation, = [event for event in events if event["kind"] == "observation.frame"]
            self.assertEqual(observation["data"]["phase"], "initial_observation")
            self.assertEqual(entry.asset(observation["data"]["asset"]), files[0])
            self.assertEqual(events[-1]["kind"], "round.phase")
            original_request = [event for event in events if event["kind"] == "model.request"][1]
            self.assertEqual(original_request["data"]["body"], model_event["body"])

    def test_finalized_native_replay_exposes_turn_clips_without_changing_original_cursor(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path, recorder = make_attempt(root)
            evaluation = path / "evaluation"
            media = evaluation / "episode_01"
            media.mkdir(parents=True)
            trial = {"trial_artifacts": "episode_01", "reward": 1, "task_completed": True,
                     "video": "episode_01/video_combined.mp4"}
            (evaluation / "results.json").write_text(json.dumps({"trials": [trial]}))
            for name in ("video_combined.mp4", "video_turn_00.mp4", "video_turn_00_wrist.mp4",
                         "visual_feedback_00.png", "visual_feedback_01.png"):
                (media / name).write_bytes(b"fixture")
            recorder.finish("complete", trial)
            native_count = recorder.seq
            entry, = history_attempts(root / "runs")
            before = entry.events(-1, limit=native_count)
            tail = entry.events(before["next"], limit=2)
            end = entry.events(tail["next"], limit=2)
            self.assertEqual([e["seq"] for e in tail["events"] + end["events"]],
                             list(range(native_count, native_count + 4)))
            self.assertEqual([e["data"]["turn"] for e in tail["events"]], [1, 1])
            self.assertEqual([e["data"]["sourceId"] for e in tail["events"]], ["simulation", "wrist"])
            self.assertEqual(end["events"][0]["data"]["round"], 1)
            self.assertNotIn("round", end["events"][1]["data"])
            self.assertEqual(entry.events(end["next"])["events"], [])
            self.assertEqual(len(list(recorder.root.glob("000*.json"))), native_count)
