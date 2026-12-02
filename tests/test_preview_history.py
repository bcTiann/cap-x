"""Regression checks for the read-only history source of the React preview."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from capx.web.dashboard_legacy import run_entries
from capx.web.preview_history import history_attempts
from capx.web.records import AttemptRecorder


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def attempt_path(root, batch, trial="v2-M2-seed-003", name="attempt-001"):
    path = root / batch / "episodes" / trial / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_manifest(root, batch, active="attempt-002"):
    selected = f"episodes/v2-M2-seed-003/{active}" if active else None
    write(root / batch / "manifest.json", {
        "run_id": batch, "settings": {"task": "cube-stack"},
        "episodes": [
            {"id": "v2-M2-seed-003", "tier": "M2", "seed": 3, "state": "complete", "active_attempt": selected},
            {"id": "v2-M2-seed-004", "tier": "M2", "seed": 4, "state": "pending", "active_attempt": None},
        ],
    })


def files_digest(root):
    return {path.relative_to(root): sha256(path.read_bytes()).digest()
            for path in root.rglob("*") if path.is_file() and not path.is_symlink()}


class PreviewHistoryTest(TestCase):
    def test_all_attempts_source_namespaces_and_legacy_selections(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            current, archive, other = (root / name / "runs" for name in ("live", "old", "other"))
            batch = "same-batch"
            for folder in (current, archive, other):
                write_manifest(folder, batch)
                first = attempt_path(folder, batch)
                attempt_path(folder, batch, name="attempt-002")
                write(first / "launch_status.json", {"exit_code": 1})
            before = files_digest(archive)
            rows = history_attempts(current, (archive, archive, other, current))
            self.assertEqual(len(rows), 9)
            self.assertEqual(len({row.attempt_id for row in rows}), len(rows))
            for source_rows in ([row for row in rows if row.archived and row.path and row.path.is_relative_to(folder)]
                                for folder in (archive, other)):
                old, selected = source_rows
                self.assertEqual(old.aliases, ())
                self.assertEqual(old.metadata()["state"], "error")
                self.assertEqual(old.metadata()["legacyState"], None)
                self.assertEqual(selected.metadata()["legacyState"], "complete")
                self.assertEqual(selected.aliases, ("tron2:same-batch:v2-M2-seed-003",))
                self.assertEqual(selected.metadata()["task"], "cube-stack")
            self.assertEqual(
                {alias for row in rows if row.source == "archive" for alias in row.aliases},
                {row["id"] for row in run_entries(archive)},
            )
            pending = [row.metadata() for row in rows if row.archived and row.path is None]
            self.assertEqual([row["state"] for row in pending], ["not_started", "not_started"])
            self.assertTrue(all(row["endedAt"] is None and row["elapsedMs"] is None and row["terminal"]
                                for row in pending))
            self.assertEqual(files_digest(archive), before)

    def test_saved_event_pagination_scoring_and_media_boundaries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            archive = root / "archive"
            attempt = attempt_path(archive, "stack")
            write_manifest(archive, "stack", active=attempt.name)
            outputs = attempt / "evaluation"
            trial = outputs / "episode_01" / "trial-data"
            trial.mkdir(parents=True)
            video = trial / "video_combined.mp4"
            video.write_bytes(b"video")
            (attempt / "latest.jpg").write_bytes(b"jpeg")
            (attempt / "controller.log").write_text("internal logs")
            outside = root / "outside.mp4"
            outside.write_bytes(b"outside")
            (outputs / "escape.mp4").symlink_to(outside)
            write(outputs / "results.json", {"model": "Qwen/model", "trials": [{
                "seed": 3, "reward": 0.0, "task_completed": False, "error": None,
                "trial_artifacts": "episode_01/trial-data", "video": "episode_01/trial-data/video_combined.mp4",
            }]})
            write(attempt / "events" / "00000000.json", {
                "type": "request", "request_id": "request-1", "model": "qwen", "body": {"authorization": "secret"},
            })
            for index in range(1, 103):
                write(attempt / "events" / f"{index:08d}.json", {
                    "type": "delta", "request_id": "request-1", "model": "qwen", "content": str(index),
                })
            write(attempt / "events" / "00000103.json", {
                "type": "reply", "request_id": "request-1", "body": {"choices": [{"message": {"content": "done"}}]},
            })
            row = next(row for row in history_attempts(root / "missing", (archive,)) if row.path == attempt)
            first = row.events(-1)
            second = row.events(first["next"])
            events = first["events"] + second["events"]
            self.assertEqual(len(first["events"]), 100)
            self.assertEqual([event["seq"] for event in events], list(range(107)))
            self.assertEqual(Counter(event["kind"] for event in events), {
                "model.request": 1, "model.delta": 102, "model.response": 1,
                "camera.frame": 1, "media.ready": 1, "metrics.recorded": 1,
            })
            self.assertEqual(events[0]["data"]["body"]["authorization"], "[redacted]")
            self.assertEqual(events[-1]["data"]["metrics"], [
                {"key": "reward", "value": 0.0}, {"key": "task_completed", "value": False},
            ])
            self.assertEqual(row.asset(events[-2]["data"]["asset"]), video)
            self.assertEqual(row.metadata()["state"], "complete")
            self.assertEqual(row.events(second["next"]), {"events": [], "next": second["next"]})
            for rejected in ("../outside.mp4", "evaluation/no/../escape.mp4", "evaluation/escape.mp4",
                             "controller.log", str(video)):
                with self.subTest(rejected=rejected):
                    self.assertIsNone(row.asset(rejected))

    def test_standalone_fallback_keeps_trials_and_only_their_media(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            archive = root / "archive"
            attempt = attempt_path(archive, "standalone")
            evaluation = attempt / "evaluation"
            report = {
                "model": "Qwen/model", "task": "cube-lift",
                "trials": [{"trial_artifacts": directory, "reward": reward, "video": f"{directory}/video_combined.mp4"}
                           for directory, reward in (("one", 0), ("two", 1))],
            }
            write(evaluation / "results.json", report)
            for directory in ("one", "two"):
                trial = evaluation / directory
                trial.mkdir()
                (trial / "visual_feedback_00.png").write_bytes(b"png")
                (trial / "video_combined.mp4").write_bytes(b"mp4")
                (trial / "raw_response.sh").write_text("print('preserved')")
                write(trial / "all_responses.json", [{
                    "block_idx": [1], "initial_prompt": [{"role": "user", "content": "stored prompt"}],
                    "decision": "initial",
                }])
            selected = history_attempts(root / "missing", evaluation_dir=evaluation)
            self.assertEqual(len(selected), 2)
            second = selected[1]
            self.assertEqual(second.aliases, ("capx:recorded:trial-2",))
            events = second.events(-1)["events"]
            requested, generated = (next(event for event in events if event["kind"] == kind)
                                    for kind in ("model.request", "model.response"))
            self.assertEqual(requested["data"]["request_id"], generated["data"]["request_id"])
            self.assertIn("preserved", generated["data"]["body"]["choices"][0]["message"]["content"])
            self.assertEqual(second.asset("two/video_combined.mp4"), evaluation / "two/video_combined.mp4")
            self.assertIsNone(second.asset("one/video_combined.mp4"))
            self.assertEqual(second.metadata()["state"], "complete")
            self.assertEqual(second.metadata()["elapsedMs"], None)
            deduped = history_attempts(root / "missing", (archive,), evaluation)
            self.assertEqual(len(deduped), 2)
            self.assertEqual(deduped[0].aliases, ("capx:recorded:trial-1",))
            self.assertEqual(deduped[1].source, "standalone")
            outside = root / "outside-results"
            outside.mkdir()
            (outside / "results.json").symlink_to(evaluation / "results.json")
            self.assertEqual(history_attempts(root / "missing", evaluation_dir=outside), [])

    def test_recovered_native_attempt_exposes_result_and_video_at_stable_cursors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            attempt = attempt_path(root, "recovered")
            recorder = AttemptRecorder(attempt, "recovered", "v2-M2-seed-003", seed=3,
                                       task="cube-stack", profile="M2", model="Qwen/model")
            recorder.emit("log.message", text="Last message before losing the connection.")
            recorder.finish("unknown", None, reason="connection_lost")
            data = attempt / "data/evaluation"
            write(data / "results.json", {"trials": [{
                "seed": 3, "reward": 0, "task_completed": False, "video": "combined.mp4",
            }]})
            (data / "combined.mp4").write_bytes(b"video")
            (attempt / "evaluation").symlink_to("data/evaluation", target_is_directory=True)
            entry, = history_attempts(root)
            page = entry.events(2, limit=1, terminal=True)
            sequel = entry.events(page["next"], limit=1, terminal=True)
            self.assertEqual([(e["seq"], e["kind"]) for e in page["events"] + sequel["events"]], [
                (3, "media.ready"), (4, "metrics.recorded"),
            ])
            self.assertEqual(entry.asset(page["events"][0]["data"]["asset"]), data / "combined.mp4")
            self.assertEqual(entry.events(sequel["next"], terminal=True)["events"], [])
            self.assertEqual(len(list((attempt / "web-v1").glob("000*.json"))), 3)

    def test_prefers_native_archive_events_and_validates_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            archive = root / "archive"
            attempt = attempt_path(archive, "native")
            recorder = AttemptRecorder(attempt, "native", "v2-M2-seed-003", seed=3,
                                       task="cube-stack", profile="M2", model="Qwen/model")
            recorder.emit("log.message", text="native event")
            recorder.finish("complete", {"reward": 0})
            write(attempt / "events" / "00000000.json", {"type": "note", "text": "old event"})
            row, = history_attempts(root / "missing", (archive,))
            events = row.events(-1)["events"]
            self.assertEqual(events[1]["data"], {"text": "native event"})
            self.assertEqual({event["attemptId"] for event in events}, {row.attempt_id})
            self.assertEqual(row.metadata()["state"], "complete")
            self.assertIsInstance(row.metadata()["elapsedMs"], int)
