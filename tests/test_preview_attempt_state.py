"""Lifecycle projection regressions for the read-only preview."""

from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from urllib.parse import quote
from urllib.request import urlopen

from capx.cli.tron2_lifecycle import PreviewAttempt
from capx.web.attempt_state import project_attempt
from capx.web.dashboard import DashboardHandler
from capx.web.records import AttemptRecorder, write_record


NOW = datetime(2026, 12, 2, 6, 0, tzinfo=timezone.utc)
START = NOW - timedelta(seconds=60)
END = START + timedelta(seconds=25)
ID = "batch:seed-003:attempt-001"
SCORE = {"seed": 3, "reward": 0, "task_completed": False, "error": None}


class AttemptStateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "attempt-001"
        self.path.mkdir()
        self.row = {"attemptId": ID, "state": "running", "startedAt": START.isoformat()}

    def write(self, name, fields):
        dest = self.path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_record(dest, fields)

    def state(self, **options):
        return project_attempt(self.row, self.path, now=NOW, **options)

    def test_worker_exit_and_scored_zero_complete(self):
        self.write("launch_status.json", {"exit_code": 0, "ended_at": END.isoformat()})
        self.write("evaluation/results.json", {"trials": [SCORE]})
        view = self.state()
        self.assertEqual((view["state"], view["active"], view["elapsedMs"]), ("complete", False, 25000))
        self.assertEqual(view["endedAt"], END.isoformat())

    def test_partial_result_after_successful_exit_stays_unconfirmed(self):
        self.write("launch_status.json", {"exit_code": 0, "ended_at": END.isoformat()})
        self.write("evaluation/results.json", {"trials": [{"seed": 3}]})
        view = self.state()
        self.assertEqual((view["state"], view["active"]), ("unknown", False))
        self.assertIsNone(view["endedAt"])

    def test_nonzero_exit_freezes_even_if_next_attempt_exists(self):
        self.write("launch_status.json", {"exit_code": 31, "ended_at": END.isoformat()})
        result = self.state(replaced=True)
        self.assertEqual((result["state"], result["active"], result["elapsedMs"]), ("error", False, 25000))
        self.assertIn("31", result["statusDetail"])

    def test_explicit_stop_and_error_are_retained(self):
        self.write("launch_status.json", {"exit_code": 1, "ended_at": END.isoformat()})
        for state in ("interrupted", "cancelled"):
            with self.subTest(state=state):
                self.row["state"] = state
                self.assertEqual(self.state(replaced=True)["state"], state)
        self.row.update(state="error", reason="download_failed")
        self.assertIn("downloaded", self.state(replaced=True)["statusDetail"])

    def test_replaced_without_conclusive_old_terminal_evidence(self):
        self.assertEqual(self.state(replaced=True)["state"], "replaced")
        self.assertEqual(self.state()["state"], "unknown")
        self.assertIsNone(self.state()["elapsedMs"])

    def test_old_progress_freezes_without_claiming_error(self):
        events = self.path / "events"
        events.mkdir()
        write_record(events / "00000000.json", {"type": "note"})
        progress = NOW - timedelta(seconds=180)
        os.utime(events, (progress.timestamp(), progress.timestamp()))
        self.row["startedAt"] = (progress - timedelta(seconds=33)).isoformat()
        state = self.state()
        self.assertEqual((state["state"], state["active"], state["elapsedMs"]), ("unknown", False, 33000))
        with (self.path / "latest.jpg").open("wb") as output:
            output.write(b"frame")
        fresh = NOW - timedelta(seconds=15)
        os.utime(self.path / "latest.jpg", (fresh.timestamp(), fresh.timestamp()))
        state = self.state()
        self.assertEqual((state["state"], state["active"]), ("running", True))

    def test_queue_without_held_lock_is_closed_even_when_pid_is_alive(self):
        attempt = PreviewAttempt(self.path, "batch", "seed-003", seed=3, task="lift",
                                 profile="M2", model="fixture")
        self.addCleanup(attempt.finish, "cancelled")
        self.row = attempt.recorder.meta.copy()
        view = project_attempt(self.row, self.path)
        self.assertEqual((view["state"], view["active"], view["elapsedMs"]), ("queued", True, None))
        # Reuse the captured nonterminal record to model an abrupt lease release.
        attempt.finish("cancelled")
        view = project_attempt(self.row, self.path)
        self.assertEqual((view["state"], view["active"]), ("not_started", False))

    def test_stale_heartbeat_while_lock_held_is_unknown(self):
        attempt = PreviewAttempt(self.path, "batch", "seed-003", seed=3, task="lift",
                                 profile="M2", model="fixture")
        self.addCleanup(attempt.finish, "cancelled")
        future = datetime.now(timezone.utc) + timedelta(minutes=1)
        self.assertEqual(project_attempt(attempt.recorder.meta, self.path, now=future)["state"], "unknown")

    def test_finishing_uses_worker_exit_time_and_freezes(self):
        attempt = PreviewAttempt(self.path, "batch", "seed-003", seed=3, task="lift",
                                 profile="M2", model="fixture")
        self.addCleanup(attempt.finish, "cancelled")
        attempt.transition("running")
        attempt.transition("finishing")
        view = project_attempt(attempt.recorder.meta, self.path)
        self.assertEqual((view["state"], view["active"]), ("finishing", True))
        self.assertEqual(view["elapsedMs"], attempt.recorder.meta["elapsedMs"])
        self.assertIsNone(view["endedAt"])


class SharedStatusHTTPTest(unittest.TestCase):
    def test_same_projected_state_and_clock_across_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            first = root / "batch/episodes/seed-003/attempt-001"
            second = first.with_name("attempt-002")
            first.mkdir(parents=True)
            second.mkdir()
            original = AttemptRecorder(first, "batch", "seed-003", seed=3, task="lift", profile="M2", model="fixture")
            AttemptRecorder(second, "batch", "seed-003", seed=3, task="lift", profile="M2", model="fixture")
            write_record(first / "launch_status.json", {"exit_code": 1, "ended_at": datetime.now(timezone.utc).isoformat()})
            with ThreadingHTTPServer(("127.0.0.1", 0), partial(DashboardHandler, runs_dir=root)) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                base = f"http://127.0.0.1:{server.server_port}"
                try:
                    def read(path):
                        with urlopen(base + path, timeout=5) as response:
                            return json.load(response)

                    identifier = original.ids["attemptId"]
                    path = "/api/attempts/" + quote(identifier, safe="")
                    listed = next(row for row in read("/api/attempts") if row["attemptId"] == identifier)
                    detail = read(path)
                    events = read(path + "/events")
                    for field in ("state", "active", "statusDetail", "endedAt", "elapsedMs"):
                        self.assertEqual(listed[field], detail[field])
                        self.assertEqual(listed[field], events[field])
                    self.assertEqual(listed["state"], "error")
                    self.assertTrue(listed["terminal"])
                    self.assertIsInstance(listed["elapsedMs"], int)
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    unittest.main()
