"""TRON2 dashboard producer lifecycle tests with no simulator, SSH, or GPU."""

from contextlib import contextmanager, redirect_stdout
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Lock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from capx.cli import tron2, tron2_episode
from capx.cli.tron2_lifecycle import PreviewAttempt
from capx.web.dashboard_contract import DASHBOARD_PORT, dashboard_identity


def metadata(attempt):
    return json.loads((attempt / "web-v1" / "attempt.json").read_text())


def attempt_states(attempt):
    records = sorted((attempt / "web-v1").glob("[0-9]*.json"))
    events = [json.loads(path.read_text()) for path in records]
    return [item["data"]["state"] for item in events if item["kind"] == "attempt.state"]


def finalized_result(attempt):
    output = attempt / "evaluation"
    output.mkdir(parents=True)
    (output / "video.mp4").write_bytes(b"fixture video")
    (output / "results.json").write_text(json.dumps({
        "verified_vision_endpoints": ["coding"],
        "trials": [{"seed": 3, "error": None, "video_error": None, "video_frames": 99,
                    "video": "video.mp4", "task_completed": False, "reward": 0}],
    }))


def available_lock(attempt):
    with (attempt / "web-v1" / "owner.lock").open() as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


class AttemptLifecycleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "batch"
        self.root.mkdir()
        self.episode = self.new_episode("seed-3", 3)
        self.manifest = {
            "settings": {
                **dict.fromkeys(("repo", "python", "vendor", "runtime", "sdk", "fixture"), "/fixture"),
                "blocks": 8,
                "jitter": 0,
            },
            "remote_root": "/remote-batch",
            "episodes": [self.episode],
        }
        self.sim = Mock()
        self.sim.command.side_effect = lambda command: command

    @staticmethod
    def new_episode(identifier, seed):
        return {"id": identifier, "tier": "M2", "variant": "v2", "seed": seed,
                "state": "pending", "active_attempt": None}

    def attempt(self, index=1):
        return self.root / "episodes" / self.episode["id"] / f"attempt-{index:03d}"

    def launch(self, **options):
        return tron2.run_episode(
            self.sim, self.root, self.manifest, self.episode, 12345, 0, None, "auto",
            vdm_model=None, source_provenance={}, reuse_verified_vision=False,
            manifest_lock=Lock(), **options,
        )

    def test_heartbeat_across_silent_work_and_terminal_release(self):
        attempt = self.attempt()
        attempt.mkdir(parents=True)
        owner_path = attempt / "web-v1" / "owner.json"
        with patch("capx.cli.tron2_lifecycle.HEARTBEAT_SECONDS", 0.01):
            preview = PreviewAttempt(attempt, self.root.name, self.episode["id"], seed=3,
                                     task="cube-lift", profile="M2", model="fixture")
            try:
                first = json.loads(owner_path.read_text())
                self.assertFalse(available_lock(attempt))
                self.assertEqual(first["phase"], "queued")
                self.assertEqual(first["attemptId"], metadata(attempt)["attemptId"])
                deadline = time.monotonic() + 1
                while time.monotonic() < deadline and json.loads(owner_path.read_text()) == first:
                    time.sleep(0.01)
                subsequent = json.loads(owner_path.read_text())
                self.assertGreater(subsequent["heartbeatAt"], first["heartbeatAt"])
                self.assertEqual(subsequent["ownerId"], first["ownerId"])
                preview.transition("running")
                preview.transition("finishing")
                preview.transition("running")
                self.assertEqual(json.loads(owner_path.read_text())["phase"], "finishing")
            finally:
                preview.finish("interrupted", reason="cancelled")
        self.assertTrue(available_lock(attempt))
        self.assertEqual(attempt_states(attempt), ["queued", "running", "finishing", "interrupted"])

    def test_hard_process_exit_releases_lease_without_rewriting_history(self):
        attempt = self.attempt()
        attempt.mkdir(parents=True)
        script = """
from pathlib import Path
import sys
from threading import Event
from capx.cli.tron2_lifecycle import PreviewAttempt
from capx.web.dashboard_contract import DASHBOARD_PORT, dashboard_identity

attempt = Path(sys.argv[1])
preview = PreviewAttempt(attempt, "batch", "seed-3", seed=3,
                         task="cube-lift", profile="M2", model="fixture")
preview.transition("running")
Event().wait()
"""
        process = subprocess.Popen([sys.executable, "-c", script, str(attempt)])
        try:
            owner_path = attempt / "web-v1" / "owner.json"
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and process.poll() is None:
                if owner_path.is_file() and json.loads(owner_path.read_text())["phase"] == "running":
                    break
                time.sleep(0.01)
            self.assertEqual(metadata(attempt)["state"], "running")
            self.assertEqual(json.loads(owner_path.read_text())["pid"], process.pid)
            self.assertFalse(available_lock(attempt))
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
        self.assertTrue(available_lock(attempt))
        self.assertEqual(attempt_states(attempt), ["queued", "running"])

    def test_batch_bootstrap_failure_ends_all_visible_queued_attempts(self):
        second = self.new_episode("seed-4", 4)
        self.manifest["episodes"].append(second)
        attempts = [self.attempt(), self.root / "episodes" / "seed-4" / "attempt-001"]

        def fail_dashboard(*_, **kwargs):
            self.assertEqual([metadata(attempt)["state"] for attempt in attempts], ["queued", "queued"])
            self.assertTrue(all(not available_lock(attempt) for attempt in attempts))
            raise OSError("route unavailable")

        args = SimpleNamespace(record_dashboard=True, dashboard_port=DASHBOARD_PORT, legacy_dashboard=False)
        with patch.object(tron2, "dashboard", side_effect=fail_dashboard):
            with self.assertRaisesRegex(OSError, "route unavailable"):
                tron2.run(self.root, self.manifest, args)
        self.assertEqual([metadata(attempt)["state"] for attempt in attempts], ["error", "error"])
        self.assertTrue(all(available_lock(attempt) for attempt in attempts))

    def test_ssh_spawn_failure_has_terminal_attempt(self):
        with patch.object(tron2.subprocess, "Popen", side_effect=OSError("spawn failed")) as spawn:
            with self.assertRaisesRegex(OSError, "spawn failed"):
                self.launch()
        self.assertIn("--web-ui-forward-only", spawn.call_args.args[0])
        self.assertEqual(attempt_states(self.attempt()), ["queued", "error"])
        self.assertTrue(available_lock(self.attempt()))

    @staticmethod
    def channel(*states, returncode=0):
        wire = "".join(f"{tron2_episode.STATE_PREFIX}{state}\n" for state in states).encode()
        process = Mock(returncode=returncode)
        process.stdin = io.BytesIO()
        process.stdout = io.BytesIO(wire)
        process.communicate.return_value = (b"", None)
        return process

    def test_zero_reward_is_complete_only_after_result_download(self):
        process = self.channel("running", "finishing")

        def download(_sim, _remote, attempt):
            self.assertEqual(metadata(attempt)["state"], "finishing")
            self.assertFalse(available_lock(attempt))
            finalized_result(attempt)
            (attempt / "launch_status.json").write_text('{"exit_code":0}')

        with patch.object(tron2.subprocess, "Popen", return_value=process), patch.object(
            tron2, "download", side_effect=download,
        ):
            self.assertEqual(self.launch(), ("coding",))
        self.assertEqual(attempt_states(self.attempt()), ["queued", "running", "finishing", "complete"])
        self.assertTrue(available_lock(self.attempt()))
        self.assertEqual(self.episode["state"], "complete")

    def test_failed_download_releases_owner_and_records_error(self):
        process = self.channel("running", "finishing")
        with patch.object(tron2.subprocess, "Popen", return_value=process), patch.object(
            tron2, "download", side_effect=OSError("transfer failed"),
        ):
            with self.assertRaisesRegex(OSError, "transfer failed"):
                self.launch()
        self.assertEqual(attempt_states(self.attempt()), ["queued", "running", "finishing", "error"])
        self.assertTrue(available_lock(self.attempt()))

    def test_connection_loss_without_worker_exit_is_unconfirmed(self):
        process = self.channel("running", returncode=255)
        with patch.object(tron2.subprocess, "Popen", return_value=process), patch.object(
            tron2, "download",
        ):
            self.launch()
        record = metadata(self.attempt())
        self.assertEqual(attempt_states(self.attempt()), ["queued", "running", "unknown"])
        self.assertEqual(record["reason"], "connection_lost")
        self.assertNotIn("endedAt", record)
        self.assertTrue(available_lock(self.attempt()))

    def test_cancellation_closes_ssh_stdin_and_records_interrupted(self):
        process = self.channel("running")
        stdin = process.stdin

        def cancel(_stream, _stop):
            yield f"{tron2_episode.STATE_PREFIX}running\n".encode()
            raise KeyboardInterrupt

        with patch.object(tron2.subprocess, "Popen", return_value=process), patch.object(
            tron2, "download",
        ), patch.object(tron2, "episode_lines", cancel):
            with self.assertRaises(KeyboardInterrupt):
                self.launch()
        self.assertTrue(stdin.closed)
        self.assertEqual(attempt_states(self.attempt()), ["queued", "running", "finishing", "interrupted"])
        self.assertTrue(available_lock(self.attempt()))

    def test_resume_salvages_previous_complete_result_without_running_again(self):
        old = self.attempt()
        old.mkdir(parents=True)
        old.joinpath("untouched.txt").write_text("archive")
        self.episode["active_attempt"] = old.relative_to(self.root).as_posix()

        def recover(_sim, _remote, target):
            self.assertEqual(target, old)
            finalized_result(old)
            (old / "launch_status.json").write_text('{"exit_code":0}')

        with patch.object(tron2, "download", side_effect=recover), patch.object(
            tron2.subprocess, "Popen",
        ) as spawn:
            self.assertEqual(self.launch(), ())
        spawn.assert_not_called()
        self.assertEqual(old.joinpath("untouched.txt").read_text(), "archive")
        self.assertEqual(self.episode["active_attempt"], old.relative_to(self.root).as_posix())
        self.assertEqual(attempt_states(self.attempt(2)), ["queued", "interrupted"])

    def test_explicit_recording_opt_out_preserves_uninstrumented_launch(self):
        with patch.object(tron2.subprocess, "Popen", return_value=self.channel()) as spawn, patch.object(
            tron2, "download",
        ):
            self.launch(record_dashboard=False)
        command = spawn.call_args.args[0]
        self.assertNotIn("--web-ui-forward-only", command)
        self.assertNotIn("--web-ui-preview", command)
        self.assertFalse((self.attempt() / "web-v1").exists())

    def test_standalone_preview_records_local_result_with_media_alias(self):
        attempt = self.attempt()
        args = SimpleNamespace(
            attempt=attempt, repo=self.root, wait_for_gpu=False,
            web_ui_preview=True, web_ui_forward_only=False,
            tier="M2", task="cube-lift", variant="v2", seed=3, blocks=8, jitter=0,
            vdm_model=None, vdm_port=0, model="fixture", model_port=12345,
            gpu="0", runtime=self.root, python=Path("/fixture"), sdk=Path("/fixture"),
            vendor=Path("/fixture"), fixture=Path("/fixture"), reuse_verified_vision=False,
        )

        @contextmanager
        def reserve(*_args, **_options):
            yield "0"

        def start(_command, **options):
            self.assertEqual(options["env"]["CAPX_WEB_V1"], "1")
            finalized_result(attempt / "data")
            return Mock(returncode=0, poll=Mock(return_value=0))

        with patch.object(tron2_episode, "reserve_gpu", reserve), patch.object(
            tron2_episode.subprocess, "Popen", side_effect=start,
        ):
            self.assertEqual(tron2_episode.run(args), 0)
        self.assertEqual(attempt_states(attempt), ["queued", "running", "finishing", "complete"])
        self.assertTrue(available_lock(attempt))
        self.assertEqual((attempt / "evaluation" / "video.mp4").read_bytes(), b"fixture video")
        self.assertIn("ended_at", json.loads((attempt / "launch_status.json").read_text()))


    def test_recording_switch_only_changes_remote_observation_environment(self):
        def worker(label, forward_only):
            attempt = self.root / label
            args = SimpleNamespace(
                attempt=attempt, repo=self.root, wait_for_gpu=False, web_ui_preview=False,
                web_ui_forward_only=forward_only, web_ui_attempt_id="batch:seed-3:attempt-001",
                tier="M2", task="cube-stack", variant="v2", seed=3, blocks=8, jitter=0.02,
                vdm_model=None, vdm_port=0, model=tron2.MODEL, model_port=12345,
                gpu="0", runtime=self.root, python=Path("/fixture"), sdk=Path("/fixture"),
                vendor=Path("/fixture"), fixture=Path("/fixture"), reuse_verified_vision=True,
            )

            @contextmanager
            def reserve(*_args, **_options):
                yield "0"

            with patch.dict(os.environ, {"CAPX_WEB_V1": "1", "CAPX_WEB_ATTEMPT_ID": "stale"}), patch.object(
                tron2_episode, "reserve_gpu", reserve,
            ), patch.object(tron2_episode.subprocess, "Popen",
                            return_value=Mock(returncode=0, poll=Mock(return_value=0))) as start:
                self.assertEqual(tron2_episode.run(args), 0)
            command = start.call_args.args[0]
            env = start.call_args.kwargs["env"]
            self.assertEqual(command[command.index("--model") + 1], tron2.MODEL)
            self.assertEqual(command[command.index("--max-tokens") + 1], "8192")
            self.assertEqual(command[command.index("--thinking-mode") + 1], "thinking_on")
            return [item.replace(str(attempt), "$ATTEMPT") for item in command], env

        on_command, on_env = worker("record", True)
        off_command, off_env = worker("baseline", False)
        self.assertEqual(on_command, off_command)
        self.assertEqual(on_env.pop("CAPX_WEB_V1"), "1")
        self.assertEqual(on_env.pop("CAPX_WEB_ATTEMPT_ID"), "batch:seed-3:attempt-001")
        self.assertEqual(on_env, off_env)

    def test_retry_keeps_failed_id_and_reports_new_attempt_url(self):
        failed = self.attempt()
        failed.mkdir(parents=True)
        old_status = failed / "launch_status.json"
        old_status.write_text('{"exit_code": 1, "reason": "evaluation_failed"}')
        self.episode["active_attempt"] = failed.relative_to(self.root).as_posix()

        def download(_sim, _remote, attempt):
            if attempt != failed:
                finalized_result(attempt)
                (attempt / "launch_status.json").write_text('{"exit_code": 0}')

        with redirect_stdout(io.StringIO()) as out, patch.object(
            tron2.subprocess, "Popen", return_value=self.channel("running", "finishing"),
        ), patch.object(tron2, "download", side_effect=download):
            self.launch(dashboard_port=18120)
        self.assertIn("http://127.0.0.1:18120/?attempt=batch:seed-3:attempt-002", out.getvalue())
        self.assertEqual(json.loads(old_status.read_text())["exit_code"], 1)
        self.assertEqual(attempt_states(self.attempt(2)), ["queued", "running", "finishing", "complete"])


class DashboardLaunchTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "batch"
        self.root.mkdir()

    def test_matching_server_is_reused_without_spawning(self):
        identity = dashboard_identity(self.root.parent)
        with patch.object(tron2, "from_http", return_value=identity) as get, patch.object(
            tron2.subprocess, "Popen",
        ) as spawn:
            tron2.dashboard(self.root, DASHBOARD_PORT)
        get.assert_called_once_with("http://127.0.0.1:8120/health")
        spawn.assert_not_called()

    def test_foreign_or_wrong_root_servers_are_not_replaced(self):
        for foreign in (
            dashboard_identity(self.root), dashboard_identity(self.root.parent, legacy=True), None,
            HTTPError("http://127.0.0.1:8120/health", 404, "not found", None, None),
        ):
            with self.subTest(foreign=foreign), patch.object(tron2, "from_http") as get, patch.object(
                tron2.subprocess, "Popen",
            ) as spawn:
                if isinstance(foreign, BaseException):
                    get.side_effect = foreign
                else:
                    get.return_value = foreign
                with self.assertRaisesRegex(RuntimeError, "different dashboard protocol, experiment root"):
                    tron2.dashboard(self.root, DASHBOARD_PORT)
                spawn.assert_not_called()

    def test_requested_port_starts_same_root_and_explicit_legacy_mode(self):
        identity = dashboard_identity(self.root.parent, legacy=True)
        with patch.object(tron2, "from_http", side_effect=[URLError(ConnectionRefusedError()), identity]) as get, patch.object(
            tron2.subprocess, "Popen", return_value=Mock(),
        ) as spawn:
            tron2.dashboard(self.root, 18120, legacy=True)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(spawn.call_args.args[0], [
            sys.executable, "-m", "capx.web.dashboard", "--runs-dir", identity["runs_dir"], "--port", "18120", "--legacy",
        ])

    def test_default_cli_records_and_cutover_choices_are_explicit(self):
        options = [
            "tron2", "--runs-dir", str(self.root.parent),
            *(item for option in tron2.SIM_PATHS for item in ("--" + option.replace("_", "-"), "/fixture/" + option)),
        ]
        for extra, expected in [
            (["--run-id", "default"], (True, False, 8120)),
            (["--run-id", "fallback", "--legacy-dashboard", "--dashboard-port", "18120"], (True, True, 18120)),
            (["--run-id", "baseline", "--no-dashboard-recording"], (False, False, 8120)),
        ]:
            with self.subTest(expected=expected), patch.object(sys, "argv", options + extra), patch.object(
                tron2, "run",
            ) as run:
                tron2.main()
            args = run.call_args.args[2]
            self.assertEqual((args.record_dashboard, args.legacy_dashboard, args.dashboard_port), expected)


if __name__ == "__main__":
    unittest.main()
