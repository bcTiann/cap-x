"""Resolved configuration and request contract for the official interactive UI."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import tyro
import yaml
from fastapi.testclient import TestClient

from capx.utils.trial_config import LaunchArgs, explicit_cli_values, resolve_trial_config
from capx.web import async_trial_runner, server


class TrialConfigTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def profile(self, name, **values):
        path = self.root / f"{name}.yaml"
        path.write_text(yaml.safe_dump({"env": {"cfg": {"prompt": "Run fixture."}}, **values}))
        return str(path)

    def test_cli_tracks_values_equal_to_compatibility_defaults(self):
        path = self.profile(
            "defaults",
            model="from-yaml",
            server_url="http://yaml.local/v1/chat/completions",
            temperature=0.6,
            use_visual_feedback=True,
            max_tokens=64,
            reasoning_effort="low",
            await_user_input_each_turn=True,
            execution_timeout=45,
        )
        argv = [
            "--config-path", path, "--server-url", LaunchArgs(path).server_url,
            "--temperature", "0", "--use-visual-feedback", "False",
            "--await-user-input-each-turn", "False",
        ]
        parsed = tyro.cli(LaunchArgs, args=argv)
        cli = explicit_cli_values(parsed, argv)
        self.assertEqual(cli, {
            "server_url": LaunchArgs(path).server_url, "temperature": 0,
            "use_visual_feedback": False, "await_user_input_each_turn": False,
        })
        configured = resolve_trial_config(path, cli_overrides=cli)
        self.assertEqual(configured.args.model, "from-yaml")
        self.assertEqual(configured.args.temperature, 0)
        self.assertFalse(configured.config["use_visual_feedback"])
        self.assertFalse(configured.args.await_user_input_each_turn)
        self.assertEqual(configured.args.max_tokens, 64)
        self.assertEqual(configured.args.reasoning_effort, "low")
        self.assertEqual(configured.args.execution_timeout, 45)

        edited = resolve_trial_config(path, cli_overrides=cli, form_edits={"model": "custom", "execution_timeout": 7})
        self.assertEqual(edited.args.model, "custom")
        self.assertEqual(edited.args.execution_timeout, 7)
        self.assertEqual(edited.args.temperature, 0)

        defaults = resolve_trial_config(self.profile("empty"))
        self.assertEqual(defaults.public_settings()["execution_timeout"], 180)
        self.assertEqual(defaults.args.server_url, LaunchArgs(path).server_url)

    def test_safe_projection_drops_url_credentials(self):
        path = self.profile(
            "secrets",
            server_url="https://api_user:private@model.local/v1/chat/completions?token=private",
            visual_differencing_model_server_url="https://vdm.local/complete?key=private",
            api_key="private",
            visual_differencing_model_api_key="private",
        )
        trial = resolve_trial_config(path)
        self.assertEqual(trial.args.api_key, "private")
        self.assertEqual(trial.public_settings()["server_url"], "https://model.local/v1/chat/completions")
        self.assertEqual(trial.public_settings()["visual_differencing_model_server_url"], "https://vdm.local/complete")
        self.assertNotIn("private", json.dumps(trial.public_settings()))

    def test_official_auto_and_manual_start_use_the_resolved_wire_settings(self):
        with _fixed_model() as (first_endpoint, first_requests), _fixed_model() as (second_endpoint, second_requests):
            path = self.profile(
                "startup", model="from-yaml", server_url=first_endpoint, api_key="server-side-key",
                visual_differencing_model_api_key="second-secret", temperature=0.55,
                max_tokens=73, execution_timeout=24, use_visual_feedback=True,
                save_multiturn_prompts=False,
            )
            other = self.profile("other", model="other-yaml", temperature=0.7, use_visual_feedback=True)
            app = server.create_app(default_config_path=path, cli_overrides={
                "model": "cli-model", "temperature": 0.0, "max_tokens": 91, "execution_timeout": 12,
                "use_visual_feedback": False, "reasoning_effort": "high",
            })
            limits = []
            original = async_trial_runner._run_execution_block

            async def record_timeout(session, run_in_env_thread, block_index, execute, code, timeout):
                limits.append(timeout)
                return await original(session, run_in_env_thread, block_index, execute, code, timeout)

            with patch.object(async_trial_runner, "instantiate", side_effect=lambda _: _FixtureEnv()), \
                 patch.object(async_trial_runner, "_run_execution_block", side_effect=record_timeout), \
                 TestClient(app) as client:
                defaults = client.get("/api/default-config").json()
                self.assertEqual(defaults["settings"]["temperature"], 0)
                self.assertEqual(defaults["default_config_path"], path)
                self.assertTrue(defaults["auto_start"])
                self.assertNotIn("secret", json.dumps(defaults))
                self.assertNotIn("server-side-key", json.dumps(defaults))
                shown = client.post("/api/load-config", json={"config_path": other}).json()["settings"]
                self.assertEqual(shown["model"], "other-yaml")
                self.assertEqual(shown["temperature"], 0.7)
                self.assertTrue(shown["use_visual_feedback"])

                launch = client.post("/api/start-trial", json={"config_path": path, "auto_start": True})
                self.assertEqual(launch.status_code, 200, launch.text)
                automatic = launch.json()["session_id"]
                self.assertEqual(launch.json()["settings"]["reasoning_effort"], "high")
                repeated = client.post("/api/start-trial", json={"config_path": path, "auto_start": True}).json()
                self.assertEqual(repeated["session_id"], automatic)
                self.assertEqual(repeated["status"], "recovered")
                self.assertTrue(self.collect_result(client, automatic)["task_completed"])
                recovered = client.get("/api/active-session").json()
                self.assertEqual(recovered["session_id"], automatic)
                self.assertIn(recovered["state"], {"running", "complete"})

                launch = client.post("/api/start-trial", json={
                    "config_path": path, "expected_session_id": automatic, "model": "custom/fixture",
                    "server_url": second_endpoint, "execution_timeout": 7, "temperature": 0.3,
                })
                self.assertEqual(launch.status_code, 200, launch.text)
                manual = launch.json()["session_id"]
                self.assertNotEqual(manual, automatic)
                self.assertEqual(launch.json()["settings"]["execution_timeout"], 7)
                self.assertTrue(self.collect_result(client, manual)["task_completed"])
                self.assertEqual(limits, [12, 7])

        self.assertEqual(len(first_requests), 1)
        self.assertEqual(len(second_requests), 1)
        request_path, headers, payload = first_requests[0]
        self.assertEqual(request_path, "/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer server-side-key")
        self.assertEqual((payload["model"], payload["temperature"], payload["max_tokens"]), ("cli-model", 0, 91))
        request_path, headers, payload = second_requests[0]
        self.assertEqual(request_path, "/v1/chat/completions")
        self.assertNotIn("Authorization", headers)
        self.assertEqual((payload["model"], payload["temperature"], payload["max_tokens"]), ("custom/fixture", 0.3, 91))

    @staticmethod
    def collect_result(client, session_id):
        with client.websocket_connect(f"/ws/{session_id}") as ws:
            for _ in range(40):
                event = ws.receive_json()
                if event["type"] == "trial_complete":
                    return event
                if event["type"] == "error":
                    raise AssertionError(event)
        raise AssertionError("Trial completion was not delivered")


class _FixtureEnv:
    _apis = {}
    low_level_env = None

    def reset(self):
        return {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": "Run fixture."}]}]}, {}

    def step(self, code):
        assert code.strip() == "print('fixture')"
        return self.reset()[0], 1.0, True, False, {
            "sandbox_rc": 0, "stdout": "fixture", "stderr": "", "task_completed": True,
        }


@contextmanager
def _fixed_model():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, dict(self.headers), json.loads(data)))
            chunk = json.dumps({"choices": [{"delta": {"content": "```python\nprint('fixture')\n```"}}]})
            body = f"data: {chunk}\n\ndata: [DONE]\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}/v1/chat/completions", requests
        finally:
            http.shutdown()
            thread.join()
