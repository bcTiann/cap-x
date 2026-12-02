"""Tool observations delivered through the official interactive WebSocket."""

import asyncio
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from capx.integrations.tron2 import control_rgbd
from capx.utils.execution_logger import execution_session
from capx.web import async_trial_runner, server
from capx.web.session_manager import Session


class GripperFixture:
    def __init__(self, *, fail=False, on_command=None):
        self.fail = fail
        self.on_command = on_command
        self.low_level_env = self
        with patch.object(control_rgbd, "init_sam3", return_value=None):
            self.api = control_rgbd.Tron2RgbdNoCgnHighApi(self)
        self._apis = {"Tron2RgbdNoCgnHighApi": self.api}

    def set_gripper(self, side, opening_fraction):
        assert (side, opening_fraction) == ("left", 1.0)
        if self.on_command is not None:
            self.on_command()
        if self.fail:
            raise RuntimeError("gripper fixture disconnected")

    def reset(self):
        prompt = {"role": "user", "content": [{"type": "text", "text": "Open the gripper."}]}
        return {"full_prompt": [prompt]}, {}

    def step(self, code):
        assert code.strip() == "open_gripper_left()"
        try:
            self.api.functions()["open_gripper_left"]()
        except RuntimeError as error:
            status = {"sandbox_rc": 1, "stdout": "", "stderr": str(error), "task_completed": False}
        else:
            status = {"sandbox_rc": 0, "stdout": "", "stderr": "", "task_completed": True}
        return self.reset()[0], float(status["task_completed"]), True, False, status


class OfficialToolWebSocketTest(unittest.TestCase):
    @staticmethod
    def collect(ws):
        events = []
        for _ in range(50):
            event = ws.receive_json()
            events.append(event)
            if event["type"] in {"trial_complete", "error"}:
                return events
        raise AssertionError("Trial completion was not emitted")

    def test_real_tool_update_and_error_on_official_websocket(self):
        with ExitStack() as stack:
            config = Path(stack.enter_context(TemporaryDirectory())) / "fixture.yaml"
            config.write_text("env: {cfg: {}}\nrecord_video: false\nuse_visual_feedback: false\nuse_img_differencing: false\n")
            stack.enter_context(patch.object(async_trial_runner, "instantiate",
                                             side_effect=[GripperFixture(), GripperFixture(fail=True)]))
            stack.enter_context(patch.object(async_trial_runner, "_query_model_streaming", side_effect=lambda *_: iter([
                {"type": "done", "content": "```python\nopen_gripper_left()\n```"},
            ])))
            client = stack.enter_context(TestClient(server.create_app()))
            session_ids = []
            step_ids = []
            for terminal_status in ("succeeded", "error"):
                payload = {"config_path": str(config)}
                if session_ids:
                    payload["expected_session_id"] = session_ids[-1]
                response = client.post("/api/start-trial", json=payload)
                self.assertEqual(response.status_code, 200, response.text)
                session_id = response.json()["session_id"]
                session_ids.append(session_id)
                path = f"/ws/{session_id}"
                with client.websocket_connect(path) as ws:
                    events = self.collect(ws)
                    with client.websocket_connect(path) as reader:
                        replayed = self.collect(reader)
                self.assertEqual(events[-1]["type"], "trial_complete", events[-1])
                updates = [event for event in events if event["type"] == "execution_step"]
                self.assertEqual([event["status"] for event in updates], ["started", terminal_status])
                self.assertEqual([event["session_id"] for event in updates], [session_id, session_id])
                self.assertEqual([event["tool_name"] for event in updates], ["open_gripper_left"] * 2)
                self.assertEqual([event["block_index"] for event in updates], [0, 0])
                self.assertEqual([event["step_index"] for event in updates], [0, 0])
                self.assertEqual(updates[0]["step_id"], updates[1]["step_id"])
                step_ids.append(updates[0]["step_id"])
                self.assertLess(events.index(updates[-1]),
                                next(i for i, event in enumerate(events) if event["type"] == "code_execution_result"))
                if terminal_status == "error":
                    self.assertEqual(updates[-1]["details"]["error"]["type"], "RuntimeError")
                else:
                    self.assertEqual(updates[-1]["details"]["feedback"][0]["operation"], "gripper_command")
                self.assertEqual([event for event in replayed if event["type"] == "execution_step"], updates)
            self.assertEqual(len(set(session_ids)), 2)
            self.assertEqual(len(set(step_ids)), 2)


class ToolWebSocketIsolationTest(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_worker_does_not_send_late_step(self):
        entered, release, completed = threading.Event(), threading.Event(), threading.Event()

        def block_gripper():
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release gripper")

        api = GripperFixture(on_command=block_gripper).api
        session = Session("cancelled")
        other = Session("continued")

        def execute(_):
            try:
                api.functions()["open_gripper_left"]()
            finally:
                completed.set()

        async def run_block(current, command):
            with execution_session(current.session_id):
                return await async_trial_runner._run_execution_block(
                    current, asyncio.to_thread, 0, command, "", 4,
                )

        task = asyncio.create_task(run_block(session, execute))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 3))
            for _ in range(30):
                if session.event_history:
                    break
                await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            successful = GripperFixture().api.functions()["open_gripper_left"]
            await run_block(other, lambda _: successful())
        finally:
            release.set()
            self.assertTrue(await asyncio.to_thread(completed.wait, 3))
        await asyncio.sleep(0)
        cancelled_steps = [json.loads(event) for event in session.event_history]
        continued_steps = [json.loads(event) for event in other.event_history]
        self.assertEqual([event["status"] for event in cancelled_steps], ["started"])
        self.assertEqual([event["status"] for event in continued_steps], ["started", "succeeded"])
        self.assertTrue(all(event["session_id"] == other.session_id for event in continued_steps))
