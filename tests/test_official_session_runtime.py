"""Recovery and resource behavior of the official interactive trial."""

import asyncio
from contextlib import asynccontextmanager
import json
import threading
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from capx.web.models import CameraFrameEvent, ModelStreamingDeltaEvent, SessionState
from capx.web.session_manager import Session, SessionManager


async def until(predicate, *, timeout=2):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


class SocketFixture:
    def __init__(self, gate=None):
        self.gate = gate
        self.received = []

    async def send_text(self, text):
        if self.gate is not None:
            await self.gate.wait()
        self.received.append(json.loads(text))


class SessionRecoveryTest(IsolatedAsyncioTestCase):
    async def test_parallel_start_resume_and_intentional_restart(self):
        manager = SessionManager()
        claims = await asyncio.gather(*(manager.claim_start(auto_start=True) for _ in range(4)))
        first = claims[0][0]
        self.assertEqual(sum(claimed for _, claimed in claims), 1)
        self.assertTrue(all(session is first for session, _ in claims))
        await first.set_state(SessionState.AWAITING_USER_INPUT)
        first.await_user_input_each_turn = True
        self.assertEqual(await manager.claim_start(), (first, False))
        self.assertIs(manager.get_recoverable_session(), first)
        self.assertTrue(await manager.inject_prompt(first.session_id, "operator note"))
        self.assertFalse(await manager.resume_session(first.session_id))
        self.assertEqual(first.user_injection_queue.get_nowait(), "operator note")
        self.assertTrue(await manager.set_await_user_input(first.session_id, False))
        self.assertEqual(first.user_injection_queue.get_nowait(), "")

        await first.set_state(SessionState.COMPLETE)
        await manager.on_websocket_disconnect(first.session_id)
        self.assertIs(manager.get_recoverable_session(), first)
        for previous, auto in ((None, False), ("stale", False), (first.session_id, True)):
            self.assertEqual(await manager.claim_start(previous, auto_start=auto), (first, False))
        second, claimed = await manager.claim_start(first.session_id)
        self.assertTrue(claimed)
        self.assertNotEqual(first.session_id, second.session_id)
        self.assertIs(await manager.get_session(first.session_id), first)
        await manager.shutdown()

    async def test_replay_and_live_events_have_no_gaps_with_slow_second_tab(self):
        session = Session("fixture")
        slow_gate = asyncio.Event()
        slow, fast = SocketFixture(slow_gate), SocketFixture()
        await session.set_state(SessionState.LOADING_CONFIG)
        await session.attach(slow)
        try:
            await session.emit(ModelStreamingDeltaEvent(session_id=session.session_id, content_delta="first"))
            await session.attach(fast, after=0)
            await session.emit(ModelStreamingDeltaEvent(session_id=session.session_id, reasoning_delta="second"))
            await session.set_state(SessionState.AWAITING_USER_INPUT)
            await until(lambda: len(fast.received) == 3)
            self.assertEqual([event["seq"] for event in fast.received], [1, 2, 3])
            self.assertEqual(fast.received[0]["content_delta"], "first")
            self.assertEqual(fast.received[1]["reasoning_delta"], "second")
            self.assertEqual(fast.received[2]["state"], "awaiting_user_input")
            self.assertFalse(slow.received)
            slow_gate.set()
            await until(lambda: len(slow.received) == 4)
            self.assertEqual([event["seq"] for event in slow.received], [0, 1, 2, 3])
        finally:
            await session.detach(slow)
            await session.detach(fast)

    async def test_reconnect_keeps_only_latest_camera_payload_without_reusing_seq(self):
        session = Session("fixture")
        await session.emit(CameraFrameEvent(session_id=session.session_id, image_base64="first", status="ready"))
        await session.emit(ModelStreamingDeltaEvent(session_id=session.session_id, content_delta="text"))
        await session.emit(CameraFrameEvent(session_id=session.session_id, image_base64="last", status="ready"))
        rows = [json.loads(line) for line in session.event_history]
        self.assertEqual([row["seq"] for row in rows], [0, 1, 2])
        self.assertEqual((rows[0]["status"], rows[0]["image_base64"]), ("superseded", None))
        self.assertEqual(rows[1]["content_delta"], "text")
        self.assertEqual(rows[2]["image_base64"], "last")

    async def test_stop_waits_for_owned_cleanup_before_new_session(self):
        manager = SessionManager()
        session, _ = await manager.claim_start()
        started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def long_work():
            await session.set_state(SessionState.RUNNING)
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()

        session.task = asyncio.create_task(long_work())
        await asyncio.wait_for(started.wait(), timeout=2)
        stopper = asyncio.create_task(manager.stop_session(session.session_id))
        try:
            await asyncio.wait_for(cleaning.wait(), timeout=2)
            self.assertEqual(session.state, SessionState.STOPPING)
            self.assertEqual(await manager.claim_start(session.session_id), (session, False))
        finally:
            release.set()
        self.assertTrue(await asyncio.wait_for(stopper, timeout=2))
        self.assertEqual(session.state, SessionState.STOPPED)
        self.assertFalse(await manager.stop_session(session.session_id))
        self.assertIs(manager.get_recoverable_session(), session)
        await manager.shutdown()


class InteractiveRunnerTest(IsolatedAsyncioTestCase):
    async def test_stop_during_environment_close_keeps_service_until_release(self):
        from capx.web import async_trial_runner as runner

        manager = SessionManager()
        session, _ = await manager.claim_start()
        session.env_factory = {"cfg": {}}
        session.api_servers = [{"_target_": "fixture.service"}]
        session.config = {}
        closing = threading.Event()
        release = threading.Event()
        service_released = asyncio.Event()
        prompt = {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": "move"}]}]}

        class Services:
            @asynccontextmanager
            async def acquire(self, *_args, **_kwargs):
                try:
                    yield
                finally:
                    service_released.set()

        class Env:
            low_level_env = object()

            def reset(self):
                return prompt, {}

            def step(self, code):
                return prompt, 1.0, True, False, {
                    "sandbox_rc": 0, "stdout": "", "stderr": "", "task_completed": True,
                }

            def close(self):
                closing.set()
                if not release.wait(3):
                    raise AssertionError("Fixture did not release environment")

        session.services = Services()
        args = runner.LaunchArgsCompat(
            model="fixture", server_url="http://127.0.0.1:1", api_key=None, temperature=0,
            max_tokens=32, reasoning_effort="medium", debug=False, visual_differencing_model=None,
            visual_differencing_model_server_url=None, visual_differencing_model_api_key=None,
        )
        response = {"type": "done", "content": "```python\nmove()\n```"}
        with (patch.object(runner, "instantiate", return_value=Env()),
              patch.object(runner, "_query_model_streaming", return_value=iter([response]))):
            session.task = asyncio.create_task(runner.run_trial_async(session, args))
            stopper = None
            try:
                self.assertTrue(await asyncio.to_thread(closing.wait, 2))
                stopper = asyncio.create_task(manager.stop_session(session.session_id))
                await until(lambda: session.state == SessionState.STOPPING)
                self.assertFalse(service_released.is_set())
                self.assertFalse(session.task.done())
            finally:
                release.set()
            self.assertTrue(await asyncio.wait_for(stopper, timeout=2))
        self.assertTrue(service_released.is_set())
        self.assertEqual(session.state, SessionState.STOPPED)
        self.assertFalse(any(json.loads(row)["type"] == "trial_complete" for row in session.event_history))

    async def test_finish_is_not_success_and_camera_is_independent_of_model_request(self):
        await self._trial_with_reply("FINISH: done", model_finished=True, reason="model_finish")

    async def test_missing_model_decision_does_not_claim_finish(self):
        for reply, reason in (("", "model_empty_response"), ("No decision.", "model_decision_unrecognized")):
            with self.subTest(reply=reply):
                await self._trial_with_reply(reply, model_finished=False, reason=reason)

    async def _trial_with_reply(self, final_reply, *, model_finished, reason):
        import numpy as np
        import requests
        from capx.llm.client import ModelRequestOptions
        from capx.web import async_trial_runner as runner

        manager = SessionManager()
        session, _ = await manager.claim_start()
        original_factory = {"cfg": {"multi_turn_prompt": "{executed_code}\n{console_stdout}\n{console_stderr}"}}
        session.env_factory = original_factory
        session.config = {"use_visual_feedback": False, "use_img_differencing": False, "record_video": False}
        session.execution_timeout = 7
        session.api_servers = [{"_target_": "fixture.service"}]
        lifecycle = []
        requests_made = []
        timeouts = []
        live_frame = threading.Event()

        class Services:
            @asynccontextmanager
            async def acquire(self, dependencies, *, cancel_event):
                self_test.assertEqual(dependencies, session.api_servers)
                self_test.assertIs(cancel_event, session.cancel_event)
                lifecycle.append("service acquired")
                try:
                    yield
                finally:
                    lifecycle.append("service released")

        class Env:
            visualization_mode = "camera"
            on_frame = None

            def __init__(self):
                self.low_level_env = self
                self.open_thread = threading.get_ident()

            def reset(self):
                lifecycle.append("reset")
                return {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": "move"}]}]}, {}

            def render(self):
                return np.zeros((20, 20, 3), dtype=np.uint8)

            def enable_camera_preview(self, enabled):
                lifecycle.append(f"camera {enabled}")

            def step(self, code):
                lifecycle.append(f"step {code.strip()}")
                self.on_frame(np.full((20, 20, 3), 125, dtype=np.uint8))
                if not live_frame.wait(2):
                    raise AssertionError("In-block camera was not published")
                return {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": "move"}]}]}, 0.5, True, False, {
                    "sandbox_rc": 0, "stdout": "", "stderr": "", "task_completed": False,
                }

            def close(self):
                self_test.assertEqual(threading.get_ident(), self.open_thread)
                self_test.assertIsNone(self.on_frame)
                lifecycle.append("environment closed")

        def make_env(factory):
            self.assertIsNot(factory, original_factory)
            self.assertTrue(factory["cfg"]["interactive"])
            return Env()

        answers = iter(["```python\nmove()\n```", final_reply])

        def post(url, **options):
            requests_made.append((url, options))
            response = requests.Response()
            response.status_code = 200
            response._content = json.dumps({"choices": [{"message": {"content": next(answers)}}]}).encode()
            response._content_consumed = True
            response.headers["Content-Type"] = "application/json"
            return response

        invoke = runner._run_execution_block

        async def with_timeout(*args, **kwargs):
            timeouts.append(args[-1])
            return await invoke(*args, **kwargs)

        self_test = self
        session.services = Services()
        args = runner.LaunchArgsCompat(
            model="fixture", server_url="http://127.0.0.1:1234/v1/chat/completions", api_key="fixture-secret",
            temperature=0, max_tokens=128, reasoning_effort="medium", debug=False,
            visual_differencing_model=None, visual_differencing_model_server_url=None,
            visual_differencing_model_api_key=None, request_options=ModelRequestOptions(post=post),
        )
        original_emit = session.emit

        async def observe_frame(event):
            await original_emit(event)
            if event.type == "camera_frame" and session.execution_thread_id is not None:
                live_frame.set()

        with (patch.object(runner, "instantiate", make_env),
              patch.object(runner, "_run_execution_block", with_timeout),
              patch.object(session, "emit", observe_frame)):
            session.task = asyncio.create_task(runner.run_trial_async(session, args))
            result = await asyncio.wait_for(session.task, timeout=4)

        self.assertFalse(result.success)
        self.assertFalse(result.task_completed)
        self.assertEqual(result.reward, 0.5)
        self.assertEqual(result.num_finishes, int(model_finished))
        self.assertEqual(timeouts, [7])
        self.assertEqual(lifecycle[-2:], ["environment closed", "service released"])
        self.assertIn("camera True", lifecycle)
        self.assertIn("camera False", lifecycle)
        self.assertNotIn("interactive", original_factory["cfg"])
        for url, opts in requests_made:
            self.assertEqual(url, args.server_url)
            body = json.loads(opts["data"])
            self.assertEqual((body["model"], body["temperature"], body["max_tokens"]), ("fixture", 0, 128))
            self.assertIn("Bearer fixture-secret", opts["headers"].values())
            self.assertNotIn("image_url", opts["data"])
        self.assertEqual(len(requests_made), 2)

        events = [json.loads(line) for line in session.event_history]
        result_event = next(event for event in events if event["type"] == "trial_complete")
        self.assertEqual((result_event["task_completed"], result_event["model_finished"], result_event["success"]),
                         (False, model_finished, False))
        self.assertEqual(result_event["termination_reason"], reason)
        cameras = [event for event in events if event["type"] == "camera_frame"]
        self.assertGreaterEqual(len(cameras), 3)
        self.assertTrue(cameras[-1]["image_base64"].startswith("data:image/png;base64,"))
        self.assertTrue(all(event["image_base64"] is None for event in cameras[:-1]))
        self.assertEqual(sum(event["type"] == "visual_feedback" for event in events), 0)
        self.assertTrue(all("fixture-secret" not in line for line in session.event_history))
        self.assertEqual(session.state, SessionState.COMPLETE)
