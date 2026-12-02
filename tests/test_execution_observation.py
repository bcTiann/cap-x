"""Tests for per-attempt and per-block execution observations."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import os
from threading import Barrier, Event
import unittest
from unittest.mock import patch

from capx.harness.telemetry import observe_block, trial_observation_scope
from capx.utils import execution_logger as log


class ObservationTest(unittest.TestCase):
    def test_overlapping_worker_attempts_keep_histories_and_callbacks_separate(self):
        barrier = Barrier(2, timeout=5)

        def attempt(identifier):
            events = []
            with log.execution_session(identifier):
                with log.execution_context(4, emit_callback=events.append):
                    self.assertTrue(log.is_execution_observed())
                    handle = log.log_step("move", identifier, status="started")
                    barrier.wait()
                    log.log_step_update("finished", step=handle, status="succeeded")
                return events, log.get_all_histories()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(attempt, name) for name in ("first", "second")]
            first, second = [future.result(timeout=6) for future in futures]

        for name, (events, histories) in zip(("first", "second"), (first, second)):
            self.assertEqual([event.attempt_id for event in events], [name, name])
            self.assertEqual([event.block_id for event in events], ["4", "4"])
            self.assertEqual([event.status for event in events], ["started", "succeeded"])
            self.assertEqual(events[0].step_id, events[1].step_id)
            self.assertEqual(len(histories), 1)
            self.assertEqual(len(histories[0].steps), 1)
            self.assertEqual(histories[0].steps[0].text, f"{name}\n\nfinished")
        self.assertNotEqual(first[0][0].step_id, second[0][0].step_id)
        self.assertFalse(log.is_execution_observed())
        self.assertEqual(log.get_all_histories(), [])

    def test_explicit_handles_update_only_their_tool_and_old_blocks_are_closed(self):
        events = []
        with log.execution_session("attempt"):
            with log.execution_context(1, emit_callback=events.append):
                original = log.log_step("plan", "planning", status="started")
                log.log_step("camera", "captured", status="succeeded")
                log.log_step_update("unreachable", step=original, status="rejected")
                stale_context = copy_context()
            with log.execution_context(2, emit_callback=events.append):
                current = log.log_step("move", "moving", status="started")
                log.log_step_update("stale explicit", step=original, status="error")
                stale_context.run(log.log_step_update, "stale implicit", status="error")
                stale_context.run(log.log_step, "stale step", "should disappear")
                log.log_step_update("done", step=current, status="succeeded")

            self.assertEqual([event.tool_name for event in events], ["plan", "camera", "plan", "move", "move"])
            self.assertEqual([event.status for event in events], ["started", "succeeded", "rejected", "started", "succeeded"])
            self.assertEqual(events[0].step_id, events[2].step_id)
            self.assertEqual(events[3].step_id, events[4].step_id)
            self.assertEqual([len(history.steps) for history in log.get_all_histories()], [2, 1])

    def test_observer_failure_and_snapshot_mutation_leave_actual_history_intact(self):
        snapshots = []
        details = {"pose": {"xyz": [1, 2, 3]}}
        image = "data:image/jpeg;base64,QUJD"

        def sink(step):
            snapshots.append(step)
            step.details["pose"]["xyz"].append(7)
            step.images.append("outside")
            raise ValueError("fixture observer failure")

        with log.execution_session("fixture"):
            with log.execution_context(7, emit_callback=sink) as history:
                with self.assertLogs("capx.utils.execution_logger", level="WARNING") as warnings:
                    handle = log.log_step("camera", "taking", image, status="started", details=details)
                    details["pose"]["xyz"].append(42)
                    log.log_step_update("done", step=handle, status="succeeded", details={"selected": 1})
            self.assertEqual(len(warnings.output), 2)
            self.assertEqual(len(history.steps), 1)
            stored, = history.steps
            self.assertEqual(stored.details, {"pose": {"xyz": [1, 2, 3]}, "selected": 1})
            self.assertEqual(stored.images, ["QUJD"])
            self.assertEqual(snapshots[0].status, "started")
            self.assertEqual(snapshots[1].status, "succeeded")
            self.assertEqual(snapshots[0].step_id, stored.step_id)

    def test_cli_observer_shares_canonical_attempt_and_closes_even_on_interrupt(self):
        recorded = []
        observer = lambda kind, **fields: recorded.append((kind, fields))
        with patch.dict(os.environ, {"CAPX_WEB_ATTEMPT_ID": "batch:trial:attempt-001"}):
            with trial_observation_scope(observer):
                with observe_block(observer, 1, "fixture") as emit:
                    log.log_step("probe", "first")
                    stale_block = copy_context()
                    emit("execution.finished", sandbox_rc=0)
                with self.assertRaises(KeyboardInterrupt):
                    with observe_block(observer, 2, "cancelled"):
                        stale_block.run(log.log_step_update, "too late")
                        log.log_step("probe", "second")
                        raise KeyboardInterrupt
                self.assertEqual([len(history.steps) for history in log.get_all_histories()], [1, 1])
        self.assertEqual([kind for kind, _ in recorded], [
            "execution.started", "tool.step", "execution.finished",
            "execution.started", "tool.step", "execution.finished",
        ])
        self.assertEqual([event["block_id"] for _, event in recorded], ["1", "1", "1", "2", "2", "2"])
        self.assertTrue(all(event["attempt_id"] == "batch:trial:attempt-001" for _, event in recorded))
        self.assertEqual(recorded[-1][1]["error_type"], "KeyboardInterrupt")

    def test_unobserved_scope_does_not_start_logger(self):
        with log.execution_session("fixture"):
            with trial_observation_scope(None):
                with observe_block(None, 1, "fixture") as emit:
                    self.assertIsNone(emit)
                    self.assertFalse(log.is_execution_observed())
                    self.assertIsNone(log.get_current_history())
                self.assertEqual(log.get_all_histories(), [])


class AsyncObservationTest(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_tasks_on_same_event_loop_keep_contexts_separate(self):
        arrivals = 0
        ready = asyncio.Event()

        async def attempt(identifier):
            nonlocal arrivals
            events = []
            with log.execution_session(identifier), log.execution_context(5, emit_callback=events.append):
                log.log_step("check", identifier, status="started")
                arrivals += 1
                if arrivals == 2:
                    ready.set()
                await asyncio.wait_for(ready.wait(), timeout=2)
                log.log_step_update("finished", status="succeeded")
                return events

        first, second = await asyncio.gather(attempt("first"), attempt("second"))
        for events, identifier in ((first, "first"), (second, "second")):
            self.assertEqual([e.attempt_id for e in events], [identifier, identifier])
            self.assertEqual([e.status for e in events], ["started", "succeeded"])
            self.assertEqual(events[0].step_id, events[1].step_id)

    async def test_executor_cancellation_retires_old_block_before_worker_finishes(self):
        started, resume, done = Event(), Event(), Event()
        events = []

        def execute():
            try:
                start = log.log_step("move", "old", status="started")
                started.set()
                if not resume.wait(5):
                    raise TimeoutError("fixture worker not released")
                log.log_step_update("late explicit", step=start, status="error")
                log.log_step_update("late implicit", status="error")
                log.log_step("late", "should disappear")
            finally:
                done.set()

        with log.execution_session("session-old"):
            try:
                with log.execution_context(1, emit_callback=events.append):
                    context = copy_context()
                    worker = asyncio.get_running_loop().run_in_executor(None, context.run, execute)
                    self.assertTrue(await asyncio.to_thread(started.wait, 2))
                    worker.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await worker
                with log.execution_session("session-new"):
                    with log.execution_context(1, emit_callback=events.append):
                        handle = log.log_step("move", "new", status="started")
                        resume.set()
                        self.assertTrue(await asyncio.to_thread(done.wait, 2))
                        log.log_step_update("done", step=handle, status="succeeded")
                    self.assertEqual(len(log.get_all_histories()), 1)
                self.assertEqual(len(log.get_all_histories()), 1)
            finally:
                resume.set()

        self.assertEqual([(e.attempt_id, e.status) for e in events], [
            ("session-old", "started"), ("session-new", "started"), ("session-new", "succeeded"),
        ])

    async def test_legacy_async_callback_hops_to_owner_loop_from_executor(self):
        callback_loop = asyncio.get_running_loop()
        emitted = []
        ready = asyncio.Event()

        async def callback(step):
            self.assertIs(asyncio.get_running_loop(), callback_loop)
            emitted.append(step)
            if len(emitted) == 2:
                ready.set()

        def execute():
            reference = log.log_step("tool", "started", status="started")
            log.log_step_update("done", step=reference, status="succeeded")

        with log.execution_session("async-session"):
            log.init_execution_context(3, emit_callback_async=callback)
            try:
                await callback_loop.run_in_executor(None, copy_context().run, execute)
                await asyncio.wait_for(ready.wait(), timeout=2)
            finally:
                history = log.finalize_execution_context()
        self.assertIsNotNone(history)
        self.assertEqual([recorded.status for recorded in emitted], ["started", "succeeded"])
        self.assertEqual(emitted[0].step_id, emitted[1].step_id)


if __name__ == "__main__":
    unittest.main()
