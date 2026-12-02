"""Async trial runner for interactive web UI."""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
from contextvars import copy_context
import io
import logging
import os
import re
from threading import Event
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image

from capx.envs.configs.instantiate import instantiate
from capx.envs.tasks.base import interactive_env_factory
from capx.llm.client import (
    VLM_MODELS,
    ModelQueryArgs,
    ModelRequestOptions,
    query_model as _query_model,
    query_model_streaming as _query_model_streaming,
)
from capx.utils.launch_utils import (
    TrialSummary,
    _build_multi_turn_decision_prompt,
    _build_multi_turn_decision_prompt_legacy,
    _extract_code,
    _parse_multi_turn_decision,
    _save_trial_artifacts,
)
from capx.utils.video_utils import _write_video
from capx.web.models import (
    CameraFrameEvent,
    CodeExecutionResultEvent,
    CodeExecutionStartEvent,
    DecisionType,
    EnvironmentInitEvent,
    ErrorEvent,
    ExecutionStepEvent,
    ImageAnalysisEvent,
    ModelResponseEvent,
    ModelStreamingDeltaEvent,
    ModelStreamingEndEvent,
    ModelStreamingStartEvent,
    ModelThinkingEvent,
    SessionState,
    ThinkingPhase,
    TrialCompleteEvent,
    UserPromptRequestEvent,
    VisualFeedbackEvent,
    WSEventBase,
)
from capx.utils import execution_logger
from capx.web.session_manager import ExecutionInterrupted, Session
from capx.web.session_services import ServiceStartupError

logger = logging.getLogger(__name__)

MULTITURN_LIMIT = 30
CAMERA_INTERVAL_SECONDS = 0.35


@dataclass
class LaunchArgsCompat:
    """Compatible args structure for _query_model."""

    model: str
    server_url: str
    api_key: str | None
    max_tokens: int
    temperature: float
    reasoning_effort: str
    debug: bool

    # Image differencing
    visual_differencing_model: str | None
    visual_differencing_model_server_url: str | None
    visual_differencing_model_api_key: str | None
    request_options: ModelRequestOptions | None = None
    visual_differencing_request_options: ModelRequestOptions | None = None
    use_legacy_multi_turn_decision_prompt: bool | None = None


async def _run_execution_block(session, run_in_env_thread, block_index, execute, code, timeout):
    loop = asyncio.get_running_loop()
    steps: asyncio.Queue[ExecutionStepEvent | None] = asyncio.Queue()
    accepting = True

    def enqueue(event):
        if accepting and not session.cancel_event.is_set():
            steps.put_nowait(event)

    def on_step(step: execution_logger.ExecutionStep) -> None:
        event = ExecutionStepEvent(
            session_id=session.session_id,
            block_index=block_index,
            step_index=step.step_index,
            step_id=step.step_id,
            tool_name=step.tool_name,
            text=step.text,
            images=step.images,
            highlight=step.highlight,
            status=step.status,
            details=step.details,
        )
        loop.call_soon_threadsafe(enqueue, event)

    async def forward_steps():
        while (event := await steps.get()) is not None:
            try:
                await session.emit(event)
            except Exception:
                logger.warning("Could not deliver a tool step to the session", exc_info=True)

    sender = asyncio.create_task(forward_steps())
    try:
        with execution_logger.execution_context(block_index, emit_callback=on_step):
            context = copy_context()
            return await asyncio.wait_for(
                run_in_env_thread(context.run, execute, code), timeout=timeout,
            )
    except asyncio.CancelledError:
        sender.cancel()
        raise
    finally:
        accepting = False
        steps.put_nowait(None)
        await asyncio.gather(sender, return_exceptions=True)


async def run_trial_async(session: Session, args: LaunchArgsCompat) -> TrialSummary | None:
    """Run a trial and publish its terminal state after releasing owned resources."""
    try:
        if session.api_servers and session.services is None:
            raise RuntimeError("The trial has configured services but no service manager")
        services = (session.services.acquire(session.api_servers, cancel_event=session.cancel_event)
                    if session.services is not None else nullcontext())
        async with services:
            with execution_logger.execution_session(session.session_id):
                summary = await _run_trial_async(session, args)
        if session.cancel_event.is_set():
            raise asyncio.CancelledError
    except (asyncio.CancelledError, ExecutionInterrupted, KeyboardInterrupt):
        await session.set_state(SessionState.STOPPED)
        return None
    except Exception as error:
        logger.exception("Interactive trial failed")
        message = ("A required auxiliary service could not start. See server logs for details."
                   if isinstance(error, ServiceStartupError)
                   else f"Trial failed ({type(error).__name__}). See server logs for details.")
        await session.emit(ErrorEvent(session_id=session.session_id, message=message, recoverable=True))
        await session.set_state(SessionState.ERROR)
        return None

    await session.emit(TrialCompleteEvent(
        session_id=session.session_id,
        success=summary.success,
        total_reward=summary.reward,
        task_completed=summary.task_completed,
        model_finished=summary.num_finishes > 0,
        termination_reason=session.termination_reason,
        num_regenerations=summary.num_regenerations,
        num_code_blocks=summary.num_code_blocks,
        summary=summary.log,
    ))
    await session.set_state(SessionState.COMPLETE)
    return summary


def _render_frame(env):
    try:
        return env.render() if hasattr(env, "render") else None
    except Exception:
        logger.debug("Environment camera render failed", exc_info=True)
        return None


def _encode_frame(frame):
    if frame is None:
        return None
    try:
        image = Image.fromarray(frame)
        with io.BytesIO() as buffer:
            image.save(buffer, format="png")
            data = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        return image, data
    except (OSError, TypeError, ValueError):
        logger.debug("Environment camera frame unavailable", exc_info=True)
        return None


async def _send_camera(session, encoded):
    await session.emit(CameraFrameEvent(session_id=session.session_id, source="simulation",
                                        status="ready", image_base64=encoded[1]))


async def _publish_camera(session, frame):
    encoded = await asyncio.to_thread(_encode_frame, frame)
    if encoded is not None:
        await _send_camera(session, encoded)
    return encoded


def _start_live_camera(session, low_level):
    if not hasattr(low_level, "on_frame") or low_level.on_frame is not None:
        return None

    loop = asyncio.get_running_loop()
    pending: asyncio.Queue = asyncio.Queue(maxsize=1)
    last_capture = float("-inf")
    closed = False

    def offer(block, frame):
        if closed:
            return
        if pending.full():
            pending.get_nowait()
        pending.put_nowait((block, frame))

    def observe(frame):
        nonlocal last_capture
        now = time.monotonic()
        if not closed and session.execution_thread_id is not None and now - last_capture >= CAMERA_INTERVAL_SECONDS:
            last_capture = now
            loop.call_soon_threadsafe(offer, session.current_block_index, frame)

    async def publish():
        while True:
            block, frame = await pending.get()
            encoded = await asyncio.to_thread(_encode_frame, frame)
            if (encoded is not None and not closed and session.execution_thread_id is not None
                    and block == session.current_block_index and not session.cancel_event.is_set()):
                await _send_camera(session, encoded)

    sender = asyncio.create_task(publish())
    low_level.on_frame = observe

    async def stop():
        nonlocal closed
        closed = True
        if low_level.on_frame is observe:
            low_level.on_frame = None
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)

    return stop


async def _stream_model_response(session, args, prompt):
    """Transfer chunks in producer order and drop stale output on cancellation."""
    loop = asyncio.get_running_loop()
    pending: asyncio.Queue = asyncio.Queue()
    closed = Event()

    def offer(item):
        if not closed.is_set():
            pending.put_nowait(item)

    def produce():
        response = None
        try:
            response = _query_model_streaming(args, prompt)
            for chunk in response:
                if closed.is_set():
                    break
                loop.call_soon_threadsafe(offer, chunk)
        except Exception as error:
            if not closed.is_set():
                loop.call_soon_threadsafe(offer, error)
        finally:
            try:
                if (close := getattr(response, "close", None)) is not None:
                    close()
            finally:
                if not closed.is_set():
                    loop.call_soon_threadsafe(offer, None)

    worker = loop.run_in_executor(None, produce)
    content, reasoning = "", None
    try:
        while (chunk := await pending.get()) is not None:
            if isinstance(chunk, Exception):
                raise chunk
            if chunk["type"] == "content_delta":
                await session.emit(ModelStreamingDeltaEvent(
                    session_id=session.session_id, content_delta=chunk["content"],
                ))
            elif chunk["type"] == "reasoning_delta":
                await session.emit(ModelStreamingDeltaEvent(
                    session_id=session.session_id, reasoning_delta=chunk["content"],
                ))
            elif chunk["type"] == "done":
                content, reasoning = chunk["content"], chunk.get("reasoning")
        await worker
        return content, reasoning
    finally:
        closed.set()


def _close_environment(session):
    env = session.env
    if env is None:
        return
    try:
        close = getattr(env, "close", None) or getattr(env, "shutdown", None)
        if close is not None:
            close()
    finally:
        session.env = None
        session.viser_port = None


async def _run_trial_async(
    session: Session,
    args: LaunchArgsCompat,
) -> TrialSummary | None:
    """Run a single trial asynchronously with WebSocket event emission.

    Args:
        session: The session containing config, env_factory, and WebSocket connections.
            The session.await_user_input_each_turn setting can be toggled during execution.
        args: Model query arguments.

    Returns:
        TrialSummary on completion, None if cancelled.
    """
    trial_start_time = time.time()
    trial = 1  # Interactive mode runs one trial at a time

    # Helper to emit events
    async def emit(event: WSEventBase) -> None:
        await session.emit(event)

    # Helper to check cancellation
    def is_cancelled() -> bool:
        return session.cancel_event.is_set()

    env_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="env")
    loop = asyncio.get_running_loop()

    async def run_in_env_thread(func, *args):
        return await loop.run_in_executor(env_executor, func, *args)

    def open_environment():
        env = instantiate(interactive_env_factory(session.env_factory))
        session.env = env
        session.visualization_mode = getattr(env, "visualization_mode", "camera")
        if session.visualization_mode == "viser":
            session.viser_port = getattr(env, "viser_port", None)
        return env

    stop_live_camera = None

    try:
        await session.set_state(SessionState.RUNNING)
        await emit(EnvironmentInitEvent(
            session_id=session.session_id,
            status="starting",
            message="Initializing environment...",
        ))
        env = await run_in_env_thread(open_environment)

        # Enable web UI logging on all API instances
        if hasattr(env, "_apis"):
            for api in env._apis.values():
                api.enable_webui(True)
            logger.info(f"Enabled web UI logging on {len(env._apis)} API(s)")

        # Get prompts from config
        multi_turn_prompt = session.env_factory["cfg"].get("multi_turn_prompt", None)
        task_only_prompt = session.env_factory["cfg"].get("task_only_prompt", None)

        # Reset environment
        await emit(EnvironmentInitEvent(
            session_id=session.session_id,
            status="resetting",
            message="Resetting environment...",
        ))
        # Reset and capture initial frame in the same thread to avoid
        # MuJoCo OpenGL context issues (osmesa contexts are thread-local).
        def _reset_and_render():
            obs, info = env.reset()
            return obs, info, _render_frame(env)

        obs, _, initial_frame = await run_in_env_thread(_reset_and_render)
        obs["full_prompt"] = copy.deepcopy(obs["full_prompt"])

        # Patch LIBERO task language into prompt template
        from capx.harness.trial import _patch_libero_goal
        _patch_libero_goal(env, obs)

        # Extract the actual (substituted) task prompt for the UI
        actual_task_prompt = None
        try:
            prompt_content = obs["full_prompt"][-1]["content"]
            if isinstance(prompt_content, list):
                actual_task_prompt = prompt_content[0].get("text", "")
            elif isinstance(prompt_content, str):
                actual_task_prompt = prompt_content
        except (KeyError, IndexError):
            pass

        await emit(EnvironmentInitEvent(
            session_id=session.session_id,
            status="complete",
            message="Environment ready",
            description_content=actual_task_prompt,
            visualization_mode=session.visualization_mode,
            viser_port=session.viser_port,
        ))
        low_level = getattr(env, "low_level_env", None)
        stop_live_camera = _start_live_camera(session, low_level)
        camera = await _publish_camera(session, initial_frame)
        if camera is None:
            await emit(CameraFrameEvent(session_id=session.session_id, source="simulation", status="unavailable"))

        # Keep environment operations on the worker that owns the render context.
        if session.config.get("record_video") and hasattr(env, "enable_video_capture"):
            await run_in_env_thread(lambda: env.enable_video_capture(True, clear=True))

        # Initialize tracking variables
        raw_code = None
        code_blocks: list[str] = []
        code_block_metadata: list[dict] = []
        code_block_idx = 0
        num_regenerations = 0
        num_finishes = 0
        all_responses: list[dict] = []
        visual_feedback_imgs = []
        visual_feedback_base64_history: list[str] = []
        stderr_history: list[str] = []

        info_step = {"sandbox_rc": -1, "stdout": "", "stderr": "", "task_completed": False}
        reward = 0.0
        terminated = truncated = False

        # Build image differencing args if needed
        visual_differencing_args = ModelQueryArgs(
            model=args.visual_differencing_model,
            server_url=args.visual_differencing_model_server_url,
            api_key=args.visual_differencing_model_api_key,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            debug=args.debug,
            request_options=args.visual_differencing_request_options,
        )

        use_visual_feedback = session.config.get("use_visual_feedback", False)
        use_img_differencing = session.config.get("use_img_differencing", False)

        # Camera preview is independent of whether a model receives the frame.
        initial_visual_feedback_base64 = None
        if camera is not None and (
            (use_visual_feedback and args.model in VLM_MODELS)
            or (use_img_differencing and visual_differencing_args.model in VLM_MODELS)
        ):
            initial_image, initial_visual_feedback_base64 = camera
            visual_feedback_imgs.extend((initial_image, initial_image))
            visual_feedback_base64_history.append(initial_visual_feedback_base64)
            await emit(VisualFeedbackEvent(
                session_id=session.session_id,
                image_base64=initial_visual_feedback_base64,
                description="Initial state",
            ))

        # Add visual feedback to prompt if enabled
        if use_visual_feedback and initial_visual_feedback_base64:
            obs["full_prompt"][-1]["content"][0]["text"] += (
                "\n\nIncluded below is an image of the initial state of the environment."
            )
            obs["full_prompt"][-1]["content"].append(
                {"type": "image_url", "image_url": {"url": initial_visual_feedback_base64}}
            )

        # Handle image differencing for initial state
        # Use task_only_prompt if provided, otherwise extract from the full prompt
        # (matches launch.py behaviour which deep-copies the prompt text)
        task_description = task_only_prompt or copy.deepcopy(
            obs["full_prompt"][-1]["content"][0]["text"]
        )
        if use_img_differencing and initial_visual_feedback_base64:

            await emit(EnvironmentInitEvent(
                session_id=session.session_id,
                status="building_description",
                message="Building initial environment description...",
            ))

            initial_env_description_prompt = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that describes the initial state of the environment with the goal of the task in mind. Do *NOT* write any code. Provide ONLY task-relevant information.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": task_description},
                        {"type": "text", "text": "Describe the initial state of the environment with the goal of the task in mind. Do *NOT* write any code. Provide ONLY task-relevant information."},
                        {"type": "image_url", "image_url": {"url": initial_visual_feedback_base64}},
                    ],
                },
            ]

            initial_env_description_out = await asyncio.to_thread(
                _query_model, visual_differencing_args, initial_env_description_prompt
            )
            initial_env_description = initial_env_description_out["content"]
            initial_visual_differencing_feedback = f"The initial state of the environment is described as follows:\n{initial_env_description}"
            obs["full_prompt"][-1]["content"][0]["text"] += f"\n\n{initial_visual_differencing_feedback}"

            await emit(EnvironmentInitEvent(
                session_id=session.session_id,
                status="description_complete",
                message="Environment description ready",
                description_content=initial_env_description,
            ))

        # Display the prompt to the user before generation starts
        prompt_text = ""
        for msg in obs["full_prompt"]:
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
            if content:
                prompt_text += f"**[{msg.get('role', 'unknown')}]**\n{content}\n\n"
        if prompt_text:
            await emit(EnvironmentInitEvent(
                session_id=session.session_id,
                status="description_complete",
                message="Task prompt",
                description_content=prompt_text.strip(),
            ))

        if is_cancelled():
            raise asyncio.CancelledError("Cancelled before initial code generation")

        # ========================================================================
        # Initial code generation (with streaming)
        # ========================================================================
        turn_number = 1  # Track multi-turn iterations (starts at 1)
        await emit(ModelStreamingStartEvent(
            session_id=session.session_id,
            phase=ThinkingPhase.INITIAL,
            turn_number=turn_number,
            model_name=args.model,
        ))

        logger.info("Querying model for initial code generation (streaming)")

        raw_code, reasoning = await _stream_model_response(session, args, obs["full_prompt"])

        if not raw_code:
            raise ValueError("Model returned empty response during streaming")

        initial_blocks = _extract_code(raw_code)
        code_blocks.extend(initial_blocks)
        code_block_metadata.extend([{"generation": 0, "regenerated": False}] * len(initial_blocks))

        session.total_code_blocks = len(code_blocks)

        await emit(ModelStreamingEndEvent(
            session_id=session.session_id,
            content=raw_code,
            reasoning=reasoning,
            code_blocks=initial_blocks,
            decision=DecisionType.INITIAL,
        ))

        all_responses.append({
            "block_idx": [code_block_idx],
            "code_blocks": initial_blocks,
            "decision": "initial",
            "reasoning": reasoning if reasoning else "",
        })

        # ========================================================================
        # Code execution loop
        # ========================================================================
        while code_block_idx < len(code_blocks) and code_block_idx <= MULTITURN_LIMIT:
            if is_cancelled():
                raise asyncio.CancelledError("Cancelled during code execution")

            code = code_blocks[code_block_idx]
            session.current_block_index = code_block_idx

            # Check for cancellation before executing (safety check)
            if is_cancelled():
                raise asyncio.CancelledError("Cancelled before code execution")

            await emit(CodeExecutionStartEvent(
                session_id=session.session_id,
                block_index=code_block_idx,
                code=code,
            ))

            logger.info(f"Executing code block {code_block_idx}")

            # Keep MuJoCo rendering on the same worker as the simulation step.
            def _step_and_render(code):
                preview = getattr(low_level, "enable_camera_preview", None) if stop_live_camera is not None else None
                with session.execution_worker():
                    if preview is not None:
                        preview(True)
                    try:
                        return env.step(code), _render_frame(env)
                    finally:
                        if preview is not None:
                            preview(False)

            exec_timeout = getattr(session, "execution_timeout", 180)
            try:
                (obs_next, reward, terminated, truncated, info_step), post_step_frame = await _run_execution_block(
                    session, run_in_env_thread, code_block_idx, _step_and_render, code, exec_timeout,
                )
            except asyncio.TimeoutError:
                logger.warning("Code block %s timed out after %s seconds", code_block_idx, exec_timeout)
                session.interrupt_execution()
                session.termination_reason = "execution_timeout"
                reason = f"Execution timed out after {exec_timeout} seconds."
                info_step = {"sandbox_rc": 1, "stdout": "", "stderr": reason, "task_completed": None}
                truncated = True
                await emit(CodeExecutionResultEvent(
                    session_id=session.session_id,
                    block_index=code_block_idx,
                    success=False,
                    stdout="",
                    stderr=reason,
                    reward=reward,
                    task_completed=None,
                ))
                break

            # Check for cancellation after executing (might have been stopped during execution)
            if is_cancelled():
                raise asyncio.CancelledError("Cancelled after code execution")

            await emit(CodeExecutionResultEvent(
                session_id=session.session_id,
                block_index=code_block_idx,
                success=info_step["sandbox_rc"] == 0,
                stdout=info_step["stdout"],
                stderr=info_step["stderr"],
                reward=reward,
                task_completed=info_step.get("task_completed"),
            ))

            camera = await _publish_camera(session, post_step_frame)
            code_block_idx += 1
            obs = obs_next

            # ====================================================================
            # Multi-turn decision
            # ====================================================================
            if multi_turn_prompt:
                # Compute the executed and remaining code blocks
                # import pdb; pdb.set_trace()
                executed_code = "# Prior executed code blocks:\n"
                for block_idx in range(code_block_idx):
                    if block_idx < code_block_idx - 1:
                        executed_code += f"# Code block {block_idx}\n{code_blocks[block_idx]}\n"
                    else:
                        executed_code += f"\n\n# Last executed code block (Code block {block_idx}):\n{code_blocks[block_idx]}\n"
                # executed_code = "\n".join(code_blocks[:code_block_idx])
                # remaining_code = "\n".join(code_blocks[code_block_idx:])
                # Check for episode termination
                if "terminated episode" in info_step["stderr"]:
                    truncated = True
                    break

                # Build multi-turn prompt
                complete_multi_turn_prompt = multi_turn_prompt.format(
                    executed_code=executed_code,
                    console_stdout=info_step["stdout"],
                    console_stderr=info_step["stderr"],
                )

                if info_step["stderr"]:
                    stderr_history.append(info_step["stderr"])

                visual_feedback_base64 = None
                if camera is not None and (
                    (use_visual_feedback and args.model in VLM_MODELS)
                    or (use_img_differencing and visual_differencing_args.model in VLM_MODELS)
                ):
                    visual_feedback_img, visual_feedback_base64 = camera
                    visual_feedback_imgs.append(visual_feedback_img)
                    visual_feedback_base64_history.append(visual_feedback_base64)
                    await emit(VisualFeedbackEvent(
                        session_id=session.session_id,
                        image_base64=visual_feedback_base64,
                    ))

                # Image differencing
                visual_differencing_feedback = None
                if use_img_differencing and len(visual_feedback_base64_history) >= 2:
                    visual_differencing_prompt = [
                        {
                            "role": "system",
                            "content": "You are a helpful assistant that describes the difference between the current state of the environment and the previous state of the environment with the goal of the task in mind and whether the task has been completed. Do *NOT* write any code.",
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": task_description},
                                {"type": "text", "text": "Describe the difference between the current state of the environment and the previous state of the environment with the goal of the task in mind and whether the task has been completed. Do *NOT* write any code.."},
                                {"type": "text", "text": "Previous state:"},
                                {"type": "image_url", "image_url": {"url": visual_feedback_base64_history[-2]}},
                                {"type": "text", "text": "Current state:"},
                                {"type": "image_url", "image_url": {"url": visual_feedback_base64_history[-1]}},
                            ],
                        },
                    ]
                    img_diff_response = await asyncio.to_thread(
                        _query_model, visual_differencing_args, visual_differencing_prompt
                    )
                    visual_differencing_feedback = img_diff_response.get("content") if img_diff_response else None

                    # Emit image analysis event for visualization
                    if visual_differencing_feedback:
                        await emit(ImageAnalysisEvent(
                            session_id=session.session_id,
                            analysis_type="state_comparison",
                            content=visual_differencing_feedback,
                            model_used=visual_differencing_args.model,
                        ))

                # Check for user injection - only pause if explicitly requested
                # Read from session to allow dynamic toggling during trial
                if session.await_user_input_each_turn:
                    # Drain any leftover items from previous resumes to prevent auto-continue
                    while not session.user_injection_queue.empty():
                        try:
                            session.user_injection_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break

                    await session.set_state(SessionState.AWAITING_USER_INPUT)
                    await emit(UserPromptRequestEvent(
                        session_id=session.session_id,
                        current_state_summary=f"Executed {code_block_idx} of {len(code_blocks)} code blocks. Reward: {reward:.3f}",
                        executed_code_blocks=code_block_idx,
                    ))

                    # Wait for user input with timeout
                    try:
                        user_text = await asyncio.wait_for(
                            session.user_injection_queue.get(),
                            timeout=300.0,  # 5 minute timeout
                        )
                        # Append user text to multi-turn prompt if not empty
                        if user_text:
                            complete_multi_turn_prompt += f"\n\nUser feedback: {user_text}"
                            logger.info(f"User injected: {user_text[:100]}...")
                    except asyncio.TimeoutError:
                        logger.info("User input timeout, continuing without injection")

                    await session.set_state(SessionState.RUNNING)

                if is_cancelled():
                    raise asyncio.CancelledError("Cancelled during multi-turn")

                # Zero out visual feedback if not using it
                if not use_visual_feedback:
                    visual_feedback_base64 = None

                # Build and query for decision (with streaming)
                turn_number += 1
                await emit(ModelStreamingStartEvent(
                    session_id=session.session_id,
                    phase=ThinkingPhase.MULTI_TURN,
                    turn_number=turn_number,
                    model_name=args.model,
                ))

                build_decision_prompt = (_build_multi_turn_decision_prompt_legacy
                                         if args.use_legacy_multi_turn_decision_prompt
                                         else _build_multi_turn_decision_prompt)
                multi_turn_decision_prompt = build_decision_prompt(
                    obs, complete_multi_turn_prompt, visual_feedback_base64, visual_differencing_feedback,
                )

                mt_content, mt_reasoning = await _stream_model_response(session, args, multi_turn_decision_prompt)

                if not mt_content:
                    logger.warning("Model returned no multi-turn decision")
                    decision, new_code = "finish", None
                    reasoning = None
                else:
                    reasoning = mt_reasoning
                    decision, new_code = _parse_multi_turn_decision(mt_content)

                if decision == "regenerate":
                    logger.info("Model chose to regenerate code")
                    new_blocks = _extract_code(new_code)

                    await emit(ModelStreamingEndEvent(
                        session_id=session.session_id,
                        content=mt_content,
                        reasoning=reasoning,
                        code_blocks=new_blocks,
                        decision=DecisionType.REGENERATE,
                    ))

                    all_responses.append({
                        "multi_turn_prompt": multi_turn_decision_prompt,
                        "block_idx": [code_block_idx],
                        "code_blocks": new_blocks,
                        "decision": "regenerate",
                        "reasoning": reasoning if reasoning else "",
                    })

                    # Replace remaining blocks
                    del code_blocks[code_block_idx:]
                    del code_block_metadata[code_block_idx:]
                    code_blocks.extend(new_blocks)
                    code_block_metadata.extend([
                        {"generation": num_regenerations + 1, "regenerated": True, "regenerated_at_idx": code_block_idx}
                    ] * len(new_blocks))

                    num_regenerations += 1
                    session.num_regenerations = num_regenerations
                    session.total_code_blocks = len(code_blocks)

                elif decision == "finish":
                    model_finished = re.search(r"(?m)^[ \t]*FINISH\b", mt_content or "") is not None
                    if model_finished:
                        num_finishes += 1
                    else:
                        session.termination_reason = (
                            "model_decision_unrecognized" if mt_content else "model_empty_response"
                        )
                    decision_type = DecisionType.FINISH if model_finished else DecisionType.NO_DECISION
                    await emit(ModelStreamingEndEvent(
                        session_id=session.session_id,
                        content=mt_content or "",
                        reasoning=reasoning,
                        code_blocks=[],
                        decision=decision_type,
                    ))
                    all_responses.append({
                        "multi_turn_prompt": multi_turn_decision_prompt,
                        "decision": decision_type.value,
                        "reasoning": reasoning if reasoning else new_code if new_code else "",
                    })
                    break

            logger.info(f"Code block {code_block_idx} done, {len(code_blocks)} total blocks")

        # ========================================================================
        # Trial complete
        # ========================================================================
        logger.info("Trial execution complete")

        # Build final code with annotations
        annotated_blocks = []
        for i, (block, metadata) in enumerate(zip(code_blocks, code_block_metadata, strict=False)):
            header = f"# Code block {i}"
            if metadata.get("regenerated"):
                header += f" (regenerated at step {metadata.get('regenerated_at_idx', '?')})"
            annotated_blocks.append(f"{header}\n{block}")

        final_code = "\n\n".join(annotated_blocks)

        # Handle sandbox_rc override for max steps
        if "executing action in terminated episode" in info_step.get("stderr", ""):
            info_step["sandbox_rc"] = 0

        stderr = "\n\n".join(stderr_history) if stderr_history else info_step.get("stderr", "")

        log_lines = [
            "-" * 100,
            "Generated program:",
            final_code,
            "\n\nEnvironment response:",
            f"  Sandbox failed: {info_step['sandbox_rc']}",
            f"  Stdout: {info_step['stdout']}",
            f"  Stderr: {stderr}",
            f"  Reward: {reward}",
            f"  Task Completed: {info_step.get('task_completed', 'N/A')}",
            f"  Terminated: {terminated}, Truncated: {truncated}",
            f"  Num Regenerations: {num_regenerations}",
            f"  Num Finishes: {num_finishes}",
            f"  Num Code Blocks: {len(code_blocks)}",
            "-" * 100,
        ]

        # Save artifacts if output_dir configured
        code_path = None
        output_dir = session.config.get("output_dir")
        if output_dir:
            logger.info(f"Saving trial artifacts to: {output_dir}")
            code_path = await asyncio.to_thread(
                _save_trial_artifacts,
                session.config,
                trial,
                info_step["sandbox_rc"],
                reward,
                bool(info_step.get("task_completed")),
                final_code,
                raw_code,
                all_responses,
                log_lines,
                visual_feedback_imgs,
            )
            logger.info(f"Trial artifacts saved to: {code_path}")

            # Save execution histories
            all_exec_histories = execution_logger.get_all_histories()
            if all_exec_histories:
                from pathlib import Path
                exec_history_dir = Path(output_dir) / "execution_history"
                for history in all_exec_histories:
                    await asyncio.to_thread(history.save_to_directory, exec_history_dir)
                logger.info(f"Saved {len(all_exec_histories)} execution histories to: {exec_history_dir}")

            # Save video if configured
            if session.config.get("record_video") and hasattr(env, "get_video_frames"):
                frames = await run_in_env_thread(lambda: env.get_video_frames(clear=True))
                if frames:
                    video_dir = os.path.join(
                        output_dir,
                        f"trial_{trial:02d}_sandboxrc_{info_step['sandbox_rc']}_reward_{reward:.3f}_taskcompleted_{int(bool(info_step.get('task_completed')))}",
                    )
                    await asyncio.to_thread(
                        _write_video,
                        frames,
                        video_dir,
                        suffix=f"{reward:.3f}",
                    )
        else:
            logger.info("No output_dir configured, skipping artifact save")

        completed = info_step.get("task_completed")
        task_completed = bool(completed) if completed is not None else None
        session.termination_reason = session.termination_reason or (
            "model_finish" if num_finishes else "environment_terminated" if terminated
            else "environment_truncated" if truncated else "code_exhausted"
        )

        trial_end_time = time.time()
        logger.info("Trial completed in %.2f seconds", trial_end_time - trial_start_time)
        return TrialSummary(
            trial=trial,
            success=task_completed is True,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            sandbox_rc=info_step["sandbox_rc"],
            log="\n".join(log_lines),
            task_completed=task_completed,
            code_path=code_path,
            num_regenerations=num_regenerations,
            num_finishes=num_finishes,
            num_code_blocks=len(code_blocks),
        )

    finally:
        try:
            if stop_live_camera is not None:
                await stop_live_camera()
        finally:
            cleanup = loop.run_in_executor(env_executor, _close_environment, session)
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await asyncio.shield(cleanup)
                raise
            finally:
                env_executor.shutdown(wait=False)
