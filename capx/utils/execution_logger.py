"""Execution logger for detailed code execution feedback.

This module provides functions to log execution steps during code execution.
It works in both web UI mode (with WebSocket emission) and CLI mode (standalone).
Steps can be retrieved for VLM analysis or saved to disk.

Usage in API code (e.g., agibot_api.py):
    from capx.utils.execution_logger import log_step, log_step_update

    # Before an operation
    log_step("SAM3 Segmentation", "Querying SAM3 for 'red cube'...")

    # After operation completes
    result_image = ...
    log_step_update(images=[result_image], text="Found 3 instances")

    # Or in one call with images
    log_step("IK Planning", "Planning trajectory...", images=[before_img])

For VLM analysis:
    from capx.utils.execution_logger import get_execution_steps_with_images

    steps = get_execution_steps_with_images()
    # Returns list of dicts with 'tool', 'description', 'images', 'num_images'
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock
from typing import Any, Awaitable, Callable, Iterator
from uuid import uuid4

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    """Get current UTC time as ISO format string."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ExecutionStep:
    """A single execution step with tool name, text, and optional images."""

    tool_name: str
    text: str
    images: list[str] = field(default_factory=list)  # Base64 encoded images
    timestamp: str = field(default_factory=_utc_now_iso)
    step_index: int = 0
    highlight: bool = False  # If True, display with highlighted color scheme
    attempt_id: str | None = None
    block_id: str | None = None
    step_id: str | None = None
    status: str | None = None
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "tool_name": self.tool_name,
            "text": self.text,
            "images": self.images,
            "timestamp": self.timestamp,
            "step_index": self.step_index,
            "highlight": self.highlight,
        }
        result.update((name, value) for name in ("attempt_id", "block_id", "step_id", "status", "details")
                      if (value := getattr(self, name)) is not None)
        return result

    def to_vlm_format(self, include_images: bool = True) -> dict[str, Any]:
        """Format for VLM analysis - can include images as base64."""
        result: dict[str, Any] = {
            "tool": self.tool_name,
            "description": self.text,
            "timestamp": self.timestamp,
        }
        if include_images and self.images:
            result["images"] = self.images
            result["num_images"] = len(self.images)
        return result


@dataclass
class ExecutionHistory:
    """Collection of execution steps for a code execution."""

    steps: list[ExecutionStep] = field(default_factory=list)
    code_block_index: int = 0
    start_time: str = field(default_factory=_utc_now_iso)
    end_time: str | None = None

    def add_step(self, step: ExecutionStep) -> None:
        step.step_index = len(self.steps)
        self.steps.append(step)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code_block_index": self.code_block_index,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_vlm_summary(self, include_image_counts: bool = True) -> str:
        """Generate a text summary suitable for VLM analysis.

        Args:
            include_image_counts: Whether to mention image counts in the summary
        """
        lines = [f"## Execution History (Code Block {self.code_block_index})"]
        lines.append(f"Started: {self.start_time}")
        if self.end_time:
            lines.append(f"Ended: {self.end_time}")
        lines.append("")

        for i, step in enumerate(self.steps):
            lines.append(f"### Step {i + 1}: {step.tool_name}")
            lines.append(step.text)
            if include_image_counts and step.images:
                lines.append(f"*({len(step.images)} image(s) captured)*")
            lines.append("")

        return "\n".join(lines)

    def get_steps_for_vlm(self, include_images: bool = True) -> list[dict[str, Any]]:
        """Get steps in a format suitable for VLM message construction."""
        return [s.to_vlm_format(include_images) for s in self.steps]

    def save_to_directory(self, output_dir: Path | str) -> None:
        """Save execution history to a directory."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save JSON metadata
        history_file = output_dir / f"execution_history_block_{self.code_block_index}.json"
        # Save without images in JSON (too large)
        history_data = {
            "code_block_index": self.code_block_index,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "steps": [{
                "tool_name": s.tool_name,
                "text": s.text,
                "num_images": len(s.images),
                "timestamp": s.timestamp,
                "step_index": s.step_index,
            } for s in self.steps],
        }
        history_file.write_text(json.dumps(history_data, indent=2))

        # Save images separately
        for step in self.steps:
            for img_idx, img_b64 in enumerate(step.images):
                img_file = output_dir / f"block_{self.code_block_index}_step_{step.step_index}_img_{img_idx}.jpg"
                try:
                    img_data = base64.b64decode(img_b64)
                    img_file.write_bytes(img_data)
                except Exception as e:
                    logger.warning(f"Failed to save image: {e}")


@dataclass(eq=False)
class _ExecutionSession:
    attempt_id: str
    histories: list[ExecutionHistory] = field(default_factory=list)
    lock: Any = field(default_factory=Lock)
    closed: bool = False


@dataclass(eq=False)
class _ExecutionContext:
    session: _ExecutionSession
    history: ExecutionHistory
    emit_callback: Callable[[ExecutionStep], None] | None = None
    emit_callback_async: Callable[[ExecutionStep], Awaitable[None]] | None = None
    loop: asyncio.AbstractEventLoop | None = None
    lock: Any = field(default_factory=RLock)
    closed: bool = False


@dataclass(frozen=True)
class StepHandle:
    """A reference to a particular tool call within its original code block."""

    _context: _ExecutionContext = field(repr=False)
    step_index: int


_session: ContextVar[_ExecutionSession | None] = ContextVar("execution_session", default=None)
_context: ContextVar[_ExecutionContext | None] = ContextVar("execution_context", default=None)
_last_step: ContextVar[StepHandle | None] = ContextVar("execution_step", default=None)
_auto_init: ContextVar[bool] = ContextVar("execution_auto_init", default=True)


def current_attempt_id() -> str | None:
    session = _session.get()
    return session.attempt_id if session is not None and not session.closed else None


@contextmanager
def execution_session(attempt_id: str | None = None) -> Iterator[None]:
    """Isolate histories and execution contexts for one attempt."""
    session = _ExecutionSession(attempt_id or uuid4().hex)
    session_token = _session.set(session)
    block_token = _context.set(None)
    step_token = _last_step.set(None)
    auto_init_token = _auto_init.set(_auto_init.get())
    try:
        yield
    finally:
        _finish_context(_context.get())
        with session.lock:
            session.closed = True
        _auto_init.reset(auto_init_token)
        _last_step.reset(step_token)
        _context.reset(block_token)
        _session.reset(session_token)


def _active_session() -> _ExecutionSession:
    session = _session.get()
    if session is None or session.closed:
        session = _ExecutionSession(uuid4().hex)
        _session.set(session)
    return session


def _new_context(
    code_block_index: int,
    emit_callback: Callable[[ExecutionStep], None] | None,
    emit_callback_async: Callable[[ExecutionStep], Awaitable[None]] | None,
) -> _ExecutionContext:
    loop = None
    if emit_callback_async is not None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            pass
    return _ExecutionContext(_active_session(), ExecutionHistory(code_block_index=code_block_index),
                             emit_callback, emit_callback_async, loop)


def _finish_context(context: _ExecutionContext | None) -> ExecutionHistory | None:
    if context is None:
        return None
    with context.lock:
        if context.closed:
            return None
        context.closed = True
        context.history.end_time = _utc_now_iso()
        context.emit_callback = context.emit_callback_async = None
        with context.session.lock:
            if not context.session.closed:
                context.session.histories.append(context.history)
        return context.history


@contextmanager
def execution_context(
    code_block_index: int = 0,
    *,
    emit_callback: Callable[[ExecutionStep], None] | None = None,
    emit_callback_async: Callable[[ExecutionStep], Awaitable[None]] | None = None,
) -> Iterator[ExecutionHistory]:
    """Open one code-block history, which can cross a worker via copy_context()."""
    context = _new_context(code_block_index, emit_callback, emit_callback_async)
    block_token = _context.set(context)
    step_token = _last_step.set(None)
    try:
        yield context.history
    finally:
        _finish_context(context)
        _last_step.reset(step_token)
        _context.reset(block_token)


def is_execution_observed() -> bool:
    """Whether an active block is subscribed to tool observations."""
    context = _context.get()
    return (
        context is not None and not context.closed and not context.session.closed
        and (context.emit_callback is not None or context.emit_callback_async is not None)
    )


def _encode_image(image: np.ndarray | Image.Image | str) -> str:
    """Encode image to base64 string."""
    if isinstance(image, str):
        # Already base64 or file path
        if image.startswith("data:") or len(image) > 1000:
            # Likely already base64
            if image.startswith("data:"):
                return image.split(",", 1)[-1]
            return image
        # File path
        with open(image, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    # PIL Image
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def init_execution_context(
    code_block_index: int = 0,
    emit_callback: Callable[[ExecutionStep], None] | None = None,
    emit_callback_async: Callable[[ExecutionStep], Awaitable[None]] | None = None,
) -> None:
    """Open a block in the current context for callers using explicit init/finalize."""
    _finish_context(_context.get())
    _context.set(_new_context(code_block_index, emit_callback, emit_callback_async))
    _last_step.set(None)


def finalize_execution_context() -> ExecutionHistory | None:
    """Finalize the current block without changing any other active context."""
    history = _finish_context(_context.get())
    _context.set(None)
    _last_step.set(None)
    return history


def clear_all_histories() -> None:
    """Clear histories in the current session only."""
    finalize_execution_context()
    session = _session.get()
    if session is not None:
        with session.lock:
            session.histories.clear()


def get_all_histories() -> list[ExecutionHistory]:
    """Return completed histories belonging to the current session."""
    session = _session.get()
    if session is None:
        return []
    with session.lock:
        return session.histories.copy()


def get_current_history() -> ExecutionHistory | None:
    """Return the active block in the current context, if any."""
    context = _context.get()
    return context.history if context is not None and not context.closed and not context.session.closed else None


def set_auto_init(enabled: bool) -> None:
    """Control implicit block creation for standalone logging in this context."""
    _auto_init.set(enabled)


def _encoded_images(images):
    encoded = []
    if images is not None:
        for image in images if isinstance(images, list) else [images]:
            try:
                encoded.append(_encode_image(image))
            except Exception:
                logger.warning("Failed to encode execution image", exc_info=True)
    return encoded


def _copy_details(details: dict[str, Any] | None) -> dict[str, Any] | None:
    try:
        return deepcopy(details) if isinstance(details, dict) else None
    except Exception:
        logger.warning("Could not copy execution detail", exc_info=True)
        return None


def _emit_step(context: _ExecutionContext, step: ExecutionStep) -> None:
    if context.emit_callback is not None:
        try:
            context.emit_callback(replace(step, images=step.images.copy(), details=_copy_details(step.details)))
        except Exception:
            logger.warning("Failed to emit execution step", exc_info=True)

    loop, callback = context.loop, context.emit_callback_async
    if loop is not None and callback is not None and loop.is_running():
        try:
            snapshot = replace(step, images=step.images.copy(), details=_copy_details(step.details))

            async def emit():
                try:
                    await callback(snapshot)
                except Exception:
                    logger.warning("Failed to emit asynchronous execution step", exc_info=True)

            loop.call_soon_threadsafe(lambda: loop.create_task(emit()))
        except RuntimeError:
            logger.warning("Execution event loop closed before emitting step")


def log_step(
    tool_name: str,
    text: str,
    images: list[np.ndarray | Image.Image | str] | np.ndarray | Image.Image | str | None = None,
    highlight: bool = False,
    *,
    status: str | None = None,
    details: dict[str, Any] | None = None,
) -> StepHandle | None:
    """Record a step and return a handle for later updates to that exact tool call."""
    context = _context.get()
    if context is None and _auto_init.get():
        init_execution_context()
        context = _context.get()
    if context is None or context.closed or context.session.closed:
        return None

    step = ExecutionStep(tool_name, text, _encoded_images(images), highlight=highlight,
                         attempt_id=context.session.attempt_id, block_id=str(context.history.code_block_index),
                         step_id=uuid4().hex, status=status, details=_copy_details(details))
    with context.lock:
        if context.closed or context.session.closed:
            return None
        context.history.add_step(step)
        handle = StepHandle(context, step.step_index)
        _last_step.set(handle)
        _emit_step(context, step)
        return handle


def log_step_update(
    text: str | None = None,
    images: list[np.ndarray | Image.Image | str] | np.ndarray | Image.Image | str | None = None,
    *,
    step: StepHandle | None = None,
    status: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Update a specific tool call or the last one made in this execution context."""
    handle = step if step is not None else _last_step.get()
    context = _context.get()
    if handle is None or handle._context is not context or context.closed or context.session.closed:
        return

    encoded = _encoded_images(images)
    detail_update = _copy_details(details)
    with context.lock:
        if context.closed or context.session.closed or not 0 <= handle.step_index < len(context.history.steps):
            return
        stored = context.history.steps[handle.step_index]
        if text:
            stored.text = f"{stored.text}\n\n{text}"
        stored.images.extend(encoded)
        if status is not None:
            stored.status = status
        if detail_update:
            stored.details = {**(stored.details or {}), **detail_update}
        _emit_step(context, stored)


def get_execution_summary_for_vlm(
    include_image_counts: bool = True,
    max_history_blocks: int | None = None,
) -> str:
    """Get a formatted execution summary suitable for VLM prompts.

    Args:
        include_image_counts: Whether to mention image counts in the summary
        max_history_blocks: Maximum number of history blocks to include (None = all)

    Returns:
        Markdown-formatted execution summary
    """
    histories = get_all_histories()
    if max_history_blocks is not None:
        histories = histories[-max_history_blocks:]

    if not histories:
        return "No execution history available."

    summaries = [h.to_vlm_summary(include_image_counts) for h in histories]
    return "\n\n---\n\n".join(summaries)


def get_execution_steps_with_images(
    max_steps: int | None = None,
) -> list[dict[str, Any]]:
    """Get execution steps with images for VLM analysis.

    This returns a list of steps that can be used to construct
    VLM messages with interleaved text and images.

    Args:
        max_steps: Maximum number of steps to return (None = all)

    Returns:
        List of step dicts with 'tool', 'description', 'images', 'num_images'
    """
    all_steps = []
    for history in get_all_histories():
        all_steps.extend(history.get_steps_for_vlm(include_images=True))

    if max_steps is not None:
        all_steps = all_steps[-max_steps:]

    return all_steps
