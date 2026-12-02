"""Optional, write-only observations of the existing trial loop."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any

Observer = Callable[..., None]
logger = logging.getLogger(__name__)
_observation: ContextVar[dict[str, Any] | None] = ContextVar("trial_observation", default=None)


def observation_fields() -> dict[str, Any]:
    """Snapshot the caller's current round, phase, and request purpose."""
    return dict(_observation.get() or {})


def _send(observer: Observer, kind: str, **fields: Any) -> None:
    try:
        observer(kind, **fields)
    except Exception:
        logger.warning("Could not write trial observation", exc_info=True)


@contextmanager
def observe_phase(observer: Observer | None, phase: str, *, round_number: int | None = None) -> Iterator[None]:
    """Mark a real evaluation phase and scope observations to that phase."""
    fields: dict[str, str | int] = {"phase": phase}
    if round_number is not None:
        fields["round"] = round_number
    token = _observation.set(fields)
    try:
        if observer is not None:
            _send(observer, "round.phase", **fields)
        yield
    finally:
        _observation.reset(token)


@contextmanager
def observe_model_request(purpose: str, role: str | None = None) -> Iterator[None]:
    """Label an actual model call without touching its request or options."""
    token = _observation.set({**observation_fields(), "purpose": purpose, "role": role or purpose})
    try:
        yield
    finally:
        _observation.reset(token)


def trial_observation_scope(observer: Observer | None):
    if observer is None:
        return nullcontext()

    from capx.utils import execution_logger

    attempt_id = os.environ.get("CAPX_WEB_ATTEMPT_ID") or execution_logger.current_attempt_id()
    return execution_logger.execution_session(attempt_id)


@contextmanager
def observe_block(observer: Observer | None, block: int, code: str) -> Iterator[Observer | None]:
    if observer is None:
        yield None
        return

    from capx.utils import execution_logger

    attempt_id = None
    finished = None

    phase_fields = observation_fields()

    def send(kind: str, **fields: Any) -> None:
        _send(observer, kind, **{**fields, **phase_fields, "attempt_id": attempt_id, "block_id": str(block)})

    def emit(kind: str, **fields: Any) -> None:
        nonlocal finished
        if kind == "execution.finished":
            finished = fields
        else:
            send(kind, **fields)

    def on_step(step: execution_logger.ExecutionStep) -> None:
        send("tool.step", **step.to_dict())

    try:
        with execution_logger.execution_context(block, emit_callback=on_step):
            attempt_id = execution_logger.current_attempt_id()
            send("execution.started", code=code)
            finished = {}
            try:
                yield emit
            except BaseException as error:
                finished = {"error_type": type(error).__name__}
                raise
    finally:
        if finished is not None:
            send("execution.finished", **finished)
