"""Optional, write-only observations of the existing trial loop."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

Observer = Callable[..., None]
logger = logging.getLogger(__name__)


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

    def send(kind: str, **fields: Any) -> None:
        try:
            observer(kind, **{**fields, "attempt_id": attempt_id, "block_id": str(block)})
        except Exception:
            logger.warning("Could not write trial observation", exc_info=True)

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
