"""Optional, write-only observations of the existing trial loop."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

Observer = Callable[..., None]
logger = logging.getLogger(__name__)


@contextmanager
def observe_block(observer: Observer | None, block: int, code: str) -> Iterator[Observer | None]:
    if observer is None:
        yield None
        return

    def emit(kind: str, **fields: Any) -> None:
        try:
            observer(kind, block_id=str(block), **fields)
        except Exception:
            logger.warning("Could not write trial observation", exc_info=True)

    from capx.utils import execution_logger

    def on_step(step: execution_logger.ExecutionStep) -> None:
        emit("tool.step", **step.to_dict())

    emit("execution.started", code=code)
    # A recorded Route 2 attempt owns its worker process; do not share the
    # original logger's module-level context across concurrent attempts.
    execution_logger.init_execution_context(block, emit_callback=on_step)
    try:
        yield emit
    except BaseException as error:
        emit("execution.finished", error_type=type(error).__name__)
        raise
    finally:
        execution_logger.finalize_execution_context()
