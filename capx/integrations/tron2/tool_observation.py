"""Observation of the existing TRON2 tool calls without extra robot commands."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial, wraps
from inspect import getdoc, signature
from itertools import islice
from math import isfinite

import numpy as np

from capx.utils import execution_logger


@dataclass
class _Call:
    feedback: list[dict] = field(default_factory=list)
    images: list[np.ndarray] = field(default_factory=list)


_current_call: ContextVar[_Call | None] = ContextVar("tron2_tool_call", default=None)


def record_feedback(operation, *, image=None, **details):
    """Keep facts and camera frames already obtained by a running tool."""
    call = _current_call.get()
    if call is None:
        return
    if len(call.feedback) < 20:
        call.feedback.append({"operation": operation, **details})
    if (len(call.images) < 3 and type(image) is np.ndarray and image.size <= 9_000_000
            and image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8):
        call.images.append(image)


def _summary(value, depth=0):
    value_type = type(value)
    if value is None or value_type is bool:
        return value
    if value_type is str:
        return value[:500]
    if value_type is int:
        return value if value.bit_length() <= 256 else "Large integer"
    if value_type is float:
        return value if isfinite(value) else None
    if isinstance(value, np.generic):
        if value.dtype.kind in "biu":
            return _summary(value.item(), depth)
        if value.dtype.kind == "f":
            return _summary(float(value), depth)
        return value_type.__name__
    if isinstance(value, np.ndarray):
        if value.ndim <= 2 and value.size <= 16 and value.dtype.kind in "biuf":
            return _summary(value.tolist(), depth)
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if depth < 5 and value_type is dict:
        return {key[:80]: _summary(item, depth + 1) for key, item in islice(value.items(), 30) if type(key) is str}
    if depth < 5 and value_type in {tuple, list}:
        if len(value) <= 20:
            return [_summary(item, depth + 1) for item in value]
        return {"count": len(value)}
    return value_type.__name__


def _rejects(result):
    return (result is False or type(result) is dict
            and (result.get("ok") is False or result.get("plan_ok") is False))


def _finish(step, status, details, images):
    try:
        execution_logger.log_step_update(step=step, status=status, details=_summary(details), images=images)
    except Exception:
        # Observation must never change a tool result or replace its exception.
        pass


def observe_tool(function=None, *, rejects=_rejects):
    """Observe one advertised call while preserving its signature and result."""
    if function is None:
        return partial(observe_tool, rejects=rejects)
    parameters = signature(function)
    description = (getdoc(function) or function.__name__).splitlines()[0]

    @wraps(function)
    def wrapper(*args, **kwargs):
        if _current_call.get() is not None or not execution_logger.is_execution_observed():
            return function(*args, **kwargs)
        try:
            bound = parameters.bind(*args, **kwargs)
            bound.apply_defaults()
            inputs = {name: value for name, value in bound.arguments.items() if name != "self"}
        except TypeError:
            # Let the original call produce its own error for invalid arguments.
            inputs = {}
        try:
            step = execution_logger.log_step(function.__name__, description, status="started",
                                             details={"input": _summary(inputs)})
        except Exception:
            step = None
        if step is None:
            return function(*args, **kwargs)
        call = _Call()
        token = _current_call.set(call)
        try:
            result = function(*args, **kwargs)
        except BaseException as error:
            _finish(step, "error", {"error": {"type": type(error).__name__, "arguments": error.args},
                                    "feedback": call.feedback}, call.images)
            raise
        else:
            try:
                status = "rejected" if rejects(result) else "succeeded"
                _finish(step, status, {"result": result, "feedback": call.feedback}, call.images)
            except Exception:
                pass
            return result
        finally:
            _current_call.reset(token)

    return wrapper
