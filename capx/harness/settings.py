"""Evaluation options for an episode, independent of the robot implementation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from capx.harness.telemetry import Observer
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from capx.llm.client import ModelRequestOptions


@dataclass(frozen=True)
class CameraLabels:
    """Names and camera IDs for onboard visual feedback."""

    robot: str
    main: str
    main_id: str
    wrist: str
    wrist_id: str


@dataclass(frozen=True)
class TrialOptions:
    """Explicit budgets and feedback options for an evaluation."""

    timeout_seconds: int = 1000
    max_code_blocks: int = 11
    coding_request: ModelRequestOptions | None = None
    visual_request: ModelRequestOptions | None = None
    cameras: CameraLabels | None = None
    console_feedback: Callable[[str], str] | None = None
    observer: Observer | None = None

    def __post_init__(self) -> None:
        if self.timeout_seconds < 1:
            raise ValueError("Trial timeout must be positive")
        if self.max_code_blocks < 1:
            raise ValueError("Code block budget must be positive")


DEFAULT_TRIAL_OPTIONS = TrialOptions()
