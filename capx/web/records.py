"""Versioned observation records; old dashboard archives are never imported."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import tempfile
import time
from typing import Any, Literal, TypedDict

VERSION = 1
DIRECTORY = "web-v1"
logger = logging.getLogger(__name__)

EventKind = Literal[
    "attempt.state", "model.request", "model.delta", "model.response",
    "camera.frame", "media.ready", "log.message", "execution.started", "execution.finished",
    "tool.step", "metrics.recorded",
]


class Event(TypedDict):
    version: int
    batchId: str
    trialId: str
    attemptId: str
    seq: int
    timestamp: str
    elapsedMs: int
    kind: EventKind
    data: dict[str, Any]


def write_record(path: Path, value: dict) -> None:
    payload = json.dumps(value, allow_nan=False, ensure_ascii=False)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


class AttemptRecorder:
    def __init__(self, attempt: Path, batch: str, trial: str, *, seed: int, task: str, profile: str, model: str):
        self.root = attempt / DIRECTORY
        self.root.mkdir()
        self.attempt = attempt
        self.ids = {"batchId": batch, "trialId": trial, "attemptId": f"{batch}:{trial}:{attempt.name}"}
        self.started = time.monotonic()
        self.seq = 0
        self.last_frame = float("-inf")
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.meta = {
            **self.ids, "version": VERSION, "seed": seed, "task": task, "profile": profile,
            "robot": "TRON2", "model": model, "mode": "evaluation", "startedAt": self.started_at,
            "state": "running", "cameraSources": [{"id": "simulation", "label": "Simulation camera"}],
        }
        write_record(self.root / "attempt.json", self.meta)
        self.emit("attempt.state", state="running")

    def emit(self, kind: EventKind, **data: Any) -> None:
        event: Event = {
            **self.ids, "version": VERSION, "seq": self.seq,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsedMs": max(0, round((time.monotonic() - self.started) * 1000)),
            "kind": kind, "data": data,
        }
        write_record(self.root / f"{self.seq:08d}.json", event)
        self.seq += 1

    def capture(self, event: dict) -> None:
        """Bridge the live producer; never read records from the legacy format."""
        kind = event.get("type")
        try:
            if kind == "frame":
                # The existing recorder has already written the latest JPEG.
                now = time.monotonic()
                if (self.attempt / "latest.jpg").is_file() and now - self.last_frame >= 1:
                    self.emit("camera.frame", sourceId="simulation", asset="latest.jpg")
                    self.last_frame = now
            elif kind in ("request", "delta", "reply"):
                mapping = {"request": "model.request", "delta": "model.delta", "reply": "model.response"}
                self.emit(mapping[kind], **{k: v for k, v in event.items() if k != "type"})
            elif kind == "observation":
                observed_kind = event.get("kind")
                if observed_kind in ("execution.started", "execution.finished", "tool.step"):
                    self.emit(observed_kind, **{k: v for k, v in event.items() if k not in {"type", "kind"}})
            elif kind == "note":
                self.emit("log.message", **{k: v for k, v in event.items() if k != "type"})
        except (OSError, ValueError, TypeError):
            logger.warning("Could not capture Web UI event", exc_info=True)

    def finish(self, state: str, result: dict | None) -> None:
        elapsed = max(0, round((time.monotonic() - self.started) * 1000))
        if result:
            if isinstance(video := result.get("video"), str):
                self.emit("media.ready", sourceId="simulation", asset=f"evaluation/{video}", mediaType="video")
            # Task producers may supply typed metrics. Existing result rows
            # contain scalar fields; preserve their names and don't guess units.
            metrics = result.get("metrics")
            if not isinstance(metrics, list):
                metadata = {"trial", "seed", "video", "error", "video_error", "trial_artifacts", "task"}
                metrics = [{"key": k, "value": v} for k, v in result.items()
                           if k not in metadata and type(v) in (str, int, float, bool)]
            self.emit("metrics.recorded", metrics=metrics)
        self.emit("attempt.state", state=state)
        self.meta.update(state=state, endedAt=datetime.now(timezone.utc).isoformat(), elapsedMs=elapsed)
        write_record(self.root / "attempt.json", self.meta)
