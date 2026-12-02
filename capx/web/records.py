"""Versioned observation records; old dashboard archives are never imported."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
import tempfile
import time
from typing import Any, Literal, TypedDict

from capx.web.tool_attachments import attachment_url, store_tool_images

VERSION = 1
DIRECTORY = "web-v1"
TERMINAL_STATES = frozenset({"complete", "error", "interrupted", "not_started", "cancelled", "replaced"})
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
    def __init__(self, attempt: Path, batch: str, trial: str, *, seed: int, task: str, profile: str, model: str, state: str = "running"):
        self.root = attempt / DIRECTORY
        self.root.mkdir()
        self.attempt = attempt
        self.ids = {"batchId": batch, "trialId": trial, "attemptId": f"{batch}:{trial}:{attempt.name}"}
        self.started = time.monotonic()
        self.seq = 0
        self.last_frame = float("-inf")
        self.tool_updates = set()
        now = datetime.now(timezone.utc).isoformat()
        self.started_at = now if state == "running" else None
        self.running_since = self.started if self.started_at else None
        self.meta = {
            **self.ids, "version": VERSION, "seed": seed, "task": task, "profile": profile,
            "robot": "TRON2", "model": model, "mode": "evaluation", "startedAt": self.started_at,
            "state": state, "cameraSources": [{"id": "simulation", "label": "Simulation camera"}],
        }
        if state == "queued":
            self.meta["queuedAt"] = now
        self.emit("attempt.state", state=state)
        write_record(self.root / "attempt.json", self.meta)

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
                    fields = {k: v for k, v in event.items() if k not in {"type", "kind"}}
                    if observed_kind == "tool.step":
                        identifier = self.ids["attemptId"]
                        # The archive can recover a sidecar after a disrupted transfer.
                        names = store_tool_images(
                            self.attempt, fields.get("images"), attempt_id=identifier, keep_missing=True,
                        )
                        fields["images"] = [attachment_url(identifier, name) for name in names]
                    if observed_kind == "tool.step" and isinstance(fields.get("step_id"), str):
                        snapshot = json.dumps(fields, sort_keys=True, allow_nan=False).encode()
                        fingerprint = sha256(snapshot).digest()
                        if fingerprint not in self.tool_updates:
                            self.emit(observed_kind, **fields)
                            self.tool_updates.add(fingerprint)
                    else:
                        self.emit(observed_kind, **fields)
            elif kind == "note":
                self.emit("log.message", **{k: v for k, v in event.items() if k != "type"})
        except (OSError, ValueError, TypeError):
            logger.warning("Could not capture Web UI event", exc_info=True)

    def recover_tool_steps(self, source: Path) -> None:
        """Restore tool updates present in the supervisor log after transfer."""
        prefix = "CAPX_EVENT\t"
        try:
            with source.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    if not line.startswith(prefix) or '"tool.step"' not in line[:128]:
                        continue
                    try:
                        event = json.loads(line[len(prefix):])
                    except ValueError:
                        continue
                    if (isinstance(event, dict) and event.get("type") == "observation"
                            and event.get("kind") == "tool.step"
                            and event.get("attempt_id") == self.ids["attemptId"]):
                        self.capture(event)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Could not recover tool steps from the supervisor log", exc_info=True)

    def _running_elapsed(self):
        if self.running_since is None:
            return None
        return max(0, round((time.monotonic() - self.running_since) * 1000))

    def transition(self, state: str, reason: str | None = None) -> None:
        if self.meta["state"] == state or self.meta["state"] in TERMINAL_STATES:
            return
        if state == "running" and self.started_at is None:
            self.started_at = datetime.now(timezone.utc).isoformat()
            self.running_since = time.monotonic()
            self.meta["startedAt"] = self.started_at
        if state == "finishing":
            self.meta["executionEndedAt"] = datetime.now(timezone.utc).isoformat()
            self.meta["elapsedMs"] = self._running_elapsed()
        self._state_event(state, reason)
        write_record(self.root / "attempt.json", self.meta)

    def _state_event(self, state, reason):
        self.meta["state"] = state
        if reason:
            self.meta["reason"] = reason
            self.emit("attempt.state", state=state, reason=reason)
        else:
            self.meta.pop("reason", None)
            self.emit("attempt.state", state=state)

    def finish(self, state: str, result: dict | None, reason: str | None = None) -> None:
        if self.meta["state"] in TERMINAL_STATES:
            return
        elapsed = self.meta.get("elapsedMs", self._running_elapsed())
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
        self._state_event(state, reason)
        self.meta["elapsedMs"] = elapsed
        if state in TERMINAL_STATES:
            self.meta["endedAt"] = datetime.now(timezone.utc).isoformat()
        write_record(self.root / "attempt.json", self.meta)
