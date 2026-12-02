"""Read existing CaP-X evaluations through the preview's attempt protocol."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re

from capx.utils.experiment_paths import experiments_root
from capx.web.attempt_state import has_scored_result
from capx.web.dashboard_legacy import COMPONENT, manifest_episodes
from capx.web.dashboard_history import artifact_history, local_asset, read_json, recorded_trials, trial_directory
from capx.web.dashboard_instrumentation import _redact
from capx.web.records import DIRECTORY, TERMINAL_STATES, VERSION
from capx.web.tool_attachments import attachment_asset, attachment_name, attachment_url

_TERMINAL = TERMINAL_STATES | {"superseded"}
_MEDIA_SUFFIXES = {".jpg", ".jpeg", ".png", ".mp4"}
_SIMULATION = {"id": "simulation", "label": "Simulation camera"}
_MODEL_EVENTS = {"request": "model.request", "delta": "model.delta", "reply": "model.response"}
_EXECUTION_EVENTS = {"round.phase", "execution.started", "execution.finished", "tool.step"}
_TURN_VIDEO = re.compile(r"video_turn_([0-9]{2,})(_wrist)?\.mp4")
_FEEDBACK_IMAGE = re.compile(r"visual_feedback_([0-9]{2,})\.png")
_METRIC_METADATA = {"trial", "seed", "task", "video", "video_error", "error", "trial_artifacts"}
_NATIVE_EVENTS = {
    "attempt.state", "camera.frame", "observation.frame", "media.ready", "log.message", "metrics.recorded",
    *_MODEL_EVENTS.values(), *_EXECUTION_EVENTS,
}


def default_archive_root() -> Path:
    return experiments_root() / "historical/mac/tron2-results/tron2_dashboard_runs"


def _namespace(source: str, root: Path) -> str:
    return source + "-" + sha256(str(root).encode()).hexdigest()[:12]


def _asset_path(root: Path, relative: str) -> Path | None:
    if not isinstance(relative, str) or not relative or "\\" in relative or "\x00" in relative:
        return None
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        return None
    try:
        return local_asset(root, relative)
    except (OSError, RuntimeError, ValueError):
        return None


def _directory(root: Path, path: Path) -> Path | None:
    try:
        resolved = path.resolve()
        if resolved == path and resolved.is_relative_to(root) and resolved.is_dir():
            return resolved
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _read(root: Path, relative: str) -> dict:
    path = _asset_path(root, relative)
    try:
        row = read_json(path) if path is not None else None
    except OSError:
        row = None
    return row if isinstance(row, dict) else {}


def _timestamp(value):
    if isinstance(value, str):
        try:
            stamp = datetime.fromisoformat(value)
            if stamp.tzinfo is not None:
                return stamp.isoformat()
        except ValueError:
            pass
    return None


def _string(*values, default):
    return next((value for value in values if isinstance(value, str) and value), default)


@dataclass(frozen=True)
class HistoryAttempt:
    batch_id: str
    trial_id: str
    attempt_name: str
    path: Path | None
    source: str
    source_id: str
    run_id: str
    aliases: tuple[str, ...] = ()
    manifest_state: str | None = None
    seed: int | None = None
    task: str | None = None
    model: str | None = None
    profile: str | None = None
    selected: bool = False
    recorded_trial: dict | None = None

    @property
    def attempt_id(self):
        return f"{self.batch_id}:{self.trial_id}:{self.attempt_name}"

    @property
    def archived(self):
        return self.source == "archive"

    def evaluation(self):
        if self.path is None or self.source == "standalone":
            return self.path
        try:
            target = (self.path / "evaluation").resolve()
            return target if target.is_relative_to(self.path) and target.is_dir() else None
        except (OSError, RuntimeError, ValueError):
            return None

    @property
    def trial(self):
        return self._trial_from(self.report())

    def _trial_from(self, report):
        if self.recorded_trial is not None:
            return self.recorded_trial
        trials = report.get("trials")
        return trials[0] if isinstance(trials, list) and trials and isinstance(trials[0], dict) else {}

    def report(self):
        evaluation = self.evaluation()
        return _read(evaluation, "results.json") if evaluation is not None else {}

    def _native(self):
        if self.path is None or self.source == "standalone":
            return {}
        row = _read(self.path, f"{DIRECTORY}/attempt.json")
        expected = f"{self.run_id}:{self.trial_id}:{self.attempt_name}"
        return row if row.get("version") == VERSION and row.get("attemptId") == expected else {}

    def metadata(self):
        native = self._native()
        report = self.report()
        trial = self._trial_from(report)
        launch = _read(self.path, "launch_status.json") if self.path is not None and self.source != "standalone" else {}
        legacy_state = self.manifest_state if self.selected else None
        if self.source == "standalone":
            state = "error" if trial.get("error") else "complete"
        elif native:
            value = native.get("state")
            state = value if isinstance(value, str) else "unknown"
        elif launch.get("interrupted") is True:
            state = "interrupted"
        elif (type(launch.get("exit_code")) is int and launch["exit_code"] != 0) or trial.get("error"):
            state = "error"
        elif has_scored_result(trial):
            state = "complete"
        elif self.path is None and self.archived and legacy_state == "pending":
            state = "not_started"
        else:
            state = legacy_state or "unknown"
        if self.archived and state in {"running", "queued", "pending", "finalizing"}:
            state = "unknown"
        started = _timestamp(native.get("startedAt")) or _timestamp(launch.get("started_at"))
        ended = _timestamp(native.get("endedAt")) or _timestamp(launch.get("ended_at"))
        elapsed = native.get("elapsedMs")
        if type(elapsed) is not int or elapsed < 0:
            elapsed = None
            if ended and started:
                duration = datetime.fromisoformat(ended) - datetime.fromisoformat(started)
                if duration.total_seconds() >= 0:
                    elapsed = round(duration.total_seconds() * 1000)
        seed = native.get("seed", trial.get("seed", self.seed))
        return {
            "version": VERSION, "attemptId": self.attempt_id, "trialId": self.trial_id,
            "batchId": self.batch_id, "runId": self.run_id, "source": self.source,
            "sourceId": self.source_id, "aliases": list(self.aliases), "legacyState": legacy_state,
            "seed": seed if type(seed) is int else None,
            "task": _string(native.get("task"), trial.get("task"), report.get("task"), self.task, default="Unknown task"),
            "profile": _string(native.get("profile"), self.profile, report.get("tier"), default="Unknown profile"),
            "robot": _string(native.get("robot"), report.get("robot"), default="Unknown" if self.source == "standalone" else "TRON2"),
            "model": _string(native.get("model"), report.get("model"), self.model, default="Unknown model"),
            "mode": "evaluation" if self.source == "current" else "replay",
            "state": state, "terminal": self.source != "current" or state in _TERMINAL,
            "startedAt": started, "endedAt": ended, "elapsedMs": elapsed,
            "cameraSources": [_SIMULATION],
        }

    def asset(self, relative):
        if self.path is None:
            return None
        if self.source != "standalone" and (name := attachment_name(relative)) is not None:
            return attachment_asset(self.path, name)
        path = _asset_path(self.path, relative)
        if path is None or path.suffix.lower() not in _MEDIA_SUFFIXES:
            return None
        evaluation = self.evaluation()
        if self.source != "standalone":
            if relative == "latest.jpg" and path == self.path / relative:
                return path
            return path if evaluation is not None and path.is_relative_to(evaluation) else None
        trial = self.trial
        trial_root = _trial_directory(evaluation, trial)
        if trial_root is not None and path.is_relative_to(trial_root):
            return path
        return path if isinstance(video := trial.get("video"), str) and _asset_path(evaluation, video) == path else None

    def _event_files(self, directory):
        if self.path is None:
            return []
        folder = _directory(self.path, self.path / directory)
        if folder is None:
            return []
        return sorted((path for path in folder.glob("*.json") if path.stem.isascii() and path.stem.isdecimal()),
                      key=lambda path: int(path.stem))

    def events(self, after, limit=100, *, terminal=None):
        start = max(0, after + 1)
        limit = min(100, max(0, limit))
        native = self._native()
        if terminal is None:
            terminal = self.metadata()["terminal"]
        if native:
            events = self._native_events(start, limit)
            state = native.get("state")
            finalized = isinstance(state, str) and state in _TERMINAL
            if terminal and len(events) < limit:
                events.extend(self._native_footer(start + len(events), limit - len(events), include_summary=not finalized))
        else:
            events = self._legacy_events(start, limit, terminal=terminal)
        return {"events": events, "next": events[-1]["seq"] if events else after}

    def _event(self, sequence, kind, data, *, timestamp=None, elapsed=None):
        if kind == "camera.frame" and data.get("snapshotAsset") is not None and self.asset(data["snapshotAsset"]) is None:
            data = {key: value for key, value in data.items() if key != "snapshotAsset"}
        if kind == "tool.step" and isinstance(images := data.get("images"), list):
            original_id = f"{self.run_id}:{self.trial_id}:{self.attempt_name}"
            references = []
            for image in images:
                name = attachment_name(image, attempt_id=original_id)
                if name is not None and self.asset(f"attachments/{name}") is not None:
                    references.append(attachment_url(self.attempt_id, name))
                elif isinstance(image, str) and not image.startswith(("/", "attachments/", "http")):
                    # Old read-only recordings can still contain inline images.
                    references.append(image)
            data = {**data, "images": references}
        return {
            "version": VERSION, "attemptId": self.attempt_id, "batchId": self.batch_id, "trialId": self.trial_id,
            "seq": sequence, "timestamp": _timestamp(timestamp),
            "elapsedMs": elapsed if type(elapsed) is int and elapsed >= 0 else None,
            "kind": kind, "data": _redact(_finite(data), ()),
        }

    def _native_events(self, start, limit):
        events = []
        original_id = f"{self.run_id}:{self.trial_id}:{self.attempt_name}"
        for sequence in range(start, start + limit):
            row = _read(self.path, f"{DIRECTORY}/{sequence:08d}.json")
            if row.get("seq") != sequence or row.get("attemptId") != original_id:
                break
            kind, data = row.get("kind"), row.get("data")
            if not isinstance(kind, str) or kind not in _NATIVE_EVENTS or not isinstance(data, dict):
                kind, data = "log.message", {"text": "This archived event is unavailable."}
            if kind in {"camera.frame", "observation.frame", "media.ready"} and self.asset(data.get("asset")) is None:
                kind, data = "log.message", {"text": "This archived media file is unavailable."}
            events.append(self._event(sequence, kind, data, timestamp=row.get("timestamp"), elapsed=row.get("elapsedMs")))
        return events

    def _snapshot(self, trial, *, include_events):
        evaluation = self.evaluation()
        if evaluation is not None:
            try:
                return artifact_history(self.path, evaluation, trial, include_events=include_events,
                                        task=self.task, model=self.model or self.report().get("model"))
            except (OSError, ValueError, TypeError, RuntimeError):
                pass
        return {}

    def _native_footer(self, start, limit, *, include_summary):
        # A launcher can recover scored artifacts after the event writer has stopped.
        # Preserve its original sequence and derive a footer in the read-only view.
        files = self._event_files(DIRECTORY)
        count = next((index for index, file in enumerate(files) if int(file.stem) != index), len(files))
        if start < count:
            return []
        trial = self.trial
        tail = self._turn_media(trial)
        if include_summary:
            tail.extend(self._summary_events(trial, self._snapshot(trial, include_events=False)))
        return self._footer(start, limit, count, tail)

    def _legacy_events(self, start, limit, *, terminal):
        files = self._event_files("events") if self.source != "standalone" else []
        trial = self.trial
        snapshot = self._snapshot(trial, include_events=not files)
        fallback = snapshot.get("events", [])
        if files:
            page = []
            for sequence in range(start, min(len(files), start + limit)):
                path = files[sequence]
                row = _read(self.path, path.relative_to(self.path).as_posix())
                kind, data = self._normalise(row, sequence)
                page.append(self._event(sequence, kind, data,
                                        timestamp=row.get("timestamp"), elapsed=row.get("elapsedMs")))
            count = len(files)
        else:
            page = []
            request_id = None
            for sequence, row in enumerate(fallback[:start + limit]):
                request_id = f"archive-request-{sequence}" if row.get("type") == "request" else request_id
                if sequence >= start:
                    kind, data = self._normalise(row, sequence, request_id)
                    page.append(self._event(sequence, kind, data))
            count = len(fallback)
        if not terminal:
            return page
        if len(page) < limit:
            assets_in_stream = {event.get("asset") for event in fallback if isinstance(event.get("asset"), str)}
            tail = self._turn_media(trial, exclude=assets_in_stream)
            tail.extend(self._summary_events(trial, snapshot))
            page.extend(self._footer(start + len(page), limit - len(page), count, tail))
        return page

    def _footer(self, start, limit, count, tail):
        offset = max(0, start - count)
        return [self._event(count + index, kind, data)
                for index, (kind, data) in enumerate(tail[offset:offset + limit], offset)]

    def _normalise(self, row, sequence, request_id=None):
        kind = row.get("type")
        observed = row.get("kind")
        if isinstance(kind, str) and kind in _MODEL_EVENTS:
            data = {key: row[key] for key in (
                "model", "provider", "role", "purpose", "status", "body", "content", "reasoning", "turn", "round", "phase",
            ) if key in row}
            data.setdefault("model", self.model or "model")
            data["request_id"] = _string(row.get("request_id"), request_id, default=f"archive-event-{sequence}")
            if kind == "reply" and "body" not in data:
                text = row.get("text")
                data["body"] = {"choices": [{"message": {"content": text if isinstance(text, str) else ""}}]}
            return _MODEL_EVENTS[kind], data
        if kind == "observation" and isinstance(observed, str) and observed in _EXECUTION_EVENTS:
            return observed, {key: value for key, value in row.items() if key not in {"type", "kind"}}
        if kind == "frame":
            asset = row.get("asset")
            path = self.asset(asset)
            if path is not None:
                data = {"sourceId": "simulation", "asset": asset}
                if (match := _TURN_VIDEO.fullmatch(path.name)) is not None:
                    return self._turn_video(asset, match)
                if path.suffix.lower() == ".mp4":
                    return "media.ready", data | {"mediaType": "video"}
                if (match := _FEEDBACK_IMAGE.fullmatch(path.name)) is not None:
                    return self._feedback_image(asset, int(match.group(1)))
                return "camera.frame", data
        text = row.get("text") if kind == "note" else None
        return "log.message", {"text": text if isinstance(text, str) else "This archived event is unavailable."}

    @staticmethod
    def _turn_video(asset, match):
        return "media.ready", {
            "sourceId": "wrist" if match.group(2) else "simulation",
            "asset": asset, "mediaType": "video", "turn": int(match.group(1)) + 1,
        }

    @staticmethod
    def _feedback_image(asset, index):
        # Some historical runs save both cameras. Only the first image has a
        # reliable initial-observation boundary without per-image metadata.
        data = {"sourceId": "simulation", "asset": asset,
                "label": "初始观察" if index == 0 else f"归档观察 {index}"}
        if index == 0:
            data.update(phase="initial_observation", round=1)
        return "observation.frame", data

    def _turn_media(self, trial, *, exclude=()):
        evaluation = self.evaluation()
        trial_root = _trial_directory(evaluation, trial) if evaluation is not None else None
        if trial_root is None or self.path is None or not trial_root.is_relative_to(self.path):
            return []
        records = []
        try:
            for file in sorted(trial_root.iterdir()):
                clip = _TURN_VIDEO.fullmatch(file.name)
                frame = _FEEDBACK_IMAGE.fullmatch(file.name)
                if not clip and not frame:
                    continue
                asset = file.relative_to(self.path).as_posix()
                if asset in exclude or self.asset(asset) is None:
                    continue
                records.append(self._turn_video(asset, clip) if clip else self._feedback_image(asset, int(frame.group(1))))
        except OSError:
            pass
        return records

    def _summary_events(self, trial, snapshot):
        events = []
        image = "latest.jpg"
        if self.asset(image) is not None:
            events.append(("camera.frame", {"sourceId": "simulation", "asset": image}))
        video = snapshot.get("video")
        if video and self.asset(video) is not None:
            events.append(("media.ready", {"sourceId": "simulation", "asset": video, "mediaType": "video"}))
        metrics = [{"key": key, "value": value} for key, value in trial.items()
                   if key not in _METRIC_METADATA and type(value) in {str, bool, int, float}]
        supplied = trial.get("metrics")
        if isinstance(supplied, list):
            metrics = [row for row in supplied if isinstance(row, dict) and isinstance(row.get("key"), str)
                       and "value" in row and (row["value"] is None or type(row["value"]) in {str, bool, int, float})]
        if metrics:
            events.append(("metrics.recorded", {"metrics": metrics}))
        return events


def _finite(value):
    if isinstance(value, float) and not isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return value


def _trial_directory(evaluation, trial):
    try:
        return trial_directory(evaluation, trial)
    except (OSError, RuntimeError, ValueError):
        return None


def _run_attempts(root, source):
    namespace = _namespace(source, root)
    for batch in sorted(root.iterdir()):
        if not COMPONENT.fullmatch(batch.name) or _directory(root, batch) is None:
            continue
        manifest = _asset_path(batch, "manifest.json")
        episodes = {item.episode_id: item for item in manifest_episodes(root, batch.name)} if manifest else {}
        folders = {}
        if _directory(batch, batch / "episodes") is not None:
            folders = {folder.name: folder for folder in (batch / "episodes").iterdir()
                       if COMPONENT.fullmatch(folder.name) and _directory(batch, folder) is not None}
        batch_id = batch.name
        if source == "archive":
            batch_id = f"{namespace}-{batch.name}"
            if len(batch_id) > 64:
                batch_id = f"{batch_id[:55]}-{sha256(batch.name.encode()).hexdigest()[:8]}"
        for trial_id in sorted(episodes.keys() | folders.keys()):
            episode = episodes.get(trial_id)
            folder = folders.get(trial_id)
            attempts = []
            if folder is not None:
                attempts = [path for path in sorted(folder.glob("attempt-*"))
                            if COMPONENT.fullmatch(path.name) and _directory(folder, path) is not None]
            if episode is not None and episode.attempt not in attempts and episode.attempt is not None:
                if _directory(batch, episode.attempt) is not None:
                    attempts.append(episode.attempt)
            if episode is None:
                attempts = [path for path in attempts if any(
                    _asset_path(path, artifact) is not None
                    for artifact in (f"{DIRECTORY}/attempt.json", "evaluation/results.json", "launch_status.json")
                )]
            if not attempts and episode is None:
                continue
            selected = episode.attempt if episode is not None and episode.attempt in attempts else None
            for path in attempts or [None]:
                current = path == selected
                aliases = (episode.selection,) if episode is not None and current else ()
                yield HistoryAttempt(
                    batch_id, trial_id, path.name if path is not None else "not-started", path, source, namespace,
                    batch.name, aliases, episode.state if episode is not None and current else None,
                    episode.seed if episode is not None else None, episode.task if episode is not None else None,
                    profile=episode.tier if episode is not None else None, selected=current,
                )
            if attempts and selected is None and episode is not None:
                yield HistoryAttempt(batch_id, trial_id, "not-started", None, source, namespace, batch.name,
                                     (episode.selection,), episode.state, episode.seed, episode.task,
                                     profile=episode.tier, selected=True)


def history_attempts(runs_dir, archive_roots=(), evaluation_dir=None):
    attempts = []
    roots = set()
    evaluations = {}
    for source, root in [("current", runs_dir), *(("archive", root) for root in archive_roots)]:
        root = Path(root).expanduser().resolve()
        if root in roots or not root.is_dir():
            continue
        roots.add(root)
        for attempt in _run_attempts(root, source):
            if attempt.path is not None and (evaluation := attempt.evaluation()) is not None:
                evaluations[evaluation] = len(attempts)
            attempts.append(attempt)
    if evaluation_dir is not None:
        evaluation = Path(evaluation_dir).expanduser().resolve()
        namespace = _namespace("standalone", evaluation)
        # The legacy reader expects top-level report files. An explicit root does
        # not authorize following a report symlink outside that root.
        has_unsafe_report = any((evaluation / filename).is_symlink() and _asset_path(evaluation, filename) is None
                                for filename in ("results.json", "summaries.txt"))
        if evaluation.is_dir() and not has_unsafe_report:
            for index, trial, task, model in recorded_trials(evaluation):
                alias = f"capx:recorded:trial-{index}"
                if index == 1 and evaluation in evaluations:
                    original = evaluations[evaluation]
                    attempts[original] = replace(attempts[original], aliases=(*attempts[original].aliases, alias))
                    continue
                attempts.append(HistoryAttempt(
                    namespace, f"trial-{index}", "attempt-001", evaluation, "standalone", namespace,
                    evaluation.name, (alias,), task=task, model=model, recorded_trial=trial,
                ))
    return attempts
