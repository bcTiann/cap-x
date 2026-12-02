"""Project attempt status from recorded lifecycle evidence without changing artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
from math import isfinite
from pathlib import Path

from capx.web.dashboard_history import local_asset, read_json
from capx.web.records import DIRECTORY, TERMINAL_STATES, VERSION


HEARTBEAT_MAX_AGE = 20
LEGACY_ACTIVITY_MAX_AGE = 120
_REASONS = {
    "batch_run_failed": "The batch stopped before this attempt could start.",
    "dashboard_start_failed": "The dashboard could not be started.",
    "simulation_setup_failed": "The simulation worker could not be prepared.",
    "model_start_failed": "The model service could not be started.",
    "vision_preflight_failed": "The vision preflight failed.",
    "cancelled": "The evaluation was cancelled.",
    "connection_lost": "The connection to the evaluation worker was lost.",
    "download_failed": "The worker artifacts could not be downloaded.",
    "evaluation_failed": "The evaluation worker reported an error.",
    "finalization_failed": "The evaluation could not finish archiving its artifacts.",
    "gpu_unavailable": "No requested GPU could be reserved.",
    "invalid_result": "The worker did not produce a complete trial record.",
    "launch_failed": "The evaluation worker could not be started.",
    "previous_download_failed": "The previous worker's artifacts could not be recovered.",
    "previous_result_recovered": "The previous attempt was recovered before this one started.",
    "supervisor_status_missing": "The remote supervisor did not save an exit status.",
}
_DETAILS = {
    "complete": "Evaluation complete.",
    "error": "The evaluation stopped with an error.",
    "interrupted": "The evaluation was interrupted.",
    "not_started": "The batch ended before this attempt started.",
    "cancelled": "The evaluation was cancelled.",
    "replaced": "A later attempt took over this trial.",
}


def _date(value):
    if isinstance(value, str):
        try:
            stamp = datetime.fromisoformat(value)
            if stamp.tzinfo is not None:
                return stamp.astimezone(timezone.utc)
        except (ValueError, OverflowError):
            pass
    return None


def _safe_asset(path, relative):
    try:
        return local_asset(path, relative)
    except (OSError, ValueError, RuntimeError):
        return None


def _object(path, relative):
    asset = _safe_asset(path, relative)
    try:
        record = read_json(asset) if asset is not None else None
    except OSError:
        record = None
    return record if isinstance(record, dict) else {}


def _stamp(asset):
    try:
        return datetime.fromtimestamp(asset.stat().st_mtime, tz=timezone.utc) if asset is not None else None
    except (OSError, OverflowError, ValueError):
        return None


def _lease(path, identifier):
    row = _object(path, f"{DIRECTORY}/owner.json")
    phase = row.get("phase")
    heartbeat = _date(row.get("heartbeatAt"))
    if (row.get("version") != VERSION or row.get("attemptId") != identifier
            or not isinstance(row.get("ownerId"), str) or not row["ownerId"]
            or phase not in ("queued", "running", "finishing") or heartbeat is None):
        return None, None, None, None
    lock = _safe_asset(path, f"{DIRECTORY}/owner.lock")
    held = None
    if lock is not None:
        try:
            with lock.open("rb") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    held = False
                except BlockingIOError:
                    held = True
        except OSError:
            pass
    return phase, heartbeat, held, _date(row.get("phaseStartedAt"))


def _progress(path):
    """Use resources the worker updates during an actual run, excluding manifest timestamps."""
    stamps = [_stamp(_safe_asset(path, "latest.jpg"))]
    for name in ("events", DIRECTORY):
        directory = path / name
        try:
            if directory.resolve() == directory and any(file.stem.isdecimal() for file in directory.glob("*.json")):
                stamps.append(_stamp(directory))
        except (OSError, RuntimeError):
            pass
    return max((stamp for stamp in stamps if stamp is not None), default=None)


def has_scored_result(trial):
    reward = trial.get("reward")
    finite = type(reward) is int or (type(reward) is float and isfinite(reward))
    return (finite
            and type(trial.get("task_completed")) is bool and not trial.get("error"))


def _milliseconds(start, stop):
    if start is None or stop is None or stop < start:
        return None
    return round((stop - start).total_seconds() * 1000)


def project_attempt(row, path: Path | None, *, trial=None, replaced=False, now=None):
    """Resolve a record consistently for attempt lists, details and event pages."""
    now = now or datetime.now(timezone.utc)
    if path is not None:
        path = path.resolve()
    source = row.get("source", "current")
    state = row.get("state")
    state = state if isinstance(state, str) else "unknown"
    state = {"pending": "queued", "superseded": "replaced", "finalizing": "finishing"}.get(state, state)
    if state not in TERMINAL_STATES and state not in {"queued", "running", "finishing", "unknown"}:
        state = "unknown"
    queued = _date(row.get("queuedAt"))
    started = _date(row.get("startedAt"))
    ended = _date(row.get("endedAt"))
    execution_end = _date(row.get("executionEndedAt"))
    elapsed = row.get("elapsedMs")
    if type(elapsed) is not int or elapsed < 0:
        elapsed = None
    detail = row.get("statusDetail")
    reason = row.get("reason")
    active = False

    if path is None:
        if state == "queued":
            state = "not_started" if source != "current" else "unknown"
            detail = None
    elif source != "standalone":
        launch = _object(path, "launch_status.json")
        result_file = _safe_asset(path, "evaluation/results.json")
        if trial is None:
            report = _object(path, "evaluation/results.json")
            trials = report.get("trials")
            trial = trials[0] if isinstance(trials, list) and len(trials) == 1 and isinstance(trials[0], dict) else {}
        exit_code = launch.get("exit_code")
        exit_code = exit_code if type(exit_code) is int else None
        started = started or _date(launch.get("started_at"))
        execution_end = execution_end or _date(launch.get("ended_at"))
        if execution_end is None and (exit_code is not None or launch.get("interrupted") is True):
            execution_end = _stamp(_safe_asset(path, "launch_status.json"))
        phase, heartbeat, held, phase_started = _lease(path, row["attemptId"]) if source == "current" else (None,) * 4
        fresh = heartbeat is not None and 0 <= (now - heartbeat).total_seconds() <= HEARTBEAT_MAX_AGE
        worker_alive = held is True and fresh
        explicit_stop = state in {"interrupted", "cancelled", "not_started", "replaced"}
        if explicit_stop or launch.get("interrupted") is True:
            state = state if explicit_stop else "interrupted"
            reason = reason or launch.get("reason")
        elif exit_code is not None and exit_code != 0:
            state, detail = "error", f"Evaluation worker exited with status {exit_code}."
            reason = reason or launch.get("reason")
        elif trial.get("error"):
            state, detail = "error", "The scored trial contains an execution error."
        elif state == "error":
            pass
        elif exit_code == 0 and has_scored_result(trial):
            state, detail, reason = "complete", None, None
        elif state in TERMINAL_STATES:
            pass
        elif replaced and not worker_alive:
            state, detail = "replaced", None
        elif worker_alive:
            state = "finishing" if exit_code == 0 or state == "finishing" else phase
            if state == "running":
                started = started or phase_started
            if state == "finishing":
                execution_end = execution_end or phase_started
            active = True
            detail = {
                "queued": "Queued by the active launcher.",
                "running": "Evaluation worker is running.",
                "finishing": "Evaluation ended. The launcher is archiving artifacts.",
            }[state]
        elif phase == "queued" and held is False and state != "unknown":
            state, detail = "not_started", None
        elif source != "current":
            state, detail = ("complete", None) if has_scored_result(trial) else ("unknown", None)
        else:
            progress = _progress(path) if state in {"running", "finishing"} and phase is None else None
            recent = progress is not None and 0 <= (now - progress).total_seconds() <= LEGACY_ACTIVITY_MAX_AGE
            if exit_code is None and recent:
                state, active = "running", True
            else:
                state, detail = "unknown", (
                    "The worker exited successfully, but a scored result is unavailable."
                    if exit_code == 0 else "No recent evidence confirms that this attempt is active."
                )
                if elapsed is None:
                    elapsed = _milliseconds(started, progress or heartbeat)
        if state in TERMINAL_STATES:
            ended = ended or execution_end
            if ended is None and state in {"complete", "error"}:
                ended = _stamp(result_file)
        if state == "finishing" or state in TERMINAL_STATES:
            elapsed = elapsed if elapsed is not None else _milliseconds(started, execution_end or ended)

    if isinstance(reason, str):
        detail = _REASONS.get(reason, detail)
    detail = detail or _DETAILS.get(state, "This attempt's status could not be confirmed.")
    return {
        **row, "source": source, "state": state, "active": active,
        "terminal": state in TERMINAL_STATES or source != "current", "statusDetail": detail,
        "queuedAt": queued.isoformat() if queued else None,
        "startedAt": started.isoformat() if started else None,
        "endedAt": ended.isoformat() if ended else None,
        "elapsedMs": elapsed,
    }
