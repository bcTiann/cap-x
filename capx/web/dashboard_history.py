"""Load the recorded artifacts written by the shared CaP-X harness."""

from pathlib import Path
import json
import re


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def read_json(path: Path, default=None):
    """Read a local artifact that might still be in transit from a worker."""
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return default


def local_asset(root: Path, relative: str) -> Path | None:
    """Resolve an existing file without following paths outside its archive."""
    if not relative or Path(relative).is_absolute():
        return None
    path = (root / relative).resolve()
    return path if path.is_relative_to(root.resolve()) and path.is_file() else None


def trial_directory(evaluation: Path, result: dict) -> Path | None:
    relative = result.get("trial_artifacts")
    if not isinstance(relative, str) or Path(relative).is_absolute():
        return None
    path = (evaluation / relative).resolve()
    return path if path.is_relative_to(evaluation.resolve()) and path.is_dir() else None


def tron2_history(attempt: Path, *, include_events: bool) -> dict:
    """Read the report and saved interactions for one supervisor episode."""
    evaluation = attempt / "evaluation"
    report = local_asset(attempt, "evaluation/results.json")
    results = read_json(report, {}) if report is not None else {}
    if not isinstance(results, dict):
        results = {}
    trials = results.get("trials", [])
    trial = trials[0] if isinstance(trials, list) and trials and isinstance(trials[0], dict) else {}
    return artifact_history(
        attempt, evaluation, trial, include_events=include_events, task=results.get("task"),
        model=results.get("model") or "qwen",
    )


_HARNESS_TRIAL = re.compile(r"trial_(\d+)_sandboxrc_(-?\d+)_reward_(-?\d+\.\d+)_taskcompleted_([01])")


def recorded_trials(evaluation: Path):
    """List trials from an explicitly selected harness or Route 2 evaluation directory."""
    results = read_json(evaluation / "results.json", {})
    trials = results.get("trials") if isinstance(results, dict) else None
    if isinstance(trials, list):
        for index, trial in enumerate(trials, 1):
            if isinstance(trial, dict):
                yield index, trial, results.get("task"), results.get("model")
        return
    if not (evaluation / "summaries.txt").is_file():
        return
    latest = {}
    for directory in evaluation.glob("trial_*"):
        match = _HARNESS_TRIAL.fullmatch(directory.name)
        summary = local_asset(evaluation, f"{directory.name}/summary.txt")
        if match is None or summary is None:
            continue
        index, sandbox_rc, reward, completed = match.groups()
        index = int(index)
        record = {"trial_artifacts": directory.name, "sandbox_rc": int(sandbox_rc),
                  "reward": float(reward), "task_completed": completed == "1"}
        stamp = (summary.stat().st_mtime_ns, directory.name)
        if index not in latest or stamp > latest[index][0]:
            latest[index] = stamp, record
    for index in sorted(latest):
        yield index, latest[index][1], None, None


def artifact_history(attempt, evaluation, trial, *, include_events, task=None, model=None):
    trial_dir = trial_directory(evaluation, trial)
    provider = "qwen" if isinstance(model, str) and model.lower().startswith("qwen") else "model"

    def path_in_trial(filename):
        if trial_dir is None:
            return None
        return local_asset(attempt, (trial_dir / filename).relative_to(attempt.resolve()).as_posix())

    video = trial.get("video")
    combined = local_asset(evaluation, video) if isinstance(video, str) else None
    if combined is None:
        combined = path_in_trial("video_combined.mp4")
    if combined is None and trial_dir is not None:
        combined = next((
            asset for path in sorted(trial_dir.glob("video_*.mp4"))
            if not path.name.startswith("video_turn") and (asset := path_in_trial(path.name)) is not None
        ), None)
    summary = path_in_trial("summary.txt")
    responses = path_in_trial("all_responses.json")
    metrics = {
        key: trial[key]
        for key in ("task_completed", "reward", "episode_wall_sec", "final_lift_cm", "table_peak_normal_n",
                    "placement_error_mm", "cube_placed")
        if trial.get(key) is not None
    }
    task = trial.get("task") or task
    if isinstance(task, str):
        metrics["task"] = task
    snapshot = {
        "summary": _text(summary) if summary is not None else "",
        "metrics": metrics,
        "video": combined.relative_to(attempt.resolve()).as_posix() if combined is not None else None,
        "events": [],
        "log": "tabletop.log" if local_asset(attempt, "tabletop.log") is not None else None,
    }
    if trial.get("error"):
        snapshot["summary"] = f"{trial['error']}\n\n{snapshot['summary']}".rstrip()
    if not include_events or trial_dir is None:
        return snapshot

    def add(kind, model, title, *, path=None, **fields):
        event = {"type": kind, "model": model, "title": title, **fields}
        if path is not None:
            event["asset"] = path.relative_to(attempt.resolve()).as_posix()
        snapshot["events"].append(event)

    initial = path_in_trial("visual_feedback_00.png")
    if initial is not None:
        add("frame", "sim", "初始仿真画面", path=initial, turn=0)
    stored = read_json(responses, []) if responses is not None else []
    for entry in stored if isinstance(stored, list) else ():
        if not isinstance(entry, dict):
            continue
        turn = entry.get("block_idx", [None])[0] if entry.get("block_idx") else None
        messages = entry.get("initial_prompt") or entry.get("multi_turn_prompt")
        if messages:
            add("request", provider, "保存的消息", role="coding", body={"messages": messages}, turn=turn)
        if entry.get("decision") == "initial" and (raw := path_in_trial("raw_response.sh")) is not None:
            add("reply", provider, "保存的回复", text=_text(raw), turn=turn, path=raw)
        else:
            decision = entry.get("decision", "")
            reasoning = entry.get("reasoning") or entry.get("incomplete_response")
            code_blocks = entry.get("code_blocks") or []
            text = "\n\n".join(filter(None, (decision, reasoning, *code_blocks)))
            if text:
                add("reply", provider, "保存的回复", turn=turn, text=text, status="partial",
                    decision=decision, reasoning=reasoning, code_blocks=code_blocks)
        if isinstance(turn, int):
            if (clip := path_in_trial(f"video_turn_{turn:02d}.mp4")) is not None:
                add("frame", "sim", "执行录像", turn=turn, path=clip)
            if (image := path_in_trial(f"visual_feedback_{turn + 1:02d}.png")) is not None:
                add("frame", "sim", "执行后的画面", turn=turn, path=image)
    return snapshot
