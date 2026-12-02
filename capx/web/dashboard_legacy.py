"""The original dashboard reader, available through the explicit rollback entry point."""

from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit

from capx.web.dashboard_http import DashboardHTTPHandler
from capx.web.dashboard_history import artifact_history, local_asset, read_json, recorded_trials, tron2_history


HERE = Path(__file__).resolve().parent
COMPONENT = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
TRON2_STATES = {"pending", "running", "complete", "interrupted", "error"}


@dataclass(frozen=True)
class Tron2Episode:
    run_id: str
    episode_id: str
    tier: str
    seed: int
    variant: str
    state: str
    attempt: Path | None
    cursor_key: str
    mode: str = "live"
    task: str | None = None

    @property
    def selection(self):
        return f"tron2:{self.run_id}:{self.episode_id}"

    @property
    def name(self):
        variant = f" {self.variant}" if self.variant else ""
        task = " · 叠方块" if self.task == "cube-stack" else ""
        return f"TRON2{variant} {self.tier}{task} · seed {self.seed} · {self.run_id}"

    def metadata(self):
        return {"id": self.selection, "name": self.name, "mode": self.mode, "state": self.state}

    def history(self, *, include_events):
        return tron2_history(self.attempt, include_events=include_events)


@dataclass(frozen=True)
class RecordedEpisode:
    attempt: Path
    index: int
    trial: dict
    task: str | None
    model: str | None

    @property
    def selection(self):
        return f"capx:recorded:trial-{self.index}"

    @property
    def name(self):
        return f"{self.attempt.name} · trial {self.trial.get('seed', self.index)}"

    @property
    def state(self):
        return "error" if self.trial.get("error") else "complete"

    @property
    def cursor_key(self):
        return self.trial.get("trial_artifacts") or self.selection

    def metadata(self):
        return {"id": self.selection, "name": self.name, "mode": "replay", "state": self.state}

    def history(self, *, include_events):
        return artifact_history(
            self.attempt, self.attempt, self.trial, include_events=include_events, task=self.task, model=self.model,
        )


def manifest_episodes(runs_dir, run_id):
    root = (runs_dir / run_id).resolve()
    if root.parent != runs_dir:
        return
    manifest = read_json(root / "manifest.json", {})
    if not isinstance(manifest, dict) or manifest.get("run_id") != run_id:
        return
    rows = manifest.get("episodes")
    if not isinstance(rows, list):
        return
    settings = manifest.get("settings")
    task = settings.get("task") if isinstance(settings, dict) else None
    for row in rows:
        if not isinstance(row, dict):
            continue
        episode_id = row.get("id")
        tier, seed = row.get("tier"), row.get("seed")
        state = row.get("state")
        if (not isinstance(episode_id, str) or not COMPONENT.fullmatch(episode_id)
                or not isinstance(tier, str) or tier not in {"M1", "M2", "M3", "M4", "S1", "S2", "S3", "S4"}
                or type(seed) is not int or not isinstance(state, str) or state not in TRON2_STATES):
            continue
        attempt = None
        cursor_key = ""
        active = row.get("active_attempt")
        if isinstance(active, str):
            part = Path(active)
            if (len(part.parts) == 3 and part.parts[:2] == ("episodes", episode_id)
                    and COMPONENT.fullmatch(part.name)):
                target = (root / part).resolve()
                if target.is_relative_to(root / "episodes" / episode_id):
                    attempt, cursor_key = target, part.as_posix()
        variant = row.get("variant")
        yield Tron2Episode(run_id, episode_id, tier, seed, variant if isinstance(variant, str) else "",
                           state, attempt, cursor_key, task=task if isinstance(task, str) else None)


def tron2_episode(runs_dir, selection):
    prefix, *parts = selection.split(":")
    if prefix != "tron2" or len(parts) != 2 or not all(COMPONENT.fullmatch(part) for part in parts):
        raise ValueError("Invalid TRON2 selection")
    run_id, episode_id = parts
    for episode in manifest_episodes(runs_dir, run_id):
        if episode.episode_id == episode_id:
            return episode
    raise FileNotFoundError(selection)


def dashboard_episode(runs_dir, evaluation_dir, selection):
    if selection.startswith("capx:"):
        if evaluation_dir is not None:
            for index, trial, task, model in recorded_trials(evaluation_dir):
                episode = RecordedEpisode(evaluation_dir, index, trial, task, model)
                if selection == episode.selection:
                    return episode
        raise FileNotFoundError(selection)
    return tron2_episode(runs_dir, selection)


def run_entries(runs_dir, evaluation_dir=None):
    rows = []
    if runs_dir.is_dir():
        rows = sorted(
            (episode.metadata()
             for root in runs_dir.iterdir()
             if COMPONENT.fullmatch(root.name)
             for episode in manifest_episodes(runs_dir, root.name)),
            key=lambda entry: entry["id"],
            reverse=True,
        )
    if evaluation_dir is not None:
        rows.extend(RecordedEpisode(evaluation_dir, *trial).metadata() for trial in recorded_trials(evaluation_dir))
    return rows


def run_snapshot(episode, after, cursor):
    attempt = episode.attempt
    event_paths = (
        sorted(path for path in (attempt / "events").glob("*.json")
               if path.stem.isdigit() and path.resolve().is_relative_to(attempt))
        if attempt is not None else []
    )
    history = (
        episode.history(include_events=not event_paths)
        if attempt is not None else {"events": [], "summary": "", "metrics": {}, "video": None, "log": None}
    )
    total = len(event_paths) if event_paths else len(history["events"])
    reset = (cursor is not None and cursor != episode.cursor_key) or after > total
    start = 0 if reset else after
    events = [read_json(path, {}) for path in event_paths[start:]] if event_paths else history["events"][start:]
    frame = local_asset(attempt, "latest.jpg") if attempt is not None else None
    return history | {
        "name": episode.name,
        "state": episode.state,
        "events": events,
        "next": total,
        "cursor_key": episode.cursor_key,
        "reset_cursor": reset,
        "frame_revision": frame.stat().st_mtime_ns // 1000 if frame is not None else None,
    }


class LegacyDashboardHandler(DashboardHTTPHandler):
    legacy = True

    def episode(self, run_id):
        return dashboard_episode(self.runs_dir, self.evaluation_dir, run_id)

    def media_root(self, run_id):
        episode = self.episode(run_id)
        if episode.attempt is None:
            raise FileNotFoundError(run_id)
        return episode.attempt.resolve()

    def handle_get(self, include_body):
        url = urlsplit(self.path)
        parts = unquote(url.path).strip("/").split("/")
        if parts == ["api", "runs"]:
            self.send_json(run_entries(self.runs_dir, self.evaluation_dir), include_body)
        elif parts[:2] == ["api", "run"] and len(parts) == 3:
            query = parse_qs(url.query, keep_blank_values=True)
            after = max(0, int(query.get("after", ["0"])[0]))
            episode = self.episode(parts[2])
            self.send_json(run_snapshot(episode, after, query.get("cursor", [None])[0]), include_body)
        elif parts[:2] == ["api", "run"] and parts[3:] == ["frame.jpg"]:
            root = self.media_root(parts[2])
            frame = (root / "latest.jpg").resolve()
            if not frame.is_relative_to(root):
                raise FileNotFoundError(frame)
            self.send_file(frame, include_body)
        elif parts[0] == "media" and len(parts) >= 3:
            root = self.media_root(parts[1])
            asset = root.joinpath(*parts[2:]).resolve()
            allowed_log = asset == root / "tabletop.log"
            if not asset.is_file() or not asset.is_relative_to(root) or (
                asset.suffix not in {".mp4", ".png", ".jpg", ".json", ".txt", ".sh"} and not allowed_log
            ):
                self.send_error(404)
                return
            self.send_file(asset, include_body)
        else:
            frontend = {"": "index.html", "index.html": "index.html", "app.js": "app.js", "style.css": "style.css"}
            self.send_file(HERE / "dashboard_ui" / frontend["/".join(parts)], include_body)
