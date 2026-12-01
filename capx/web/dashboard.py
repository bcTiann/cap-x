"""Serve dashboard records from the configured CaP-X experiment directory."""

import argparse
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit

from capx.utils.experiment_paths import experiments_root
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


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, runs_dir, evaluation_dir=None, **kwargs):
        self.runs_dir = runs_dir
        self.evaluation_dir = evaluation_dir
        super().__init__(*args, **kwargs)

    def episode(self, run_id):
        return dashboard_episode(self.runs_dir, self.evaluation_dir, run_id)

    def media_root(self, run_id):
        episode = self.episode(run_id)
        if episode.attempt is None:
            raise FileNotFoundError(run_id)
        return episode.attempt.resolve()

    def do_GET(self):
        self.handle_get(include_body=True)

    def do_HEAD(self):
        self.handle_get(include_body=False)

    def handle_get(self, include_body):
        host = self.headers.get("Host", "").lower()
        port = self.server.server_port
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            self.send_error(403)
            return
        url = urlsplit(self.path)
        parts = unquote(url.path).strip("/").split("/")
        try:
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
        except (FileNotFoundError, KeyError):
            self.send_error(404)
        except ValueError:
            self.send_error(400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, data, include_body):
        data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if include_body:
            self.wfile.write(data)

    def send_file(self, path, include_body):
        with path.open("rb") as source:
            source.seek(0, 2)
            size = source.tell()
            start, stop = 0, size - 1
            requested_range = self.headers.get("Range")
            if requested_range:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested_range)
                if not match or not any(match.groups()):
                    self.send_error(416)
                    return
                first, last = match.groups()
                if first:
                    start = int(first)
                    if last:
                        stop = min(stop, int(last))
                else:
                    start = max(0, size - int(last))
                if start > stop:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            self.send_response(206 if requested_range else 200)
            content_type = "text/plain; charset=utf-8" if path.suffix == ".log" else mimetypes.guess_type(path)[0]
            self.send_header("Content-Type", content_type or "application/octet-stream")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Accept-Ranges", "bytes")
            remaining = stop - start + 1
            self.send_header("Content-Length", str(remaining))
            if requested_range:
                self.send_header("Content-Range", f"bytes {start}-{stop}/{size}")
            self.end_headers()
            if include_body:
                source.seek(start)
                while remaining and (block := source.read(min(remaining, 65536))):
                    self.wfile.write(block)
                    remaining -= len(block)

    def log_message(self, *_):
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8120)
    parser.add_argument("--runs-dir", type=Path, default=experiments_root() / "tron2_dashboard_runs")
    parser.add_argument("--evaluation-dir", type=Path, help="Recorded Franka or Route 2 evaluation to open.")
    args = parser.parse_args()
    evaluation_dir = args.evaluation_dir.expanduser().resolve() if args.evaluation_dir is not None else None
    if evaluation_dir is not None and not evaluation_dir.is_dir():
        parser.error(f"Evaluation directory does not exist: {evaluation_dir}")
    handler = partial(DashboardHandler, runs_dir=args.runs_dir.expanduser().resolve(), evaluation_dir=evaluation_dir)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"CaP-X dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
