"""Loopback-only preview of the React monitor (new attempts only)."""

import argparse
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit

from capx.utils.experiment_paths import REPO_ROOT, experiments_root
from capx.web.dashboard import DashboardHandler
from capx.web.dashboard_history import local_asset, read_json
from capx.web.records import DIRECTORY, VERSION

ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
DIST = REPO_ROOT / "web-ui" / "dist"


def attempt_dir(root: Path, identifier: str) -> Path:
    identifiers = identifier.split(":")
    if len(identifiers) != 3 or not all(ID.fullmatch(part) for part in identifiers):
        raise FileNotFoundError(identifier)
    batch, trial, attempt = identifiers
    path = (root / batch / "episodes" / trial / attempt).resolve()
    if not path.is_relative_to(root):
        raise FileNotFoundError(identifier)
    return path


def metadata(path, identifier=None):
    record = local_asset(path, f"{DIRECTORY}/attempt.json")
    row = read_json(record) if record else None
    if isinstance(row, dict) and row.get("version") == VERSION and (identifier is None or row.get("attemptId") == identifier):
        return row
    return None


def failure_details(attempt: Path) -> dict:
    """Read only structured diagnostics from artifacts belonging to this attempt."""
    details = {}
    status = local_asset(attempt, "launch_status.json")
    status = read_json(status) if status else None
    if isinstance(status, dict) and type(status.get("exit_code")) is int:
        details["exitCode"] = status["exit_code"]
    # Do not return unfiltered process logs: they may contain credentials.
    log = local_asset(attempt, "tabletop.log")
    if log:
        try:
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 16384))
                tail = stream.read(16384).decode("utf-8", errors="replace")
            for line in reversed(tail.splitlines()):
                match = re.match(r"^([a-zA-Z_][a-zA-Z0-9_.]{0,150}(?:Error|Exception)):", line)
                if match:
                    details.update(errorType=match.group(1), source="tabletop.log")
                    break
        except OSError:
            pass
    return details


class PreviewHandler(DashboardHandler):
    def handle_get(self, include_body):
        url = urlsplit(self.path)
        parts = [unquote(part) for part in url.path.split("/")[1:]]
        try:
            if parts == ["api", "attempts"]:
                rows = []
                for path in self.runs_dir.glob(f"*/episodes/*/attempt-*/{DIRECTORY}/attempt.json"):
                    attempt = path.parent.parent
                    if attempt.resolve().is_relative_to(self.runs_dir) and (row := metadata(attempt)):
                        rows.append(row)
                self.send_json(sorted(rows, key=lambda row: row["startedAt"], reverse=True), include_body)
                return
            if parts[:2] == ["api", "attempts"] and len(parts) >= 3:
                attempt = attempt_dir(self.runs_dir, parts[2])
                row = metadata(attempt, parts[2])
                if row is None:
                    raise FileNotFoundError
                if len(parts) == 3:
                    self.send_json({**row, "failure": failure_details(attempt)} if row.get("state") == "error" else row, include_body)
                    return
                if parts[3:] == ["events"]:
                    query = parse_qs(url.query)
                    seq = max(-1, int(query.get("after", ["-1"])[0]))
                    events = []
                    for current in range(seq + 1, seq + 101):
                        record = local_asset(attempt, f"{DIRECTORY}/{current:08d}.json")
                        event = read_json(record) if record else None
                        if not isinstance(event, dict) or event.get("seq") != current:
                            break
                        events.append(event)
                    self.send_json({"events": events, "next": events[-1]["seq"] if events else seq}, include_body)
                    return
            if parts[0] == "media" and len(parts) > 2:
                attempt = attempt_dir(self.runs_dir, parts[1])
                if metadata(attempt, parts[1]) is not None:
                    relative = "/".join(parts[2:])
                    allowed = relative == "latest.jpg" or (relative.startswith("evaluation/") and Path(relative).suffix == ".mp4")
                    if allowed and (asset := local_asset(attempt, relative)):
                        self.send_file(asset, include_body)
                        return
            if parts == [""]:
                self.send_file(DIST / "preview.html", include_body)
                return
            if (parts[0] == "assets" or parts == ["capx_logo.svg"]) and (asset := local_asset(DIST, "/".join(parts))):
                self.send_file(asset, include_body)
                return
        except (FileNotFoundError, OverflowError):
            pass
        except ValueError:
            self.send_error(400)
            return
        self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8121)
    parser.add_argument("--runs-dir", type=Path, default=experiments_root() / "tron2_dashboard_runs")
    args = parser.parse_args()
    if not (DIST / "preview.html").is_file():
        parser.error("Build the React preview first: cd web-ui && npm ci && npm run build")
    handler = partial(PreviewHandler, runs_dir=args.runs_dir.expanduser().resolve())
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"CaP-X React preview at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
