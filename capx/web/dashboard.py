"""Serve the React batch monitor and archived evaluations on loopback."""

import argparse
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit

from capx.utils.experiment_paths import experiments_root
from capx.web.attempt_state import project_attempt
from capx.web.dashboard_contract import DASHBOARD_PORT
from capx.web.dashboard_history import local_asset, read_json
from capx.web.dashboard_http import DashboardHTTPHandler
from capx.web.dashboard_legacy import COMPONENT, LegacyDashboardHandler
from capx.web.frontend import frontend_dist
from capx.web.preview_history import default_archive_root, history_attempts
from capx.web.records import DIRECTORY, VERSION


DIST = frontend_dist()


def metadata(path, identifier):
    record = local_asset(path, f"{DIRECTORY}/attempt.json")
    row = read_json(record) if record else None
    if isinstance(row, dict) and row.get("version") == VERSION and row.get("attemptId") == identifier:
        return row
    return None


def failure_details(attempt: Path | None) -> dict:
    """Read only structured diagnostics from artifacts belonging to this attempt."""
    if attempt is None:
        return {}
    details = {}
    status = local_asset(attempt, "launch_status.json")
    status = read_json(status) if status else None
    if isinstance(status, dict) and type(status.get("exit_code")) is int:
        details["exitCode"] = status["exit_code"]
    # Archived process logs can contain credentials. Return only an exception class.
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


def _ordinal(attempt):
    match = re.fullmatch(r"attempt-([0-9]+)", attempt.attempt_name)
    return int(match.group(1)) if match else -1


class DashboardIndex:
    def __init__(self, runs_dir, archive_roots, evaluation_dir):
        entries = history_attempts(runs_dir, archive_roots, evaluation_dir)
        self.entries = {entry.attempt_id: entry for entry in entries}
        self.newest = {}
        for entry in self.entries.values():
            key = entry.batch_id, entry.trial_id
            self.newest[key] = max(_ordinal(entry), self.newest.get(key, -1))

    def record(self, entry):
        row = entry.metadata()
        if entry.path is not None and entry.source != "standalone":
            original_id = f"{entry.run_id}:{entry.trial_id}:{entry.attempt_name}"
            native = metadata(entry.path, original_id)
            if native is not None:
                # Preserve the catalogue's source-qualified identity and safe metadata.
                fields = ("state", "statusDetail", "reason", "queuedAt", "executionEndedAt", "cameraSources")
                row.update({field: native[field] for field in fields if field in native})
        row["legacyAliases"] = row.pop("aliases", [])
        row["batchLabel"] = entry.run_id
        earlier = 0 <= _ordinal(entry) < self.newest[entry.batch_id, entry.trial_id]
        return project_attempt(row, entry.path, trial=entry.trial, replaced=earlier)

    def get(self, identifier):
        parts = identifier.split(":")
        if len(parts) != 3 or not all(COMPONENT.fullmatch(part) for part in parts):
            raise FileNotFoundError(identifier)
        try:
            return self.entries[identifier]
        except KeyError:
            raise FileNotFoundError(identifier) from None

    def list(self):
        return sorted(
            (self.record(entry) for entry in self.entries.values()),
            key=lambda row: (
                row.get("startedAt") or row.get("queuedAt") or row.get("endedAt") or "",
                row["attemptId"],
            ),
            reverse=True,
        )


class DashboardHandler(DashboardHTTPHandler):
    def __init__(self, *args, archive_roots=(), **kwargs):
        self.archive_roots = archive_roots
        super().__init__(*args, **kwargs)

    def handle_get(self, include_body):
        url = urlsplit(self.path)
        parts = [unquote(part) for part in url.path.lstrip("/").split("/")]
        if parts[:2] == ["api", "attempts"] or parts[0] == "media":
            index = DashboardIndex(self.runs_dir, self.archive_roots, self.evaluation_dir)
            if parts == ["api", "attempts"]:
                self.send_json(index.list(), include_body)
                return
            if parts[:2] == ["api", "attempts"] and len(parts) >= 3:
                entry = index.get(parts[2])
                row = index.record(entry)
                if len(parts) == 3:
                    if row["state"] == "error":
                        row["failure"] = failure_details(entry.path)
                    self.send_json(row, include_body)
                    return
                if parts[3:] == ["events"]:
                    query = parse_qs(url.query)
                    after = max(-1, int(query.get("after", ["-1"])[0]))
                    limit = min(100, max(1, int(query.get("limit", ["100"])[0])))
                    status_fields = ("state", "active", "statusDetail", "endedAt", "elapsedMs")
                    self.send_json({
                        **entry.events(after, limit, terminal=row["terminal"]),
                        **{field: row[field] for field in status_fields},
                    }, include_body)
                    return
            if parts[0] == "media" and len(parts) > 2:
                entry = index.get(parts[1])
                if (asset := entry.asset("/".join(parts[2:]))) is not None:
                    self.send_file(asset, include_body)
                    return
        if parts in ([""], ["index.html"]):
            self.send_file(DIST / "preview.html", include_body)
            return
        if parts[0] == "assets":
            asset = local_asset(DIST / "assets", "/".join(parts[1:]))
        elif parts in (["capx_logo.svg"], ["favicon.svg"]):
            asset = local_asset(DIST, parts[0])
        else:
            asset = None
        if asset is None:
            self.send_error(404)
            return
        self.send_file(asset, include_body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DASHBOARD_PORT, help="Loopback port (default %(default)s).")
    parser.add_argument("--runs-dir", type=Path, default=experiments_root() / "tron2_dashboard_runs")
    parser.add_argument("--archive-root", type=Path, action="append", default=[],
                        help="Add a read-only archive root to the React monitor. May be repeated.")
    parser.add_argument("--evaluation-dir", type=Path, help="Include a standalone recorded evaluation.")
    parser.add_argument("--legacy", action="store_true", help="Serve the original dashboard for explicit rollback.")
    args = parser.parse_args()
    if not args.legacy and not (DIST / "preview.html").is_file():
        parser.error("Build the React dashboard with npm --prefix web-ui run build.")
    if args.legacy and args.archive_root:
        parser.error("Use --runs-dir to choose the run root for the legacy dashboard.")
    evaluation = args.evaluation_dir.expanduser().resolve() if args.evaluation_dir else None
    if evaluation is not None and not evaluation.is_dir():
        parser.error(f"Evaluation directory does not exist: {evaluation}")

    options = {"runs_dir": args.runs_dir.expanduser().resolve(), "evaluation_dir": evaluation}
    if args.legacy:
        handler = partial(LegacyDashboardHandler, **options)
    else:
        archives = (default_archive_root(), *(root.expanduser().resolve() for root in args.archive_root))
        handler = partial(DashboardHandler, archive_roots=archives, **options)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        mode = "legacy " if args.legacy else ""
        print(f"CaP-X {mode}dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
