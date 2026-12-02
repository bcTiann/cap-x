"""Run from the checkout root after `npm --prefix web-ui run build`.

Use Python 3.10+, Node 22+, and Chrome:
    python3 web-ui/tests/phase1_preview.py --experiments-root ~/Cap-X-experiments

The preview uses a temporary port and fixture directory. Browser evidence goes
to the printed directory. Pass --chrome or CHROME_BIN to select the executable.
"""

import argparse
from functools import partial
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from threading import Thread

CHECKOUT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CHECKOUT))

from capx.cli.tron2_lifecycle import PreviewAttempt
from capx.utils.experiment_paths import experiments_root
from capx.web.dashboard_legacy import run_entries
from capx.web.dashboard import DIST, DashboardHandler
from capx.web.records import AttemptRecorder


def archive_digest(root):
    tree, total = sha256(), 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            digest = sha256(os.fsencode(path.readlink()))
            kind = b"link"
        elif path.is_file():
            digest = sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            total += 1
            kind = b"file"
        else:
            continue
        tree.update(kind + b"\0" + os.fsencode(path.relative_to(root)) + b"\0" + digest.digest())
    return {"files": total, "tree_sha256": tree.hexdigest()}


def main():
    mac_chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=experiments_root())
    parser.add_argument("--chrome", default=os.environ.get("CHROME_BIN") or shutil.which("google-chrome") or mac_chrome)
    parser.add_argument("--output-parent", type=Path, help="Existing directory for the new evidence directory.")
    args = parser.parse_args()
    if not (DIST / "preview.html").is_file():
        parser.error("Build the frontend with npm --prefix web-ui run build.")
    chrome = Path(shutil.which(args.chrome) or args.chrome).expanduser().resolve()
    if not os.access(chrome, os.X_OK):
        parser.error("Set --chrome to an executable Chrome binary.")
    root = args.experiments_root.expanduser().resolve()
    legacy = root / "historical/mac/tron2-results"
    archive = legacy / "tron2_dashboard_runs"
    batch, seed = "graspgenx35-stack-a800-xy4-v1", "v2-M2-seed-007"
    retry_source = root / "tron2_dashboard_runs" / batch
    if not (archive / "tron2_cube_stack_m2_20261128/manifest.json").is_file():
        parser.error(f"No Nov 28 stack recording found in {archive}")
    if not (retry_source / "episodes" / seed / "attempt-002").is_dir():
        parser.error(f"No seed 007 retry recording found in {retry_source}")
    standalone = legacy / "s-m-benchmark-20261126/evaluation/M1/evaluation"
    evaluation = standalone if standalone.is_dir() else None
    legacy_ids = sorted(row["id"] for row in run_entries(archive))
    before = archive_digest(archive)

    output = Path(mkdtemp(prefix="capx-phase1-preview.", dir=args.output_parent)).resolve()
    print(f"Browser evidence: {output}", flush=True)
    runs = output / "runs"
    target = runs / batch
    shutil.copytree(retry_source / "episodes" / seed, target / "episodes" / seed)
    shutil.copy2(retry_source / "manifest.json", target / "manifest.json")
    fixture, attempt_name = "browser-phase1", "attempt-001"
    fields = {"seed": 3, "task": "bowl-on-plate", "profile": "M2", "model": "Fixture"}

    def path_for(trial):
        path = runs / fixture / "episodes" / trial / attempt_name
        path.mkdir(parents=True)
        return path

    owned = PreviewAttempt(path_for("owned-queue"), fixture, "owned-queue", **fields)
    try:
        cancelled = PreviewAttempt(path_for("cancelled-queue"), fixture, "cancelled-queue", **fields)
        cancelled.finish("cancelled", reason="cancelled")
        unknown = AttemptRecorder(path_for("unknown"), fixture, "unknown", **fields, state="unknown")
        handler = partial(DashboardHandler, runs_dir=runs, archive_roots=(archive,), evaluation_dir=evaluation)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            config = output / "fixtures.json"
            config.write_text(json.dumps({
                "baseUrl": f"http://127.0.0.1:{server.server_port}",
                "output": str(output), "chromePath": str(chrome), "legacyIds": legacy_ids,
                "queuedId": owned.recorder.ids["attemptId"], "cancelledId": cancelled.recorder.ids["attemptId"],
                "unknownId": unknown.ids["attemptId"], "hasStandalone": evaluation is not None,
            }))
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                subprocess.run(["node", str(Path(__file__).with_suffix(".mjs")), str(config)], check=True)
            finally:
                server.shutdown()
                worker.join()
    finally:
        owned.finish("cancelled", reason="cancelled")
        after = archive_digest(archive)
        (output / "archive-integrity.json").write_text(json.dumps({"before": before, "after": after}, indent=2) + "\n")
        if after != before:
            raise RuntimeError(f"Archive contents changed during the browser check: {archive}")
        print(f"Archive unchanged: {before['files']} files, SHA-256 {before['tree_sha256']}")


if __name__ == "__main__":
    main()
