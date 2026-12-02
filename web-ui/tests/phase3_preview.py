"""Run after `npm --prefix web-ui run build` with Node 22+ and Chrome.

    python3 web-ui/tests/phase3_preview.py --experiments-root ~/Cap-X-experiments

Uses a temporary loopback preview, a copied successful attempt, read-only
archives, and local camera/model fixtures. Pass --chrome or CHROME_BIN to
select Chrome. Evidence is saved under the printed directory.
"""

import argparse
from functools import partial
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from threading import Thread
import time
from urllib.parse import unquote, urlsplit

CHECKOUT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CHECKOUT))

from capx.cli.tron2_lifecycle import PreviewAttempt
from capx.utils.experiment_paths import experiments_root
from capx.web.dashboard import DIST, DashboardHandler
from capx.web.records import AttemptRecorder


def trial_path(runs, trial):
    path = runs / "stage3-browser-fixture" / "episodes" / trial / "attempt-001"
    path.mkdir(parents=True)
    return path


def frame(recorder, source, round_number):
    image = recorder.attempt / "latest.jpg"
    temporary = image.with_suffix(".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(image)
    recorder.capture({"type": "frame", "round": round_number, "phase": "initial_observation"})


def model_message(recorder, identifier, round_number, provider="qwen", purpose="coding", *, answer=None):
    fields = {
        "request_id": identifier, "round": round_number, "model": provider,
        "role": purpose, "purpose": purpose,
        "phase": "visual_feedback" if purpose == "visual_differencing" else "coding",
    }
    request = {"messages": [{"role": "user", "content": identifier}]}
    recorder.capture({"type": "request", **fields, "body": request})
    answer = answer if answer is not None else f"{identifier}: fixture response"
    for part in ("fixture ", "response"):
        recorder.capture({"type": "delta", **fields, "content": part})
    recorder.capture({"type": "reply", **fields, "body": {"output_text": answer}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=experiments_root())
    parser.add_argument("--chrome", default=os.environ.get("CHROME_BIN") or shutil.which("google-chrome")
                        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    parser.add_argument("--output-parent", type=Path)
    args = parser.parse_args()
    chrome = Path(shutil.which(args.chrome) or args.chrome).expanduser().resolve()
    if not os.access(chrome, os.X_OK):
        parser.error("Set --chrome to an executable Chrome binary.")
    if not (DIST / "preview.html").is_file():
        parser.error("Build the frontend with npm --prefix web-ui run build.")
    experiments = args.experiments_root.expanduser().resolve()
    archive = experiments / "historical/mac/tron2-results/tron2_dashboard_runs"
    batch, seed = "webui-accept-stack-Le4Wyt", "v2-M2-seed-004"
    source = experiments / "tron2_dashboard_runs" / batch
    archived_stack = archive / "tron2_cube_stack_m2_20261128/episodes"
    frames = [archived_stack / f"v2-M2-seed-00{seed_number}/attempt-001/latest.jpg" for seed_number in (3, 2)]
    if not (source / "episodes" / seed / "attempt-001/web-v1/attempt.json").is_file():
        parser.error(f"The 8-request successful stack recording is missing from {source}")
    if not all(image.is_file() for image in frames):
        parser.error(f"The two recorded camera samples are missing from {archived_stack}")
    if frames[0].read_bytes() == frames[1].read_bytes():
        parser.error("Stage 3 pinning needs different camera samples.")

    output = Path(mkdtemp(prefix="capx-phase3-preview.", dir=args.output_parent)).resolve()
    print(f"Browser evidence: {output}", flush=True)
    runs = output / "runs"
    target = runs / batch
    shutil.copytree(source / "episodes" / seed, target / "episodes" / seed)
    shutil.copy2(source / "manifest.json", target / "manifest.json")
    sample = target / "episodes" / seed / "attempt-001/evaluation"
    replay = next(sample.rglob("video_combined.mp4"), None)
    if replay is None:
        raise FileNotFoundError(f"No combined recording in {sample}")
    fields = {"seed": 3, "task": "cube-stack", "profile": "Browser fixture", "model": "Fixture"}
    bank = "stage3-browser-fixture"
    live = PreviewAttempt(trial_path(runs, "live"), bank, "live", **fields)
    try:
        live.transition("running")
        frame(live.recorder, frames[0], 1)
        for round_number in range(1, 10):
            answer = (
                "先读取对象位置。\n\n```python\npose = observe_object('red cube')\n```\n\n再检查抓取姿态。"
                if round_number == 1 else None
            )
            model_message(live.recorder, f"read-{round_number}", round_number, answer=answer)
        model_message(live.recorder, "visual-model-same-qwen-address", 9, purpose="visual_differencing")
        model_message(live.recorder, "codex-review", 9, provider="codex", purpose="visual_differencing")
        live.recorder.emit("round.phase", round=9, phase="execution")
        still = AttemptRecorder(trial_path(runs, "no-video"), bank, "no-video", **fields)
        frame(still, frames[0], 1)
        still.finish("complete", {"trial": 1, "seed": 3, "reward": 0, "task_completed": False})
        slow = AttemptRecorder(trial_path(runs, "late-response"), bank, "late-response", **fields)
        model_message(slow, "stale-cross-attempt", 1)
        slow.finish("complete", {"trial": 1, "seed": 3, "reward": 0, "task_completed": False})

        class Fixtures(DashboardHandler):
            def handle_get(self, include_body):
                path = unquote(urlsplit(self.path).path)
                if path == f"/api/attempts/{slow.ids['attemptId']}/events":
                    time.sleep(1.5)
                super().handle_get(include_body)

            def do_POST(self):
                if self.path == "/fixture/advance":
                    frame(live.recorder, frames[1], 10)
                    model_message(live.recorder, "new-live-content", 10)
                elif self.path == "/fixture/finish":
                    destination = live.recorder.attempt / "evaluation/video_combined.mp4"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(replay, destination)
                    live.finish("complete", {"trial": 1, "seed": 3, "reward": 1,
                                             "task_completed": True, "video": destination.name})
                else:
                    self.send_error(404)
                    return
                self.send_json({"ok": True}, True)

        handler = partial(Fixtures, runs_dir=runs, archive_roots=(archive,))
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            config = output / "fixtures.json"
            config.write_text(json.dumps({
                "baseUrl": f"http://127.0.0.1:{server.server_port}", "chromePath": str(chrome),
                "output": str(output), "replayId": f"{batch}:{seed}:attempt-001",
                "liveId": live.recorder.ids["attemptId"], "unrecordedId": still.ids["attemptId"],
                "slowId": slow.ids["attemptId"],
            }))
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                subprocess.run(["node", str(Path(__file__).with_suffix(".mjs")), str(config)], check=True)
            finally:
                server.shutdown()
                thread.join()
    finally:
        live.finish("cancelled", reason="cancelled")


if __name__ == "__main__":
    main()
