"""Exercise the canonical dashboard switch on an isolated loopback port.

Run after building the frontend with npm and with Node 22+ and Chrome:

    python3 web-ui/tests/phase5_dashboard.py --experiments-root ~/Cap-X-experiments

The recorder runs in a separate process. It advances after Chrome closes and
again with no dashboard listening, before the explicit legacy fallback opens.
One archived run and an existing video and camera sample are read only.
"""

import argparse
from base64 import b64encode
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp
import time
from urllib.error import URLError
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

CHECKOUT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CHECKOUT))

from capx.cli.tron2 import record_event
from capx.cli.tron2_lifecycle import PreviewAttempt
from capx.utils.experiment_paths import experiments_root
from capx.web.records import write_record


BATCH = "phase5-switch-fixture"
TRIAL = "seed-003"
FAILED = f"{BATCH}:{TRIAL}:attempt-001"
RETRY = f"{BATCH}:{TRIAL}:attempt-002"
LEGACY_LINK = f"tron2:{BATCH}:{TRIAL}"
ARCHIVE_LINK = "tron2:tron2_cube_stack_m2_20261128:v2-M2-seed-003"
AFTER_CHROME = "progress-after-browser-close"
DASHBOARD_OFFLINE = "progress-with-dashboard-offline"
SETTINGS = {"task": "cube-stack", "model": "qwen-fixture"}


def wait_for(check, name, *, child=None, seconds=45):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if value := check():
            return value
        if child is not None and child.poll() is not None:
            raise RuntimeError(f"{name}: subprocess exited with status {child.returncode}")
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {name}")


def json_get(base, path):
    with urlopen(base + path, timeout=3) as response:
        return json.load(response)


def write_manifest(root, attempt, state):
    write_record(root / "manifest.json", {
        "run_id": BATCH,
        "settings": SETTINGS,
        "episodes": [{
            "id": TRIAL, "seed": 3, "tier": "M2", "state": state,
            "active_attempt": attempt.relative_to(root).as_posix(),
        }],
    })


def worker(config):
    control, runs = Path(config["output"]), Path(config["runs"])
    root = runs / BATCH
    fields = {"seed": 3, "task": "cube-stack", "profile": "M2", "model": "qwen-fixture"}

    first_path = root / "episodes" / TRIAL / "attempt-001"
    first_path.mkdir(parents=True)
    first = PreviewAttempt(first_path, BATCH, TRIAL, **fields)
    first.transition("running")
    write_record(first_path / "launch_status.json", {"exit_code": 17, "reason": "worker_failed"})
    first.finish("error", reason="worker_failed")
    write_manifest(root, first_path, "error")

    retry_path = first_path.with_name("attempt-002")
    (retry_path / "events").mkdir(parents=True)
    retry = PreviewAttempt(retry_path, BATCH, TRIAL, **fields)
    retry.transition("running")
    write_manifest(root, retry_path, "running")
    index = 0

    def record(event):
        nonlocal index
        index = record_event(retry_path, index, event, recorder=retry.recorder)

    def mark(stage):
        write_record(control / f"{stage}.json", {"pid": os.getpid(), "events": retry.recorder.seq})

    def advance(stage, text):
        wait_for((control / f"go-{stage}").is_file, stage, seconds=150)
        record({"type": "note", "model": "sim", "text": text, "title": text})
        mark(stage)

    try:
        image = b64encode(Path(config["image"]).read_bytes()).decode()
        record({"type": "frame", "jpeg": image, "round": 1, "phase": "initial_observation"})
        model = {"request_id": "fixture-code", "model": "qwen", "purpose": "coding", "round": 1, "turn": 0}
        record({"type": "request", **model, "body": {"messages": [{"role": "user", "content": "Stack the cubes."}]}})
        record({"type": "delta", **model, "content": "ready"})
        record({"type": "reply", **model, "status": 200,
                "body": {"choices": [{"message": {"content": "observe_object('red cube')"}}]}})
        record({"type": "observation", "kind": "execution.started", "block_id": "1", "round": 1,
                "code": "observe_object('red cube')"})
        record({"type": "observation", "kind": "tool.step", "block_id": "1", "round": 1,
                "tool_name": "observe_object", "step_id": "fixture-observation", "step_index": 0,
                "text": "Recorded red cube", "status": "succeeded", "details": {"object": "red cube"},
                "images": [f"data:image/jpeg;base64,{image}"]})
        mark("running")
        advance("no-browser", AFTER_CHROME)
        advance("no-dashboard", DASHBOARD_OFFLINE)
        wait_for((control / "go-finish").is_file, "completion", seconds=150)
        record({"type": "observation", "kind": "execution.finished", "block_id": "1", "round": 1,
                "sandbox_rc": 0, "reward": 1, "task_completed": True})
        retry.transition("finishing")
        evaluation = retry_path / "evaluation"
        evaluation.mkdir()
        shutil.copyfile(config["video"], evaluation / "video_combined.mp4")
        result = {"trial": 1, "seed": 3, "reward": 1, "task_completed": True, "sandbox_rc": 0,
                  "video": "video_combined.mp4", "placement_error_mm": 4.0}
        write_record(evaluation / "results.json", SETTINGS | {"trials": [result]})
        write_record(retry_path / "launch_status.json", {"exit_code": 0})
        retry.finish("complete", result)
        write_manifest(root, retry_path, "complete")
        mark("complete")
    finally:
        retry.finish("cancelled", reason="cancelled")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


@contextmanager
def dashboard(config, name, port, *, legacy=False):
    log = Path(config["output"]) / f"{name}.log"
    command = [sys.executable, "-m", "capx.web.dashboard", "--port", str(port),
               "--runs-dir", config["runs"]]
    if legacy:
        command.append("--legacy")
    else:
        command.extend(["--archive-root", config["archive"]])
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=CHECKOUT, stdout=stream, stderr=subprocess.STDOUT)
        try:
            match = wait_for(lambda: re.search(r"http://127\.0\.0\.1:[0-9]+", log.read_text()),
                             f"{name} listening (see {log})", child=process)
            base = match[0]
            active_port = urlsplit(base).port
            if port and active_port != port:
                raise AssertionError(f"Requested port {port}, started on {active_port}")
            health = json_get(base, "/health")
            assert Path(health["runs_dir"]).resolve() == Path(config["runs"])
            yield base, active_port, health
        finally:
            stop(process)


def browser(config, mode, base):
    output = Path(config["output"]) / mode
    output.mkdir()
    config_path = output / "config.json"
    write_record(config_path, config | {"baseUrl": base, "mode": mode, "output": str(output)})
    subprocess.run(["node", str(Path(__file__).with_suffix(".mjs")), str(config_path)], check=True, timeout=90)
    return json.loads((output / "result.json").read_text())


def verify_progress(output, child, stage, previous):
    (output / f"go-{stage}").touch()
    ready = output / f"{stage}.json"
    wait_for(ready.is_file, stage, child=child)
    progress = json.loads(ready.read_text())
    assert progress["pid"] == child.pid
    assert progress["events"] > previous["events"]
    return progress


def verify_offline(base):
    try:
        json_get(base, "/health")
    except URLError as error:
        if isinstance(error.reason, ConnectionRefusedError):
            return
        raise
    raise AssertionError("The dashboard was reachable while testing offline progress")


def content_digest(paths):
    return {str(path): sha256(path.read_bytes()).hexdigest() for path in paths}


def main():
    if sys.argv[1:2] == ["--fixture-worker"]:
        worker(json.loads(Path(sys.argv[2]).read_text()))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", type=Path, default=experiments_root())
    parser.add_argument("--chrome", default=os.environ.get("CHROME_BIN") or shutil.which("google-chrome")
                        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    parser.add_argument("--output-parent", type=Path)
    args = parser.parse_args()
    chrome = Path(shutil.which(args.chrome) or args.chrome).expanduser().resolve()
    if not os.access(chrome, os.X_OK):
        parser.error("Pass --chrome with an executable Chrome.")
    experiments = args.experiments_root.expanduser().resolve()
    archive = experiments / "historical/mac/tron2-results/tron2_dashboard_runs"
    legacy = archive / "tron2_cube_stack_m2_20261128"
    image = legacy / "episodes/v2-M2-seed-003/attempt-001/latest.jpg"
    video_dir = experiments / "tron2_dashboard_runs/webui-accept-stack-Le4Wyt/episodes/v2-M2-seed-004/attempt-001"
    video = next(iter(sorted(video_dir.rglob("video_combined.mp4"))), None)
    if video is None or not image.is_file() or not (legacy / "manifest.json").is_file():
        parser.error("The historical stack frame and successful stack replay fixture are required.")
    archived = (legacy / "manifest.json", image, video)
    integrity = content_digest(archived)

    output = Path(mkdtemp(prefix="capx-phase5-dashboard.", dir=args.output_parent)).resolve()
    print(f"Browser evidence: {output}", flush=True)
    config = {
        "chromePath": str(chrome), "output": str(output), "runs": str(output / "runs"),
        "archive": str(archive), "image": str(image), "video": str(video),
        "failed": FAILED, "retry": RETRY, "legacyLink": LEGACY_LINK, "archiveLink": ARCHIVE_LINK,
        "offlineText": DASHBOARD_OFFLINE,
    }
    worker_config = output / "worker.json"
    write_record(worker_config, config)
    with (output / "worker.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--fixture-worker", str(worker_config)],
                                 cwd=CHECKOUT, stdout=log, stderr=subprocess.STDOUT)
        try:
            start = output / "running.json"
            wait_for(start.is_file, "worker ready", child=child)
            running = json.loads(start.read_text())
            with dashboard(config, "modern", 0) as (base, port, initial_health):
                active = browser(config, "active", base)
                no_browser = verify_progress(output, child, "no-browser", running)
                detail = json_get(base, "/api/attempts/" + quote(RETRY, safe=""))
                assert detail["active"] and detail["state"] == "running"
            verify_offline(base)
            offline = verify_progress(output, child, "no-dashboard", no_browser)
            with dashboard(config, "legacy", port, legacy=True) as (fallback_url, _, legacy_health):
                assert initial_health["protocol"] != legacy_health["protocol"]
                assert fallback_url == base
                (output / "go-finish").touch()
                complete_path = output / "complete.json"
                wait_for(complete_path.is_file, "worker finished", child=child)
                complete = json.loads(complete_path.read_text())
                assert complete["pid"] == running["pid"] == child.pid
                assert complete["events"] > offline["events"]
                assert child.wait(timeout=5) == 0
                rollback = browser(config, "legacy", fallback_url)
            with dashboard(config, "restored", port) as (restored_url, _, restored_health):
                assert restored_url == base
                assert restored_health["protocol"] == initial_health["protocol"]
                restored = browser(config, "restored", restored_url)

            assert content_digest(archived) == integrity, "Browser rehearsal changed a source artifact"
            evidence = {
                "active": active, "rollback": rollback, "restored": restored,
                "progress": {"workerPid": child.pid, "events": [running["events"], no_browser["events"],
                                                               offline["events"], complete["events"]]},
                "samePort": port, "sourceArtifactsUnchanged": True,
            }
            write_record(output / "result.json", evidence)
            print(json.dumps(evidence, ensure_ascii=False))
        finally:
            stop(child)


if __name__ == "__main__":
    main()
