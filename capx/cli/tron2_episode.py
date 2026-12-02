"""Run one isolated Route 2 episode and forward its dashboard events over SSH."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import time


PREFIX = "CAPX_EVENT\t"
STATE_PREFIX = "CAPX_ATTEMPT_STATE\t"
_ATTEMPT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}(?::[A-Za-z0-9][A-Za-z0-9_-]{0,63}){2}")
CODEX_VDM_MODEL = "openai/codex-cli-vdm"
ACTION_LOG_MARKERS = ("[TRON2", "Code block", "budget_exhausted", "Traceback")
GPU_POLL_INTERVAL_S = 2.0


def complete_lines(stream):
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(start)
            return
        yield line


def forward(events, log, capture=None, publish_attachments=None):
    for line in complete_lines(events):
        if (capture is not None or publish_attachments is not None) and line.startswith(PREFIX):
            try:
                event = json.loads(line[len(PREFIX):])
                if isinstance(event, dict):
                    if publish_attachments is not None:
                        publish_attachments(event)
                    if capture is not None:
                        capture(event)
            except json.JSONDecodeError:
                print("Could not decode Web UI event.", file=sys.stderr, flush=True)
        print(line, end="", flush=True)
    if log is not None:
        for line in complete_lines(log):
            if line.startswith(ACTION_LOG_MARKERS):
                event = {"type": "note", "model": "sim", "title": "TRON2", "text": line.rstrip()}
                if capture is not None:
                    capture(event)
                print(PREFIX + json.dumps(event), flush=True)


def check_connection(timeout_s):
    # The launcher keeps stdin open for the whole attempt and closes it to cancel.
    if select.select([sys.stdin], [], [], timeout_s)[0] and not os.read(sys.stdin.fileno(), 4096):
        raise KeyboardInterrupt


def nvidia_smi(*options):
    try:
        result = subprocess.run(
            ["nvidia-smi", *options, "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
    except FileNotFoundError as error:
        raise RuntimeError("nvidia-smi is unavailable on the simulation host.") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("nvidia-smi timed out while checking simulation GPUs.") from error
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or f"exit status {error.returncode}").strip()
        raise RuntimeError(f"nvidia-smi failed while checking simulation GPUs: {detail}") from error
    return result.stdout.strip()


def idle_gpu_indices(*options):
    rows = nvidia_smi(*options, "--query-gpu=index,memory.used,utilization.gpu").splitlines()
    if not rows:
        raise RuntimeError("nvidia-smi found no simulation GPUs.")
    try:
        stats = [tuple(map(int, row.split(","))) for row in rows]
        return [gpu for gpu, memory, utilization in stats if memory <= 256 and utilization == 0]
    except ValueError as error:
        raise RuntimeError("nvidia-smi returned invalid simulation GPU usage statistics.") from error


@contextmanager
def reserve_gpu(selection, runtime, *, wait_for_gpu=False, check_client=check_connection):
    announced = False
    requested = None if selection == "auto" else int(selection)
    while True:
        if wait_for_gpu:
            check_client(0)
        for gpu in idle_gpu_indices():
            if requested is not None and gpu != requested:
                continue
            with (runtime / f".simulation-gpu-{gpu}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if wait_for_gpu:
                    options = ("-i", str(gpu))
                    # Recheck the card under the lease just before starting the trial.
                    # An inactive compute process can report zero GPU utilization.
                    if not idle_gpu_indices(*options) or nvidia_smi(*options, "--query-compute-apps=pid"):
                        continue
                    check_client(0)
                yield str(gpu)
                return
        if not wait_for_gpu:
            raise RuntimeError("No idle simulation GPU matches the selection. Resume this run when a card is free.")
        if not announced:
            print("Waiting for an idle simulation GPU.", flush=True)
            announced = True
        check_client(GPU_POLL_INTERVAL_S)


def read_vdm_token():
    line = sys.stdin.buffer.readline()
    if not line:
        raise KeyboardInterrupt
    return line.decode().rstrip("\n")


def terminate(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=8)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def tool_attachment_publisher(attempt):
    from capx.web.tool_attachments import attachment_line, attachment_name

    sent = set()

    def publish(event):
        images = event.get("images")
        if event.get("kind") != "tool.step" or not isinstance(images, list):
            return
        for image in images:
            if (name := attachment_name(image)) is not None and name not in sent:
                if (line := attachment_line(attempt, name)) is not None:
                    print(line, flush=True)
                    sent.add(name)

    return publish


def standalone_preview(args):
    from capx.cli.tron2 import completed, record_event
    from capx.cli.tron2_lifecycle import PreviewAttempt

    attempt = args.attempt
    episode = attempt.parent
    try:
        (attempt / "events").mkdir()
    except OSError:
        print("Could not create Web UI events directory.", file=sys.stderr, flush=True)
        return None, None, None
    preview = PreviewAttempt.open(attempt, episode.parent.parent.name, episode.name, seed=args.seed,
                                  task=args.task, profile=args.tier, model=args.model)
    if preview is None:
        return None, None, None

    index = 0

    def capture(event):
        nonlocal index
        try:
            index = record_event(attempt, index, event, recorder=preview.recorder)
        except (OSError, KeyError, ValueError, TypeError):
            print("Could not capture Web UI event.", file=sys.stderr, flush=True)

    def finish(status):
        if (attempt / "data" / "evaluation").is_dir():
            (attempt / "evaluation").symlink_to("data/evaluation", target_is_directory=True)
        result = completed(attempt)
        if result is not None:
            preview.finish("complete", result)
        elif status["interrupted"]:
            preview.finish("interrupted", reason=status["reason"])
        else:
            preview.finish("error", reason=status.get("reason", "invalid_result"))

    return preview, capture, finish


def run(args):
    attempt = args.attempt
    attempt.mkdir(parents=True)
    status = {"exit_code": 1, "interrupted": False}
    process = None
    log = None
    capture = None
    preview = None
    finish_preview = None
    failure_stage = "launch_failed"
    forward_only = getattr(args, "web_ui_forward_only", False)
    preview_enabled = args.web_ui_preview or forward_only
    # The supervisor also runs by file path over SSH, without an installed package.
    if preview_enabled and not __package__:
        sys.path.insert(0, str(args.repo))
    check_client = time.sleep if args.web_ui_preview else check_connection

    def phase(state):
        if preview is not None:
            preview.transition(state)
        if forward_only:
            print(STATE_PREFIX + state, flush=True)

    leases = ExitStack()
    try:
        if args.web_ui_preview:
            preview, capture, finish_preview = standalone_preview(args)
        publish_attachments = tool_attachment_publisher(attempt) if forward_only else None
        needs_vdm_token = args.tier == "M3" and args.vdm_model == CODEX_VDM_MODEL
        vdm_token = read_vdm_token() if needs_vdm_token else None
        failure_stage = "gpu_unavailable"
        gpu = leases.enter_context(reserve_gpu(
            args.gpu, args.runtime, wait_for_gpu=args.wait_for_gpu, check_client=check_client,
        ))
        status["gpu"] = gpu
        failure_stage = "launch_failed"
        event_path = attempt / "dashboard-events.log"
        event_path.touch()
        output = attempt / "data"
        tabletop = output / "tabletop.log"
        env = dict(os.environ)
        env.pop("TRON2_MODEL_API_KEY", None)
        env.pop("TRON2_VDM_API_KEY", None)
        env.pop("CAPX_TRON2_CGN_CANDIDATES", None)
        env.pop("CAPX_WEB_V1", None)
        env.pop("CAPX_WEB_ATTEMPT_ID", None)
        if vdm_token is not None:
            env["TRON2_VDM_API_KEY"] = vdm_token
        env.update(
            TRON2_PYTHON=str(args.python), TRON2_SDK_DIR=str(args.sdk),
            CAPX_TRON2_LEFT_MOTION="servoj", HF_HUB_OFFLINE="1", IMAGEIO_FFMPEG_NO_PREVENT_SIGINT="1",
            CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu,
            OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
            NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
        )
        if preview_enabled:
            env["CAPX_WEB_V1"] = "1"
            identifier = preview.recorder.ids["attemptId"] if preview else getattr(args, "web_ui_attempt_id", None)
            if identifier:
                env["CAPX_WEB_ATTEMPT_ID"] = identifier
        url = "http://127.0.0.1:{}/v1/chat/completions"
        command = [
            "bash", "scripts/run_tron2_route2.sh", str(args.vendor), str(args.fixture), str(output),
            "--perception", "rgbd", "--task", args.task, "--prompt-variant", args.variant,
            "--thinking-mode", "thinking_on", "--request-timeout", "540", "--trial-timeout", "3600",
            "--dashboard-events", str(event_path),
            "--tier", args.tier, "--model", args.model, "--server-url", url.format(args.model_port),
            "--first-seed", str(args.seed), "--trials", "1", "--max-code-blocks", str(args.blocks),
            "--max-tokens", "8192", "--temperature", "0", "--cube-xy-jitter-m", str(args.jitter),
        ]
        if args.tier == "M2":
            command.append("--model-is-vlm")
        if args.tier == "M3":
            command.extend([
                "--vdm-model", args.vdm_model, "--vdm-model-is-vlm", "--vdm-server-url", url.format(args.vdm_port),
            ])
        if args.reuse_verified_vision:
            command.append("--reuse-verified-vision")
        print("Simulation GPU {} | {} {} seed {}".format(gpu, args.variant, args.tier, args.seed), flush=True)
        with event_path.open(encoding="utf-8") as events, (attempt / "launcher.log").open("w") as launcher_log:
            process = subprocess.Popen(
                command, cwd=args.repo, env=env, stdin=subprocess.DEVNULL,
                stdout=launcher_log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            failure_stage = "evaluation_failed"
            if preview_enabled:
                status["started_at"] = datetime.now(timezone.utc).isoformat()
            phase("running")
            while process.poll() is None:
                if log is None and tabletop.is_file():
                    log = tabletop.open(encoding="utf-8", errors="replace")
                forward(events, log, capture, publish_attachments)
                check_client(0.25)
            forward(events, log, capture, publish_attachments)
            status["exit_code"] = process.returncode
            if process.returncode:
                status["reason"] = failure_stage
    except KeyboardInterrupt:
        status.update(exit_code=130, interrupted=True, reason="cancelled")
    except BrokenPipeError:
        status.update(exit_code=130, interrupted=True, reason="connection_lost")
    except Exception as error:
        status.update(error=str(error), reason=failure_stage)
        print(str(error), file=sys.stderr, flush=True)
    finally:
        try:
            try:
                phase("finishing")
            except BrokenPipeError:
                pass
            if process is not None and process.poll() is None:
                terminate(process)
            if log is not None:
                log.close()
            if preview_enabled:
                status["ended_at"] = datetime.now(timezone.utc).isoformat()
            else:
                status.pop("reason", None)
            temporary = attempt / "launch_status.tmp"
            temporary.write_text(json.dumps(status) + "\n")
            temporary.replace(attempt / "launch_status.json")
            if finish_preview is not None:
                finish_preview(status)
        finally:
            if preview is not None:
                preview.finish("error", reason="finalization_failed")
            leases.close()
    return status["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("attempt", "repo", "vendor", "runtime", "python", "sdk", "fixture"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("variant", "tier", "model", "gpu"):
        parser.add_argument("--" + name, required=True)
    for name in ("model-port", "vdm-port", "seed", "blocks"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--jitter", type=float, required=True)
    parser.add_argument("--task", choices=("cube-lift", "cube-stack"), default="cube-lift")
    parser.add_argument("--vdm-model", default=CODEX_VDM_MODEL)
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--record-dashboard", "--web-ui-preview", dest="web_ui_preview", action="store_true",
                         help="Record this standalone attempt for the dashboard.")
    preview.add_argument("--web-ui-forward-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--web-ui-attempt-id", help=argparse.SUPPRESS)
    parser.add_argument("--reuse-verified-vision", action="store_true")
    parser.add_argument("--wait-for-gpu", action="store_true", help="Wait for an idle GPU with --gpu auto.")
    args = parser.parse_args()
    if args.web_ui_attempt_id and (not args.web_ui_forward_only or not _ATTEMPT_ID.fullmatch(args.web_ui_attempt_id)):
        parser.error("A valid preview attempt ID requires --web-ui-forward-only.")
    if args.wait_for_gpu and args.gpu != "auto":
        parser.error("--wait-for-gpu requires --gpu auto.")
    if args.web_ui_preview:
        args.attempt = args.attempt.resolve()
        names = args.attempt.parts[-4:]
        if (len(names) != 4 or names[1] != "episodes" or not names[3].startswith("attempt-")
                or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) for name in names)):
            parser.error("--record-dashboard requires a batch/episodes/trial/attempt-* output directory.")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    args.attempt.parent.mkdir(parents=True, exist_ok=True)
    with (args.attempt.parent / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The previous attempt is still stopping on 4090w. Resume this run shortly.", file=sys.stderr)
            return 1
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
