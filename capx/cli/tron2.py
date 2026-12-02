#!/usr/bin/env python3
"""Launch and resume recorded TRON2 evaluations from the Mac."""

import argparse
import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from threading import Event, Lock
import time
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener

from capx.cli.tron2_episode import STATE_PREFIX
from capx.cli.tron2_lifecycle import PreviewAttempt
from capx.utils.experiment_paths import REPO_ROOT, experiments_root
from capx.web.dashboard_contract import DASHBOARD_HEALTH_PATH, DASHBOARD_PORT, dashboard_identity
from capx.web.tool_attachments import WIRE_PREFIX, receive_attachment, recover_attachments


A800_SCRIPTS = REPO_ROOT / "scripts" / "tron2"
MODEL = "Qwen/Qwen3.8-27B"
VDM_MODEL = "openai/codex-cli-vdm"
BUNDLED_CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
EVENT_PREFIX = "CAPX_EVENT\t"
TIERS = ("M1", "M2", "M3")
CONDITIONS = TIERS + tuple(f"{variant}:{tier}" for variant in ("v1", "v2") for tier in TIERS)
TASKS = ("cube-lift", "cube-stack")
SIM_PATHS = {
    "sim_repo": "repo",
    "sim_python": "python",
    "sim_controller": "vendor",
    "sim_sdk": "sdk",
    "sim_fixture": "fixture",
    "sim_runtime": "runtime",
    "sim_runs": "runs",
}
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
HTTP = build_opener(ProxyHandler({}))


def save_bytes(path, data):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_manifest(root, manifest):
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    save_bytes(root / "manifest.json", text.encode())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class SSH:
    def __init__(self, host, control):
        self.host = host
        self.options = ["ssh", "-S", str(control), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]

    def __enter__(self):
        subprocess.run(self.options + [
            "-fNTM", "-o", "ControlPersist=no", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3", self.host,
        ], check=True)
        return self

    def __exit__(self, *_):
        subprocess.run(self.options + ["-O", "exit", self.host], capture_output=True)

    def command(self, args):
        return self.options + ["-T", self.host, shlex.join(map(str, args))]

    def run(self, *args, **options):
        return subprocess.run(self.command(args), check=True, **options)

    def forward(self, option, address):
        result = subprocess.run(self.options + [
            "-O", "forward", "-o", "ExitOnForwardFailure=yes", option, address, self.host,
        ], check=True, text=True, stdout=subprocess.PIPE)
        return result.stdout.strip()


def loopback_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def from_http(url):
    with HTTP.open(url, timeout=3) as response:
        return json.load(response)


def stop_local(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=6)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def episode_url(port, root, episode, *, attempt=None, legacy=False):
    base = f"http://127.0.0.1:{port}/"
    if legacy:
        selection = f"tron2:{root.name}:{episode['id']}"
        return base + "?run=" + quote(selection, safe=":")
    active = attempt if attempt is not None else episode.get("active_attempt")
    if active is None:
        return base
    selection = f"{root.name}:{episode['id']}:{Path(active).name}"
    return base + "?attempt=" + quote(selection, safe=":")


def matching_dashboard(port, expected):
    url = f"http://127.0.0.1:{port}{DASHBOARD_HEALTH_PATH}"
    message = (
        f"Port {port} is serving a different dashboard protocol, experiment root, "
        "or application. Choose an unused --dashboard-port."
    )
    try:
        actual = from_http(url)
    except ConnectionRefusedError:
        return False
    except URLError as error:
        if isinstance(error.reason, ConnectionRefusedError):
            return False
        raise RuntimeError(message) from error
    except (ConnectionError, TimeoutError, ValueError) as error:
        raise RuntimeError(message) from error
    if actual != expected:
        raise RuntimeError(message)
    return True


def dashboard(root, port, *, legacy=False):
    expected = dashboard_identity(root.parent, legacy=legacy)
    if matching_dashboard(port, expected):
        return
    command = [
        sys.executable, "-m", "capx.web.dashboard", "--runs-dir", expected["runs_dir"], "--port", str(port),
    ]
    if legacy:
        command.append("--legacy")
    with (root / "dashboard.log").open("ab") as log:
        process = subprocess.Popen(
            command, cwd=REPO_ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        for _ in range(30):
            # A concurrent launcher may have won the bind using the same root and protocol.
            if matching_dashboard(port, expected):
                return
            if process.poll() is not None:
                break
            time.sleep(0.1)
        raise RuntimeError(f"Dashboard could not start. See {root / 'dashboard.log'}.")
    except BaseException:
        stop_local(process)
        raise


def find_vdm_cli():
    configured = os.environ.get("CODEX_BIN")
    if configured:
        cli = shutil.which(os.path.expanduser(configured))
        if not cli:
            raise RuntimeError(f"CODEX_BIN is not executable: {configured}")
    else:
        cli = shutil.which("codex") or shutil.which(BUNDLED_CODEX)
    if not cli:
        raise RuntimeError("Codex CLI was not found. Add it to PATH or set CODEX_BIN.")
    account = subprocess.run([cli, "login", "status"], capture_output=True, text=True, timeout=10)
    if account.returncode != 0 or "Logged in using ChatGPT" not in account.stdout + account.stderr:
        raise RuntimeError("Run codex login on the Mac before running M3.")
    return cli


def open_vdm(stack, sim, root, cli):
    local = loopback_port()
    token = secrets.token_urlsafe(32)
    env = dict(os.environ)
    env.setdefault("CAPX_CODEX_VDM_TIMEOUT", "180")
    with (root / "vdm.log").open("ab") as log:
        process = subprocess.Popen([
            sys.executable, "-m", "capx.cli.codex_vdm_server", cli, str(local),
        ], cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    stack.callback(stop_local, process)
    process.stdin.write((token + "\n").encode())
    process.stdin.close()
    for _ in range(40):
        if process.poll() is not None:
            break
        try:
            if from_http(f"http://127.0.0.1:{local}/health")["model"] == VDM_MODEL:
                remote_port = sim.forward("-R", f"127.0.0.1:0:127.0.0.1:{local}")
                return int(remote_port), token
        except (ConnectionError, URLError, TimeoutError, ValueError):
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Mac VDM bridge failed to start. See {root / 'vdm.log'}.")


def stop_owned_a800(a800, owned):
    with (A800_SCRIPTS / "stop_a800.py").open("rb") as script:
        result = subprocess.run(a800.command(["python3", "-", *owned]), stdin=script)
    if result.returncode:
        print(f"A800 cleanup returned {result.returncode}. Owned run directory {owned[0]}", file=sys.stderr)


def open_model(stack, sim, a800, args, root, *, image_limit, with_vdm):
    port = args.a800_port
    service = {"managed": False, "port": port}
    if port is None:
        print("Starting the A800 Qwen FlashInfer + MTP5 service.", flush=True)
        command = ["bash", "-s", "--", args.a800_gpu, args.a800_base or "", image_limit]
        if args.a800_max_model_len is not None:
            command.append(args.a800_max_model_len)
        with (A800_SCRIPTS / "start_a800.sh").open("rb") as script:
            result = a800.run(*command, stdin=script, stdout=subprocess.PIPE)
        owned = re.search(rb"^RUN_DIR=([^\r\n]+) PID=(\d+) PORT=(\d+) GPU=(\d+)$", result.stdout, re.MULTILINE)
        if not owned:
            raise RuntimeError("A800 starter did not return ownership information.")
        metadata = [value.decode() for value in owned.groups()]
        stack.callback(stop_owned_a800, a800, metadata)
        service = dict(zip(("run_dir", "pid", "port", "gpu"), metadata))
        service.update(
            managed=True, image_limit=image_limit,
            vllm_version="0.29.0", attention_backend="flashinfer-native",
            mtp_tokens=5, cuda_graph_mode="PIECEWISE",
        )
        port = int(metadata[2])
    local = loopback_port()
    a800.forward("-L", f"127.0.0.1:{local}:127.0.0.1:{port}")
    for _ in range(100):
        try:
            models = from_http(f"http://127.0.0.1:{local}/v1/models")["data"]
            model = next((item for item in models if item["id"] == MODEL), None)
            if model is not None:
                break
        except (ConnectionError, URLError, TimeoutError, ValueError):
            pass
        time.sleep(2)
    else:
        raise RuntimeError(f"Qwen endpoint did not become ready on A800 loopback port {port}.")
    service["max_model_len"] = model.get("max_model_len")
    save_bytes(root / "a800.json", json.dumps(service, indent=2).encode())
    coding_port = int(sim.forward("-R", f"127.0.0.1:0:127.0.0.1:{local}"))
    vdm_port = 0
    if with_vdm:
        # OpenSSH reuses an identical dynamic forward. A second loopback
        # spelling keeps the VDM listener distinct and targets the same tunnel.
        vdm_port = int(sim.forward("-R", f"localhost:0:127.0.0.1:{local}"))
        if vdm_port == coding_port:
            raise RuntimeError("Coding and VDM require separate 4090w loopback ports.")
    return coding_port, vdm_port


def prepare_remote_run(sim, root, manifest):
    settings = manifest["settings"]
    repo = settings["repo"]
    revision = ["rev-parse", "--verify", "HEAD"]
    local = subprocess.check_output(["git", "-C", REPO_ROOT, *revision], text=True).strip()
    remote = sim.run("git", "-C", repo, *revision, capture_output=True, text=True).stdout.strip()
    if local != remote:
        raise RuntimeError(
            f"Update {repo} on {sim.host} to the Mac TRON2 revision before running. "
            f"Mac {local[:12]}, simulation host {remote[:12]}."
        )
    changes = sim.run(
        "git", "-C", repo, "status", "--porcelain", "--untracked-files=normal", capture_output=True, text=True,
    ).stdout.splitlines()
    if "remote_root" not in manifest:
        sim.run("mkdir", "-p", "--", settings["runs"], settings["runtime"])
        remote_template = PurePosixPath(settings["runs"]) / f"{root.name}.XXXXXXXX"
        result = sim.run("mktemp", "-d", remote_template, capture_output=True, text=True)
        manifest["remote_root"] = result.stdout.strip()
        save_manifest(root, manifest)
    return {"repo": repo, "git_head": remote, "working_tree_changes": changes}


def verify_vision(sim, manifest, endpoint, token=None, *, image_count=1):
    settings = manifest["settings"]
    repo = settings["repo"]
    port, model = endpoint
    probe = (
        "import sys\n"
        "from scripts.run_tron2_model import _check_vision_endpoint\n"
        "_check_vision_endpoint(sys.argv[1], sys.argv[2], sys.stdin.readline().strip(), True, "
        "image_count=int(sys.argv[3]))\n"
    )
    print(f"Checking {model} on loopback port {port} with {image_count} image(s).", flush=True)
    sim.run("env", f"PYTHONPATH={repo}", "NO_PROXY=127.0.0.1,localhost", "no_proxy=127.0.0.1,localhost",
            settings["python"], "-c", probe, model, f"http://127.0.0.1:{port}/v1/chat/completions",
            image_count, input=token + "\n" if token else "", text=True)


def record_event(attempt, index, event, prefix="", *, recorder=None):
    if event["type"] == "frame":
        image = base64.b64decode(event["jpeg"], validate=True)
        if image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9"):
            save_bytes(attempt / "latest.jpg", image)
            if recorder is not None:
                recorder.capture(event)
        return index
    if recorder is not None:
        recorder.capture(event)
    if event["type"] == "observation":
        return index
    payload = json.dumps(event, ensure_ascii=False).encode()
    save_bytes(attempt / "events" / f"{index:08d}.json", payload)
    if event["type"] in ("request", "reply"):
        print(f"{prefix}  {event.get('model')} {event['type']} {event.get('status', '')}".rstrip(), flush=True)
    return index + 1


def download(sim, remote, attempt):
    check = subprocess.run(sim.command(["test", "-d", remote]), capture_output=True)
    if check.returncode == 1:
        return
    check.check_returncode()
    with tempfile.TemporaryFile() as archive:
        sim.run("tar", "-cf", "-", "-C", remote, ".", stdout=archive)
        archive.seek(0)
        with tempfile.TemporaryDirectory(dir=attempt) as directory:
            staging = Path(directory)
            with tarfile.open(fileobj=archive, mode="r:") as tar:
                tar.extractall(staging, filter="data")
            recover_attachments(staging, attempt)
            data = staging / "data"
            if data.is_dir():
                # Rename complete artifacts so the dashboard reads only stable files.
                for path in ("controller.log", "joystick.log", "tabletop.log", "evaluation"):
                    source = data / path
                    target = attempt / path
                    if source.is_dir() and target.is_dir():
                        shutil.copytree(source, target, dirs_exist_ok=True)
                    elif source.exists():
                        source.replace(target)
            for name in ("launcher.log", "launch_status.json", "dashboard-events.log"):
                if (staging / name).is_file():
                    (staging / name).replace(attempt / name)


def completed(attempt):
    try:
        status = read_json(attempt / "launch_status.json")
        result = read_json(attempt / "evaluation" / "results.json")
        row, = result["trials"]
        if status["exit_code"] or row["error"] or row["video_error"] or row["video_frames"] < 1:
            return None
        path = (attempt / "evaluation" / row["video"]).resolve()
        if path.is_relative_to(attempt.resolve()) and path.is_file() and path.stat().st_size > 0:
            return row
    except (OSError, TypeError, KeyError, ValueError):
        pass
    return None


def episode_lines(stream, stop):
    if stop is None:
        yield from stream
        return
    pending = b""
    while not stop.is_set():
        if not select.select([stream], [], [], 0.25)[0]:
            continue
        chunk = os.read(stream.fileno(), 65536)
        if not chunk:
            if pending:
                yield pending
            return
        *lines, pending = (pending + chunk).split(b"\n")
        for line in lines:
            yield line + b"\n"


def update_episode(root, manifest, lock, episode, **values):
    with lock:
        episode.update(values)
        save_manifest(root, manifest)


def allocate_attempt(root, episode):
    attempts = root / "episodes" / episode["id"]
    attempts.mkdir(parents=True, exist_ok=True)
    indices = [int(match[1]) for path in attempts.iterdir()
               if path.is_dir() and (match := re.fullmatch(r"attempt-(\d+)", path.name))]
    index = max(indices, default=0) + 1
    while True:
        attempt = attempts / f"attempt-{index:03d}"
        try:
            attempt.mkdir()
        except FileExistsError:
            index += 1
        else:
            break
    (attempt / "events").mkdir()
    return attempt


def queue_preview(root, episode, settings):
    attempt = allocate_attempt(root, episode)
    preview = PreviewAttempt.open(attempt, root.name, episode["id"], seed=episode["seed"],
                                  task=settings.get("task", "cube-lift"), profile=episode["tier"], model=MODEL)
    return attempt, preview


def run_episode(sim, root, manifest, episode, model_port, vdm_port, token, gpu, *, vdm_model, source_provenance,
                reuse_verified_vision, manifest_lock, wait_for_gpu=False, stop=None, record_dashboard=True,
                queued=None, dashboard_port=DASHBOARD_PORT, legacy_dashboard=False):
    settings = manifest["settings"]
    if queued is None and record_dashboard:
        queued = queue_preview(root, episode, settings)
    attempt, preview = queued or (None, None)
    if stop is not None and stop.is_set():
        if preview is not None:
            preview.finish("cancelled", reason="cancelled")
        return ()

    old = episode.get("active_attempt")
    if old:
        remote_old = PurePosixPath(manifest["remote_root"]) / old
        try:
            download(sim, remote_old, root / old)
        except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
            if preview is not None:
                state, reason = ("unknown", "connection_lost") if transport_lost(
                    getattr(error, "returncode", None)
                ) else ("error", "previous_download_failed")
                preview.finish(state, reason=reason)
            raise
        if completed(root / old):
            update_episode(root, manifest, manifest_lock, episode, state="complete")
            if preview is not None:
                preview.finish("interrupted", reason="previous_result_recovered")
            return ()

    attempt = attempt or allocate_attempt(root, episode)
    save_bytes(attempt / "source_provenance.json", (json.dumps(source_provenance, indent=2) + "\n").encode())
    relative = attempt.relative_to(root).as_posix()
    update_episode(root, manifest, manifest_lock, episode, state="running", active_attempt=relative)
    remote = PurePosixPath(manifest["remote_root"]) / relative
    entry = PurePosixPath(settings["repo"]) / "capx" / "cli" / "tron2_episode.py"
    command = [
        settings["python"], entry, "--attempt", remote, "--repo", settings["repo"], "--vendor", settings["vendor"],
        "--runtime", settings["runtime"], "--python", settings["python"], "--sdk", settings["sdk"],
        "--fixture", settings["fixture"], "--variant", episode["variant"], "--tier", episode["tier"],
        "--seed", episode["seed"], "--blocks", settings["blocks"], "--jitter", settings["jitter"],
        "--model", MODEL, "--model-port", model_port, "--vdm-port", vdm_port, "--gpu", gpu,
        "--task", settings.get("task", "cube-lift"),
    ]
    if record_dashboard:
        command.append("--web-ui-forward-only")
        if preview is not None:
            command.extend(["--web-ui-attempt-id", preview.recorder.ids["attemptId"]])
    if episode["tier"] == "M3":
        command.extend(["--vdm-model", vdm_model])
    if reuse_verified_vision:
        command.append("--reuse-verified-vision")
    if wait_for_gpu:
        command.append("--wait-for-gpu")
    url = episode_url(dashboard_port, root, episode, attempt=attempt, legacy=legacy_dashboard)
    print(f"{episode['id']} · {attempt.name} · {url}", flush=True)
    try:
        process = subprocess.Popen(sim.command(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   start_new_session=True)
    except (OSError, ValueError, subprocess.SubprocessError):
        update_episode(root, manifest, manifest_lock, episode, state="error")
        if preview is not None:
            preview.finish("error", reason="launch_failed")
        raise
    prefix = f"[{episode['id']}] " if stop is not None else ""
    interrupted = False
    count = 0

    def consume(line, *, print_output=False, tools_only=False):
        nonlocal count
        if line.startswith(WIRE_PREFIX) and record_dashboard:
            if not receive_attachment(attempt, line):
                print("Could not receive a Web UI tool image.", file=sys.stderr, flush=True)
        elif line.startswith(EVENT_PREFIX):
            try:
                event = json.loads(line[len(EVENT_PREFIX):])
                if not tools_only or (
                    isinstance(event, dict) and event.get("type") == "observation" and event.get("kind") == "tool.step"
                ):
                    count = record_event(attempt, count, event, prefix,
                                         recorder=preview.recorder if preview is not None else None)
            except (OSError, KeyError, TypeError, ValueError):
                if not record_dashboard:
                    raise
                print("Could not capture Web UI event.", file=sys.stderr, flush=True)
        elif line.startswith(STATE_PREFIX) and record_dashboard and not tools_only:
            state = line[len(STATE_PREFIX):].strip()
            if preview is not None and state in {"running", "finishing"}:
                preview.transition(state)
        elif print_output:
            print(prefix + line, end="", flush=True)

    try:
        if episode["tier"] == "M3" and token:
            process.stdin.write((token + "\n").encode())
            process.stdin.flush()
        for raw in episode_lines(process.stdout, stop):
            consume(raw.decode("utf-8", errors="replace"), print_output=True)
        interrupted = stop is not None and stop.is_set()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        # EOF tells the remote supervisor to stop its owned namespace and flush status.
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        process.stdin = None
        try:
            remaining, _ = process.communicate(timeout=12)
            if not interrupted or preview is not None:
                for line in remaining.decode("utf-8", errors="replace").splitlines():
                    consume(line, tools_only=interrupted)
        except subprocess.TimeoutExpired:
            stop_local(process)
        finally:
            if preview is not None and (interrupted or not transport_lost(process.returncode)):
                preview.transition("finishing")
            update_episode(root, manifest, manifest_lock, episode, state="interrupted" if interrupted else "error")
            try:
                download(sim, remote, attempt)
            except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
                if preview is not None:
                    if interrupted:
                        preview.finish("interrupted", reason="cancelled")
                    elif transport_lost(process.returncode) or transport_lost(getattr(error, "returncode", None)):
                        preview.finish("unknown", reason="connection_lost")
                    else:
                        preview.finish("error", reason="download_failed")
                raise
            if preview is not None:
                preview.recorder.recover_tool_steps(attempt / "dashboard-events.log")
            result = completed(attempt)
            if result:
                update_episode(root, manifest, manifest_lock, episode, state="complete")
            if preview is not None:
                finish_preview(preview, result, interrupted=interrupted, ssh_code=process.returncode)
    if interrupted and stop is None:
        raise KeyboardInterrupt
    try:
        return tuple(read_json(attempt / "evaluation" / "results.json")["verified_vision_endpoints"])
    except (OSError, TypeError, KeyError, ValueError):
        return ()


def transport_lost(ssh_code):
    return type(ssh_code) is int and (ssh_code == 255 or ssh_code < 0)


def finish_preview(preview, result, *, interrupted, ssh_code):
    if result is not None:
        preview.finish("complete", result)
        return
    try:
        status = read_json(preview.path / "launch_status.json")
    except (OSError, ValueError):
        status = {}
    if not isinstance(status, dict):
        status = {}
    reason = status.get("reason")
    if not isinstance(reason, str):
        reason = None
    if interrupted:
        preview.finish("interrupted", reason="cancelled")
    elif status.get("interrupted") is True:
        preview.finish("interrupted", reason=reason if reason in {"cancelled", "connection_lost"} else None)
    elif transport_lost(ssh_code) and type(status.get("exit_code")) is not int:
        preview.finish("unknown", reason="connection_lost")
    else:
        if reason not in {"gpu_unavailable", "launch_failed", "evaluation_failed", "invalid_result"}:
            reason = "evaluation_failed" if status else "supervisor_status_missing"
        preview.finish("error", reason=reason)


def write_report(root, manifest):
    stack = manifest["settings"].get("task") == "cube-stack"
    success, metric = ("堆叠", "目标中心误差 mm") if stack else ("抬升", "最终抬升 cm")
    lines = ["# TRON2 批次结果", "", f"| Episode | 状态 | {success} | {metric} | 桌面峰值 N | 录像 |",
             "| --- | --- | --- | ---: | ---: | --- |"]
    for episode in manifest["episodes"]:
        active = episode.get("active_attempt")
        row = completed(root / active) if active and episode["state"] == "complete" else None
        if row:
            video = f"{active}/evaluation/{row['video']}"
            ok = row.get("cube_placed", row["task_completed"]) if stack else row["task_completed"]
            value = row.get("placement_error_mm" if stack else "final_lift_cm")
            formatted = "—" if value is None else f"{value:.2f}"
            lines.append(f"| {episode['id']} | complete | {'是' if ok else '否'} | {formatted} | {row['table_peak_normal_n']:.2f} | [录像]({video}) |")
        else:
            lines.append(f"| {episode['id']} | {episode['state']} | — | — | — | — |")
    save_bytes(root / "recordings.md", ("\n".join(lines) + "\n").encode())


def apply_site_config(parser, args):
    if args.site_config is None:
        return
    converters = dict.fromkeys((*SIM_PATHS, "a800_base"), PurePosixPath)
    converters.update(sim_host=str, a800_host=str, runs_dir=Path)
    try:
        with args.site_config.expanduser().open("rb") as source:
            config = tomllib.load(source)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for key, value in config.items():
        if key not in converters or not isinstance(value, str) or not value.strip():
            parser.error(f"Invalid site setting {key!r}. See configs/tron2.example.toml.")
        if getattr(args, key) is None:
            setattr(args, key, converters[key](value))


def simulation_settings(parser, paths, saved=None):
    settings = {**(saved or {}), **paths}
    if "repo" in settings:
        settings.setdefault("python", str(PurePosixPath(settings["repo"]) / ".venv" / "bin" / "python"))
    if "runs" in settings:
        settings.setdefault("runtime", settings["runs"])
    missing = [
        f"--{name.replace('_', '-')}" for name, key in SIM_PATHS.items()
        if not isinstance(settings.get(key), str) or not PurePosixPath(settings[key]).is_absolute()
    ]
    if missing:
        parser.error(f"Set absolute simulation-host paths via --site-config or: {', '.join(missing)}")
    if PurePosixPath(settings["runs"]).is_relative_to(settings["repo"]):
        parser.error("--sim-runs must be outside the simulation repository.")
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    identifier = parser.add_mutually_exclusive_group()
    identifier.add_argument("--run-id")
    identifier.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS,
                        help="M1, M2 and M3 are shorthand for their v2 conditions.")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--max-code-blocks", type=int)
    parser.add_argument("--task", choices=TASKS, help="Evaluation task for a new run. Defaults to cube-lift.")
    parser.add_argument("--vdm-backend", choices=("codex", "qwen"),
                        help="M3 visual differencing backend for a new run. Defaults to codex.")
    simulation_gpus = parser.add_mutually_exclusive_group()
    simulation_gpus.add_argument("--workers", type=int, metavar="N",
                                 help="Run up to N episodes on automatically selected idle 4090w GPUs. Defaults to 1.")
    simulation_gpus.add_argument("--sim-gpu", help="Run serially on this GPU or auto-select one.")
    simulation_gpus.add_argument("--sim-gpus", nargs=2, type=int, metavar=("GPU1", "GPU2"),
                                 help="Run up to two episodes concurrently on these distinct 4090w GPUs.")
    parser.add_argument("--a800-gpu", default="auto")
    a800_service = parser.add_mutually_exclusive_group()
    a800_service.add_argument("--a800-port", type=int,
                              help="Attach to a running A800 loopback endpoint instead of starting one.")
    a800_service.add_argument("--a800-max-model-len", type=int, metavar="TOKENS",
                              help="Context limit for a new A800 service. Defaults to 65536 tokens.")
    parser.add_argument("--no-dashboard-recording", action="store_false", dest="record_dashboard",
                        help="Omit structured dashboard events and tool attachments for this invocation.")
    parser.add_argument("--legacy-dashboard", action="store_true",
                        help="Use the legacy dashboard interface while continuing to record attempts.")
    parser.add_argument("--dashboard-port", type=int, default=DASHBOARD_PORT,
                        help=f"Local dashboard port (default {DASHBOARD_PORT}).")
    parser.add_argument("--site-config", type=Path, help="TOML machine settings. See configs/tron2.example.toml.")
    parser.add_argument("--runs-dir", type=Path, help="Local TRON2 result directory.")
    parser.add_argument("--sim-host", help="Simulation host SSH alias. Defaults to 4090w.")
    parser.add_argument("--a800-host", help="Inference host SSH alias. Defaults to A800.")
    parser.add_argument("--sim-repo", type=PurePosixPath, help="Repository on the simulation host.")
    parser.add_argument("--sim-python", type=PurePosixPath, help="Simulation Python. Defaults to the checkout's .venv.")
    parser.add_argument("--sim-controller", type=PurePosixPath, help="LimX controller pack on the simulation host.")
    parser.add_argument("--sim-sdk", type=PurePosixPath, help="LimX SDK on the simulation host.")
    parser.add_argument("--sim-fixture", type=PurePosixPath, help="Isolated /opt fixture on the simulation host.")
    parser.add_argument("--sim-runs", type=PurePosixPath, help="Remote experiment output outside the repository.")
    parser.add_argument("--sim-runtime", type=PurePosixPath, help="Shared GPU lease directory. Defaults to --sim-runs.")
    parser.add_argument("--a800-base", type=PurePosixPath,
                        help="Inference host workspace path (or CAPX_A800_BASE). Defaults to its home directory.")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    apply_site_config(parser, args)
    if args.a800_base is None and (a800_base := os.environ.get("CAPX_A800_BASE")):
        args.a800_base = PurePosixPath(a800_base)
    budgets = args.max_code_blocks if args.max_code_blocks is not None else 4
    seeds = args.seeds if args.seeds is not None else [4]
    if budgets < 1 or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("Use positive code block budgets and distinct nonnegative seeds.")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers requires a positive number of parallel episodes.")
    if args.a800_max_model_len is not None and args.a800_max_model_len < 1:
        parser.error("--a800-max-model-len requires a positive token count.")
    if args.resume and any(value is not None for value in (
        args.conditions, args.seeds, args.max_code_blocks, args.task, args.vdm_backend,
    )):
        parser.error("A resumed run uses its saved task, conditions, seeds, code budget, and VDM backend.")
    for value in (args.sim_gpu, args.a800_gpu):
        if value not in (None, "auto") and not value.isdecimal():
            parser.error("GPU values must be auto or a nonnegative integer.")
    if args.sim_gpus is not None and (min(args.sim_gpus) < 0 or len(set(args.sim_gpus)) != 2):
        parser.error("--sim-gpus requires two distinct nonnegative GPU indices.")
    for port in (args.dashboard_port, args.a800_port):
        if port is not None and not 1 <= port <= 65535:
            parser.error("Ports must be between 1 and 65535.")
    for host in (args.sim_host, args.a800_host):
        if host is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", host):
            parser.error("Hosts must be SSH aliases or user@host.")
    if args.a800_base is not None and not args.a800_base.is_absolute():
        parser.error("--a800-base must be an absolute path on the inference host.")
    paths = {key: str(value) for name, key in SIM_PATHS.items() if (value := getattr(args, name)) is not None}
    identifier = args.resume or args.run_id or (datetime.now().strftime("tron2_%Y%m%d_%H%M%S_") + secrets.token_hex(3))
    if not RUN_ID.fullmatch(identifier):
        parser.error("Use a run ID containing letters, numbers, dashes or underscores.")
    runs_dir = (args.runs_dir or (experiments_root() / "tron2_dashboard_runs")).expanduser().resolve()
    if runs_dir.is_relative_to(REPO_ROOT):
        parser.error("--runs-dir must be outside the repository.")
    root = runs_dir / identifier
    if not args.resume:
        settings = simulation_settings(parser, paths)
        root.mkdir(mode=0o700, parents=True)
        manifest = {"run_id": identifier, "settings": {
            **settings, "blocks": budgets, "jitter": 0.02,
            "sim_host": args.sim_host or "4090w", "a800_host": args.a800_host or "A800",
            "a800_base": str(args.a800_base) if args.a800_base is not None else None,
            "task": args.task or "cube-lift", "vdm_backend": args.vdm_backend or "codex",
            "workers": args.workers, "sim_gpu": args.sim_gpu, "sim_gpus": args.sim_gpus,
        }, "episodes": []}
        conditions = (f"v2:{condition}" if condition in TIERS else condition
                      for condition in args.conditions or ["v1:M3"])
        for condition in dict.fromkeys(conditions):
            variant, tier = condition.split(":")
            for seed in seeds:
                manifest["episodes"].append({
                    "id": f"{variant}-{tier}-seed-{seed:03d}", "tier": tier, "variant": variant,
                    "seed": seed, "state": "pending", "active_attempt": None,
                })
        save_manifest(root, manifest)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Run {identifier} is already active.") from error
        manifest = read_json(root / "manifest.json")
        if args.resume:
            manifest["settings"] = simulation_settings(parser, paths, manifest["settings"])
            for key in ("sim_host", "a800_host", "a800_base"):
                if (value := getattr(args, key)) is not None:
                    manifest["settings"][key] = str(value)
        if args.a800_base is None and (saved_base := manifest["settings"].get("a800_base")):
            args.a800_base = PurePosixPath(saved_base)
        if args.workers is None and args.sim_gpu is None and args.sim_gpus is None:
            settings = manifest["settings"]
            args.workers = settings.get("workers")
            args.sim_gpu = settings.get("sim_gpu")
            args.sim_gpus = settings.get("sim_gpus")
        args.sim_gpu = args.sim_gpu or "auto"
        run(root, manifest, args)
    return int(any(episode["state"] != "complete" for episode in manifest["episodes"]))


def run_parallel(pending, gpus, launch, report):
    queue = iter(pending)
    stop = Event()
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        active = {}

        def launch_next(gpu):
            episode = next(queue, None)
            if episode is not None:
                future = pool.submit(launch, episode, gpu, stop)
                active[future] = (episode, gpu)

        try:
            for gpu in gpus:
                launch_next(gpu)
            while active:
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    episode, gpu = active.pop(future)
                    future.result()
                    report(episode)
                    launch_next(gpu)
        except BaseException:
            stop.set()
            raise


def run(root, manifest, args):
    episodes = manifest["episodes"]
    pending = []
    for episode in episodes:
        if episode.get("active_attempt") and completed(root / episode["active_attempt"]):
            episode["state"] = "complete"
        else:
            pending.append(episode)
    save_manifest(root, manifest)
    seen = pending[0] if pending else episodes[0]
    queued = {}
    failure_stage = "dashboard_start_failed"
    try:
        if args.record_dashboard:
            for episode in pending:
                queued[episode["id"]] = queue_preview(root, episode, manifest["settings"])
        dashboard(root, args.dashboard_port, legacy=args.legacy_dashboard)
        first_attempt = queued[seen["id"]][0] if seen["id"] in queued else None
        url = episode_url(args.dashboard_port, root, seen, attempt=first_attempt, legacy=args.legacy_dashboard)
        print(f"Run {root.name}\nDashboard {url}", flush=True)
        for episode in pending[1:]:
            if episode["id"] in queued:
                attempt = queued[episode["id"]][0]
                url = episode_url(args.dashboard_port, root, episode, attempt=attempt, legacy=args.legacy_dashboard)
                print(f"  Queued {episode['id']} · {url}", flush=True)
        if not pending:
            print("All episodes have archived results and videos. No remote work started.", flush=True)
            return
        workers = args.workers or 1
        parallel_gpus = args.sim_gpus or (["auto"] * min(workers, len(pending)) if workers > 1 else [])
        tiers = {row["tier"] for row in pending}
        vdm_backend = manifest["settings"].get("vdm_backend", "codex")
        qwen_vdm = vdm_backend == "qwen"
        vdm_model = MODEL if qwen_vdm else VDM_MODEL
        shared_vision_tiers = {"M2", "M3"} if qwen_vdm else {"M2"}
        image_limit = 4
        failure_stage = "simulation_setup_failed"
        cli = find_vdm_cli() if "M3" in tiers and not qwen_vdm else None
        with ExitStack() as stack:
            control = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="capx-tron2-", dir="/tmp")))
            sim = stack.enter_context(SSH(manifest["settings"]["sim_host"], control / "sim"))
            source_provenance = prepare_remote_run(sim, root, manifest)
            vdm_port, token = open_vdm(stack, sim, root, cli) if cli else (0, None)
            failure_stage = "model_start_failed"
            a800 = stack.enter_context(SSH(manifest["settings"]["a800_host"], control / "a800"))
            model_port, shared_vdm_port = open_model(
                stack, sim, a800, args, root, image_limit=image_limit, with_vdm=qwen_vdm and "M3" in tiers,
            )
            if shared_vdm_port:
                vdm_port = shared_vdm_port
            vision_endpoints = {
                "M2": ((model_port, MODEL), "coding"),
                "M3": ((vdm_port, vdm_model), "visual_differencing"),
            }
            verified_vision = set()
            manifest_lock = Lock()

            def launch(episode, gpu, stop=None):
                endpoint, _ = vision_endpoints.get(episode["tier"], (None, None))
                return run_episode(sim, root, manifest, episode, model_port, vdm_port, token, gpu,
                                   vdm_model=vdm_model, source_provenance=source_provenance,
                                   reuse_verified_vision=endpoint in verified_vision,
                                   manifest_lock=manifest_lock, wait_for_gpu=args.workers is not None, stop=stop,
                                   record_dashboard=args.record_dashboard, queued=queued.get(episode["id"]),
                                   dashboard_port=args.dashboard_port, legacy_dashboard=args.legacy_dashboard)

            def report(episode):
                with manifest_lock:
                    write_report(root, manifest)
                url = episode_url(args.dashboard_port, root, episode, legacy=args.legacy_dashboard)
                print(f"  {episode['state']} · {url}", flush=True)

            failure_stage = "vision_preflight_failed"
            preflight_tiers = tiers if parallel_gpus else tiers & shared_vision_tiers
            for tier, (endpoint, _) in vision_endpoints.items():
                if tier in preflight_tiers:
                    verify_vision(sim, manifest, endpoint, token if tier == "M3" else None,
                                  image_count=image_limit if tier in shared_vision_tiers else 1)
                    verified_vision.add(endpoint)
            failure_stage = "batch_run_failed"
            if parallel_gpus:
                run_parallel(pending, parallel_gpus, launch, report)
            else:
                for episode in pending:
                    endpoint, role = vision_endpoints.get(episode["tier"], (None, None))
                    if role in launch(episode, args.sim_gpu):
                        verified_vision.add(endpoint)
                    report(episode)
    except BaseException as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        for _, preview in queued.values():
            if preview is not None:
                if interrupted:
                    state = "cancelled" if preview.recorder.meta["state"] == "queued" else "interrupted"
                    preview.finish(state, reason="cancelled")
                else:
                    preview.finish("error", reason=failure_stage)
        raise
    finally:
        write_report(root, manifest)
        print(f"Results {root / 'recordings.md'}", flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Run again with --resume and the same run ID.", file=sys.stderr)
        raise SystemExit(130)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
