"""Run a recorded model trial paired with the isolated Route 2 launcher."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import select
import socket
import socketserver
import threading
import time
import traceback
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import urlsplit


_VISUAL_CONFIG = "tron2_cube_lift_visual_cgn_multiturn.yaml"
_CGN_PROFILES = {
    "S1": "tron2_cube_lift_privileged.yaml",
    "S2": "tron2_cube_lift_visual_cgn_only.yaml",
    "S3": "tron2_cube_lift_visual_reduced.yaml",
    "S4": "tron2_cube_lift_visual_reduced_exampleless.yaml",
    "M1": _VISUAL_CONFIG,
    "M2": _VISUAL_CONFIG,
    "M3": _VISUAL_CONFIG,
    "M4": "tron2_cube_lift_visual_reduced_multiturn.yaml",
}
_RGBD_TIERS = ("M1", "M2", "M3")
_RGBD_PROFILES = {
    "cube-lift": "tron2_cube_lift_rgbd.yaml",
    "cube-stack": "tron2_cube_stack_rgbd.yaml",
}
_VDM_TIERS = ("M3", "M4")
_CGN_REPLAY_TIERS = ("S2", "M1", "M2", "M3")
_CODER_MODEL = "checkpoints/Qwen2.5-Coder-7B-Instruct"


class _RelayHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        # Keep both HTTP halves intact, including chunked responses and
        # half-closed clients. Neither side interprets nor logs request data.
        try:
            with self.server.connect_upstream() as upstream:
                timeout = self.server.io_timeout
                upstream.settimeout(timeout)
                self.request.settimeout(timeout)
                peers = {self.request: upstream, upstream: self.request}
                while peers:
                    readable, _, _ = select.select(tuple(peers), (), (), timeout)
                    if not readable:
                        break
                    for source in readable:
                        destination = peers[source]
                        data = source.recv(65536)
                        if data:
                            destination.sendall(data)
                        else:
                            destination.shutdown(socket.SHUT_WR)
                            del peers[source]
        except OSError:
            return


class _HostModelRelay(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: Path, port: int, io_timeout: int) -> None:
        self.port = port
        self.io_timeout = io_timeout
        super().__init__(str(path), _RelayHandler)

    def connect_upstream(self) -> socket.socket:
        return socket.create_connection(("127.0.0.1", self.port), timeout=5)


class _IsolatedModelRelay(socketserver.ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, path: Path, io_timeout: int) -> None:
        self.path = path
        self.io_timeout = io_timeout
        super().__init__(("127.0.0.1", 0), _RelayHandler)

    def connect_upstream(self) -> socket.socket:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.settimeout(5)
            client.connect(str(self.path))
        except BaseException:
            client.close()
            raise
        return client


def _model_endpoint(url: str) -> tuple[int, str]:
    address = urlsplit(url)
    if (address.scheme != "http" or address.hostname != "127.0.0.1"
            or address.username or address.password or address.query or address.fragment
            or not address.path):
        raise ValueError("Model endpoints must be host loopback URLs, e.g. http://127.0.0.1:18089/v1/chat/completions")
    return address.port or 80, address.path


@contextmanager
def _relayed_endpoint(socket_path: Path, host_url: str, io_timeout: int):
    _, path = _model_endpoint(host_url)
    with _IsolatedModelRelay(socket_path, io_timeout) as relay:
        listener = threading.Thread(target=relay.serve_forever, daemon=True)
        listener.start()
        try:
            yield f"http://127.0.0.1:{relay.server_address[1]}{path}"
        finally:
            relay.shutdown()
            listener.join()


def _check_vision_endpoint(
    model: str, url: str, api_key: str | None, declared_vlm: bool, *, reuse_verified: bool = False,
    image_count: int = 1, post=None,
) -> None:
    """Verify inline RGB and the requested attachment count before vision feedback."""
    from capx.llm import VLM_MODELS

    if model not in VLM_MODELS and not declared_vlm:
        raise ValueError(f"Declare the vision-capable endpoint for {model!r} with --model-is-vlm or --vdm-model-is-vlm")
    if not 1 <= image_count <= 4:
        raise ValueError("The vision probe supports one to four images")
    if not reuse_verified:
        import requests
        from PIL import Image

        colors = ((0, 210, 0), (210, 0, 0), (0, 0, 210), (210, 210, 0))
        size = (112, 112) if image_count == 1 else (640, 480)
        question = (
            "What color fills this image? Answer using one English color word."
            if image_count == 1 else
            "What color fills the first image? Answer using one English color word."
        )
        content = [{"type": "text", "text": question}]
        for color in colors[:image_count]:
            with io.BytesIO() as image:
                Image.new("RGB", size, color=color).save(image, format="PNG")
                image_url = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": image_url}})
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        payload = {"model": model, "temperature": 0, "max_tokens": 512, "messages": [
            {"role": "user", "content": content},
        ]}
        if image_count > 1:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        request = post or requests.post
        for _ in range(2):
            response = request(url, headers=headers, timeout=200, json=payload)
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                raise ValueError(
                    f"Vision endpoint for {model!r} rejected the {image_count}-image probe "
                    f"(HTTP {response.status_code}): {response.text[:400]}"
                ) from exc
            try:
                answer = response.json()["choices"][0]["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"Invalid RGB probe response for {model!r}") from exc
            if isinstance(answer, str) and re.search(r"\bgreen\b", answer, re.IGNORECASE):
                break
        else:
            raise ValueError(f"Vision endpoint for {model!r} did not identify the RGB probe image. Last answer {str(answer)[:120]!r}")
    if model not in VLM_MODELS:
        VLM_MODELS.append(model)


def _wait_for_controller(env, startup_dir: Path) -> None:
    low = env.low_level_env
    low.start_motor_loop()
    (startup_dir / "motor.ready").touch()
    deadline = time.monotonic() + 75
    while not (startup_dir / "controller.ready").is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("The isolated TRON2 controller did not signal ready")
        low._check_physics()
        time.sleep(0.05)


def _run_recorded_trial(env, trial, seed, launch, config, multi_turn_prompt, output):
    from imageio_ffmpeg import count_frames_and_secs

    from capx.harness.runner import _run_single_trial_with_timeout
    from capx.utils.video_utils import _write_video

    output.mkdir()
    env.enable_video_capture(False, clear=True)
    summary = None
    error = None
    try:
        summary = _run_single_trial_with_timeout(
            env, seed, launch, {**config, "output_dir": str(output), "record_turn_metrics": True},
            multi_turn_prompt,
        )
    except Exception as exc:
        error = str(exc)
        traceback.print_exc()

    trial_artifacts = Path(summary.code_path).parent if summary and summary.code_path else None
    video = (trial_artifacts / "video_combined.mp4") if trial_artifacts else None
    frames = 0
    video_error = None
    try:
        if video is None or not video.is_file():
            video = None
            if env.get_video_frame_count():
                _write_video(env.get_video_frames(clear=True), str(output), suffix="partial")
                video = output / "video_partial.mp4"
        if video is not None:
            frames = count_frames_and_secs(str(video))[0]
    except (OSError, RuntimeError, ValueError) as exc:
        video_error = str(exc)
        traceback.print_exc()
    turn_metrics_path = output / "turn_metrics.jsonl"
    turns = []
    if turn_metrics_path.is_file():
        turns = [json.loads(line) for line in turn_metrics_path.read_text().splitlines()]
    return {
        "trial": trial,
        "seed": seed,
        "initial_cube_world_m": env.low_level_env._cube_init_world.tolist() if summary else None,
        "sandbox_rc": summary.sandbox_rc if summary else None,
        "code_blocks": summary.num_code_blocks if summary else 0,
        "code_blocks_in_final_plan": summary.num_code_blocks if summary else 0,
        "executed_code_blocks": len(turns),
        "turns": turns,
        "regenerations": summary.num_regenerations if summary else 0,
        "model_finishes": summary.num_finishes if summary else 0,
        "reward": summary.reward if summary else None,
        "task_completed": summary.task_completed if summary else False,
        "video": str(video.relative_to(output.parent)) if video else None,
        "video_frames": frames,
        "video_error": video_error,
        "trial_artifacts": str(trial_artifacts.relative_to(output.parent)) if trial_artifacts else None,
        "error": error,
    }


def _evaluate(
    cli: argparse.Namespace, model_url: str, vdm_url: str | None, resources: ExitStack,
) -> int:
    from capx.envs.configs.instantiate import instantiate
    from capx.envs.launch import LaunchArgs
    from capx.harness.runner import _start_api_servers, _stop_api_servers
    from capx.harness.settings import CameraLabels, TrialOptions
    from capx.harness.telemetry import observe_model_request, observe_phase
    from capx.integrations.tron2.left_motion import get_left_motion_backend
    from capx.llm.client import ModelRequestOptions, is_openrouter_model
    from capx.utils.launch_utils import _load_config

    use_rgbd = cli.perception == "rgbd"
    profile_name = _RGBD_PROFILES[cli.task] if use_rgbd else _CGN_PROFILES[cli.tier]
    profile = f"env_configs/tron2/{profile_name}"
    coding_api_key = os.getenv("TRON2_MODEL_API_KEY")
    vdm_model = (cli.vdm_model or cli.model) if cli.tier in _VDM_TIERS else None
    vdm_api_key = os.getenv("TRON2_VDM_API_KEY")
    if vdm_api_key is None and (not cli.vdm_server_url or cli.vdm_server_url == cli.server_url):
        vdm_api_key = coding_api_key
    visual_feedback = cli.tier == "M2"
    if is_openrouter_model(cli.model) or (vdm_model and is_openrouter_model(vdm_model)):
        raise ValueError("Model IDs routed to the upstream OpenRouter proxy cannot use the isolated host endpoint")
    launch = LaunchArgs(
        config_path=profile, model=cli.model, server_url=model_url, api_key=coding_api_key,
        temperature=cli.temperature, max_tokens=cli.max_tokens,
        use_oracle_code=False, use_legacy_multi_turn_decision_prompt=True,
        use_visual_feedback=visual_feedback, use_img_differencing=vdm_model is not None,
        use_video_differencing=False, use_wrist_camera=use_rgbd and (visual_feedback or vdm_model is not None),
        visual_differencing_model=vdm_model,
        visual_differencing_model_server_url=vdm_url or model_url,
        visual_differencing_model_api_key=vdm_api_key,
        total_trials=cli.trials, num_workers=1, record_video=True,
    )
    env_factory, config, api_servers = _load_config(launch)
    multi_turn_prompt = env_factory["cfg"].get("multi_turn_prompt")
    if bool(multi_turn_prompt) != cli.tier.startswith("M"):
        raise ValueError(f"The {cli.tier} config has an unexpected multi-turn setting")
    privileged = env_factory["cfg"].get("privileged", False)
    if privileged != (cli.tier == "S1"):
        raise ValueError(f"The {cli.tier} config has an unexpected privileged-observation setting")

    post = capture_frame = observe = None
    record_tools = os.getenv("CAPX_WEB_V1") == "1"
    if cli.dashboard_events is not None:
        from capx.web.dashboard_instrumentation import trace_evaluation

        stream = resources.enter_context(cli.dashboard_events.open("a", encoding="utf-8", buffering=1))
        post, capture_frame, observe = resources.enter_context(trace_evaluation(
            model_url, vdm_url, vdm_model, (coding_api_key, vdm_api_key), stream, stream_qwen=use_rgbd,
            attachment_root=cli.dashboard_events.parent if record_tools else None,
            structured_rounds=record_tools,
        ))

    cameras = console_feedback = None
    coding_request = visual_request = ModelRequestOptions(timeout_seconds=cli.request_timeout, post=post)
    if use_rgbd:
        from capx.integrations.tron2.model_feedback import compact_servoj_feedback

        env_factory["prompt_variant"] = cli.prompt_variant
        cameras = CameraLabels(
            robot="TRON2", main="chest camera", main_id="chest_d435",
            wrist="left wrist camera", wrist_id="wrist_left",
        )
        console_feedback = compact_servoj_feedback
        thinking = cli.thinking_mode == "thinking_on"
        coding_payload = {"chat_template_kwargs": {"enable_thinking": thinking}}
        if thinking:
            coding_payload.update(reasoning_effort="medium", thinking_token_budget=4096)
        coding_request = ModelRequestOptions(
            timeout_seconds=cli.request_timeout, payload_overrides=coding_payload, log_usage=True,
            detect_truncation=True, post=post,
        )
        if vdm_model == cli.model and vdm_url is None:
            visual_request = coding_request
        else:
            visual_payload = {"chat_template_kwargs": {"enable_thinking": False}} if vdm_model == cli.model else None
            visual_request = ModelRequestOptions(
                timeout_seconds=cli.request_timeout, payload_overrides=visual_payload, log_usage=True, post=post,
            )
    options = TrialOptions(
        timeout_seconds=cli.trial_timeout, max_code_blocks=cli.max_code_blocks or 11,
        coding_request=coding_request, visual_request=visual_request, cameras=cameras,
        console_feedback=console_feedback,
        observer=observe if record_tools else None,
    )
    config["trial_options"] = options
    cli.output_dir.mkdir()
    os.environ.pop("CAPX_TRON2_CGN_RANK", None)
    os.environ.pop("CAPX_TRON2_CGN_JAW_BRANCH", None)
    os.environ.pop("CAPX_TRON2_CGN_CANDIDATES", None)
    if cli.candidate_file is not None:
        os.environ["CAPX_TRON2_CGN_CANDIDATES"] = str(cli.candidate_file)

    results = []
    report = {
        "tier": cli.tier,
        "model": cli.model,
        "model_server_url": cli.server_url,
        "visual_differencing_model": launch.visual_differencing_model,
        "visual_differencing_server_url": (cli.vdm_server_url or cli.server_url) if vdm_model else None,
        "profile": profile,
        "apis": env_factory["cfg"].get("apis", []),
        "privileged": privileged,
        "multi_turn": bool(multi_turn_prompt),
        "use_visual_feedback": config["use_visual_feedback"],
        "use_img_differencing": config["use_img_differencing"],
        "use_video_differencing": config["use_video_differencing"],
        "record_video": config["record_video"],
        "left_motion_backend": get_left_motion_backend(),
        "first_seed": cli.first_seed,
        "cube_xy_jitter_m": cli.cube_xy_jitter_m,
        "temperature": launch.temperature,
        "max_tokens": launch.max_tokens,
        "max_code_blocks": options.max_code_blocks,
        "perception": cli.perception,
        "task": cli.task,
        "candidate_file": str(cli.candidate_file) if cli.candidate_file else None,
        "verified_vision_endpoints": [],
        "vision_probe_reused": cli.reuse_verified_vision,
        "trials": results,
    }

    def save_report() -> str:
        text = json.dumps(report, indent=2)
        temporary = cli.output_dir / "results.tmp"
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(cli.output_dir / "results.json")
        return text

    save_report()
    server_procs = _start_api_servers(api_servers)
    env = None
    try:
        env = instantiate(env_factory)
        env.low_level_env.cube_xy_jitter_m = cli.cube_xy_jitter_m
        env.low_level_env.on_frame = capture_frame
        _wait_for_controller(env, cli.route2_startup_dir)
        try:
            if visual_feedback:
                with observe_phase(None, "preflight"), observe_model_request("vision_probe", role="coding"):
                    _check_vision_endpoint(launch.model, launch.server_url, coding_api_key, cli.model_is_vlm,
                                           reuse_verified=cli.reuse_verified_vision, post=post)
                report["verified_vision_endpoints"].append("coding")
            if vdm_model:
                with observe_phase(None, "preflight"), observe_model_request("vision_probe", role="visual_differencing"):
                    _check_vision_endpoint(vdm_model, launch.visual_differencing_model_server_url, vdm_api_key,
                                           cli.vdm_model_is_vlm or (vdm_model == cli.model and cli.model_is_vlm),
                                           reuse_verified=cli.reuse_verified_vision, post=post)
                report["verified_vision_endpoints"].append("visual_differencing")
        except Exception as exc:
            report["vision_probe_error"] = str(exc)
            save_report()
            raise
        save_report()
        for trial in range(1, cli.trials + 1):
            seed = cli.first_seed + trial - 1
            output = cli.output_dir / f"episode_{trial:02d}"
            if use_rgbd:
                from capx.integrations.tron2.trial_telemetry import record_trial

                result = record_trial(
                    _run_recorded_trial, env, trial, seed, launch, config, multi_turn_prompt, output,
                    task=cli.task, variant=cli.prompt_variant,
                )
            else:
                result = _run_recorded_trial(env, trial, seed, launch, config, multi_turn_prompt, output)
            results.append(result)
            print(save_report(), flush=True)
    finally:
        try:
            if env is not None:
                env.low_level_env.close()
        finally:
            _stop_api_servers(server_procs)
    return int(any(row["error"] or not row["video_frames"] for row in results))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve-relay", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--relay-socket", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--vdm-relay-socket", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--tier", choices=tuple(_CGN_PROFILES))
    parser.add_argument("--perception", choices=("cgn", "rgbd"), default="cgn")
    parser.add_argument("--task", choices=tuple(_RGBD_PROFILES), default="cube-lift")
    parser.add_argument("--prompt-variant", choices=("v1", "v2"), default="v1")
    parser.add_argument("--thinking-mode", choices=("thinking_on", "thinking_off"), default="thinking_on")
    parser.add_argument("--request-timeout", type=int, help="Model request timeout in seconds.")
    parser.add_argument("--trial-timeout", type=int, help="Trial timeout in seconds.")
    parser.add_argument("--dashboard-events", type=Path)
    parser.add_argument("--model", default=_CODER_MODEL, help=f"Coding model. Defaults to {_CODER_MODEL}.")
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--model-is-vlm", action="store_true", help="Declare a custom served coding model as image-capable.")
    parser.add_argument("--vdm-model", help="Image differencing model for M3/M4. Defaults to --model.")
    parser.add_argument("--vdm-server-url", help="Host loopback VDM endpoint. Defaults to --server-url.")
    parser.add_argument("--vdm-model-is-vlm", action="store_true", help="Declare a custom served VDM model as image-capable.")
    parser.add_argument("--reuse-verified-vision", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--route2-startup-dir", type=Path)
    parser.add_argument("--candidate-file", type=Path, help="Replay a saved CGN batch for diagnostics.")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--first-seed", type=int, default=1, help="First episode seed. Subsequent episodes increment by one.")
    parser.add_argument("--cube-xy-jitter-m", type=float, default=0.0,
                        help="Uniform cube reset jitter in each horizontal axis, in meters.")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-code-blocks", type=int)
    parser.add_argument("--temperature", type=float, default=0)
    cli = parser.parse_args()
    use_rgbd = cli.perception == "rgbd"
    if any(value is not None and value <= 0 for value in (cli.request_timeout, cli.trial_timeout)):
        parser.error("Request and trial timeouts must be positive")
    relay_timeout = (
        220 if not use_rgbd and cli.request_timeout is None
        else (cli.request_timeout or 900) + 60
    )
    cli.request_timeout = cli.request_timeout or (900 if use_rgbd else 200)
    cli.trial_timeout = cli.trial_timeout or (6000 if use_rgbd else 1000)
    try:
        port, _ = _model_endpoint(cli.server_url)
        if cli.vdm_server_url:
            _model_endpoint(cli.vdm_server_url)
    except ValueError as exc:
        parser.error(str(exc))

    if cli.serve_relay:
        with _HostModelRelay(cli.serve_relay, port, relay_timeout) as relay:
            cli.serve_relay.chmod(0o600)
            relay.serve_forever()
        return 0

    if not all((cli.tier, cli.model, cli.output_dir, cli.route2_startup_dir, cli.relay_socket)):
        parser.error("Use scripts/run_tron2_route2.sh --tier S1–S4 or M1–M4")
    if use_rgbd and (cli.tier not in _RGBD_TIERS or cli.candidate_file):
        parser.error("The RGB-D route supports M1–M3 without a CGN candidate file")
    if not use_rgbd and (cli.task != "cube-lift" or cli.prompt_variant != "v1"):
        parser.error("Cube stack and prompt variants require the RGB-D route")
    if cli.model == _CODER_MODEL:
        if cli.tier == "M2":
            parser.error("M2 supplies raw RGB to the coding model. Set --model to a vision-capable coder.")
        if cli.tier in _VDM_TIERS and not cli.vdm_model:
            parser.error("Set --vdm-model and --vdm-server-url for image differencing with Qwen-Coder.")
    if min(cli.trials, cli.max_tokens) <= 0 or (cli.max_code_blocks is not None and cli.max_code_blocks <= 0):
        parser.error("--trials, --max-tokens and --max-code-blocks must be positive")
    if cli.candidate_file is not None and not cli.candidate_file.is_file():
        parser.error("--candidate-file must point to a saved CGN proposal batch")
    if cli.candidate_file and cli.tier not in _CGN_REPLAY_TIERS:
        parser.error("--candidate-file is supported for S2 and M1–M3")
    if cli.first_seed < 0:
        parser.error("--first-seed must be nonnegative")
    if not math.isfinite(cli.cube_xy_jitter_m) or cli.cube_xy_jitter_m < 0:
        parser.error("--cube-xy-jitter-m must be finite and nonnegative")
    if cli.tier not in _VDM_TIERS and any((cli.vdm_model, cli.vdm_server_url, cli.vdm_model_is_vlm)):
        parser.error("VDM settings are available for M3 and M4")
    if cli.vdm_server_url and not cli.vdm_relay_socket:
        parser.error("The namespace launcher must supply a relay for --vdm-server-url")
    if cli.reuse_verified_vision and cli.tier not in ("M2", *_VDM_TIERS):
        parser.error("Vision probe reuse requires a vision tier")
    with ExitStack() as stack:
        model_url = stack.enter_context(_relayed_endpoint(cli.relay_socket, cli.server_url, relay_timeout))
        vdm_url = None
        if cli.vdm_server_url and cli.vdm_server_url != cli.server_url:
            vdm_url = stack.enter_context(_relayed_endpoint(cli.vdm_relay_socket, cli.vdm_server_url, relay_timeout))
        return _evaluate(cli, model_url, vdm_url, stack)


if __name__ == "__main__":
    raise SystemExit(main())
