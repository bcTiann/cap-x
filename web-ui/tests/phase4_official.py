"""Exercise the built 8200 frontend against its real server and fixed local fixtures.

Build first with `npm --prefix web-ui run build`, then run:
    python3 web-ui/tests/phase4_official.py --output-parent /private/tmp

The model endpoint, trial server, and Viser stand-in use isolated loopback ports.
The fixture captures requests without persisting credential values. Use --chrome or
CHROME_BIN to select Chrome. This test does not start a robot or a remote model.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import mkdtemp
from threading import Event, Thread
import time
from unittest.mock import patch

import numpy as np
import uvicorn
import yaml
from fastapi.responses import JSONResponse

CHECKOUT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CHECKOUT))

from capx.web import async_trial_runner, server


class FixtureEnvironment:
    _apis = {}

    def __init__(self, factory, viser_port, release):
        self.low_level_env = self
        self.visualization_mode = factory["cfg"].get("fixture_mode", "camera")
        self.viser_port = viser_port
        self.on_frame = None
        self.steps = 0
        self.release = release

    def render(self):
        pixel = (40 + 40 * self.steps, 90, 130)
        return np.full((72, 96, 3), pixel, dtype=np.uint8)

    def reset(self):
        return {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": "Execute browser fixture."}]}]}, {}

    def step(self, code):
        self.steps += 1
        if self.on_frame:
            self.on_frame(self.render())
        if "fixture-stop" in code:
            self.release.wait(timeout=35)
        assert "fixture" in code, code
        return self.reset()[0], 0, False, False, {
            "sandbox_rc": 0, "stdout": "fixture block executed", "stderr": "", "task_completed": False,
        }


@contextmanager
def model_fixture():
    calls = []
    kinds = Counter()
    release_stream = Event()
    release_viser = Event()
    release_execution = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = request["model"]
            kinds[model] += 1
            calls.append({"path": self.path, "model": model, "temperature": request.get("temperature"),
                          "max_tokens": request.get("max_tokens"),
                          "reasoning_effort": request.get("reasoning_effort"),
                          "authorization": bool(self.headers.get("Authorization")),
                          "operator_feedback": "browser feedback accepted" in json.dumps(request.get("messages"))})
            if "manual" in model:
                parts, gate = ["```python\nprint('fixture-stop')\n```"], None
            elif "viser" in model:
                if kinds[model] == 1:
                    parts, gate = ["```python\nprint('fixture-viser')", "\n```"], release_viser
                else:
                    parts, gate = ["FINISH"], None
            elif kinds[model] == 1:
                parts, gate = ["```python\nprint('fixture-first')", "\n```"], release_stream
            elif kinds[model] == 2:
                parts, gate = ["REGENERATE\n```python\nprint('fixture-second')\n```"], None
            else:
                parts, gate = ["FINISH"], None
            self.protocol_version = "HTTP/1.1"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def send_chunk(data):
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            try:
                for index, part in enumerate(parts):
                    if index == 1 and gate is not None:
                        gate.wait(timeout=45)
                    chunk = json.dumps({"choices": [{"delta": {"content": part}}]})
                    send_chunk(f"data: {chunk}\n\n".encode())
                send_chunk(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()

        def do_GET(self):
            self.do_HEAD()
            self.wfile.write(b"<!doctype html><title>Viser fixture</title><p>Viser fixture view</p>")

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as endpoint:
        thread = Thread(target=endpoint.serve_forever)
        thread.start()
        try:
            yield endpoint.server_port, calls, release_stream, release_viser, release_execution
        finally:
            for gate in (release_stream, release_viser, release_execution):
                gate.set()
            endpoint.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome", default=os.environ.get("CHROME_BIN") or shutil.which("google-chrome")
                        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    parser.add_argument("--output-parent", type=Path)
    args = parser.parse_args()
    chrome = Path(shutil.which(args.chrome) or args.chrome).expanduser().resolve()
    if not os.access(chrome, os.X_OK):
        parser.error("Set --chrome to an executable Chrome binary.")
    from capx.web.frontend import frontend_dist

    if not (frontend_dist() / "index.html").is_file():
        parser.error("Build the frontend with npm --prefix web-ui run build.")
    output = Path(mkdtemp(prefix="capx-phase4-official.", dir=args.output_parent)).resolve()
    print(f"Official browser evidence: {output}", flush=True)

    with model_fixture() as (model_port, calls, release_stream, release_viser, release_execution):
        model_url = f"http://127.0.0.1:{model_port}/v1/chat/completions"
        startup = output / "fixture-tron2.yaml"
        viser = output / "fixture-viser.yaml"
        for path, mode in ((startup, "camera"), (viser, "viser")):
            path.write_text(yaml.safe_dump({
                "model": "fixture/viser" if mode == "viser" else "fixture/from-yaml",
                "server_url": model_url, "api_key": "fixture-backend-only-key", "temperature": 0.7,
                "execution_timeout": 19, "use_visual_feedback": True, "use_img_differencing": False,
                "env": {"cfg": {"fixture_mode": mode, "prompt": "Browser fixture",
                                "multi_turn_prompt": "{executed_code}\n{console_stdout}\n{console_stderr}"}},
            }))
        app = server.create_app(default_config_path=str(startup), cli_overrides={
            "model": "fixture/auto-cli", "temperature": 0.5, "execution_timeout": 13, "max_tokens": 91,
        })
        starts, stops = [], []

        @app.middleware("http")
        async def fixture(request, next_handler):
            path = request.url.path
            if path == "/_fixture/proof":
                return JSONResponse({"starts": starts, "stops": stops, "calls": calls})
            if path == "/_fixture/initial" and request.method == "POST":
                release_stream.set()
                return JSONResponse({"released": True})
            if path == "/_fixture/viser" and request.method == "POST":
                release_viser.set()
                return JSONResponse({"released": True})
            if path == "/api/configs":
                return JSONResponse({"configs": [str(startup), str(viser)]})
            if path == "/api/start-trial":
                starts.append(await request.json())
            elif path == "/api/stop":
                stops.append(await request.json())
                response = await next_handler(request)
                release_execution.set()
                return response
            return await next_handler(request)

        with socket.socket() as listener, patch.object(
            async_trial_runner, "instantiate", side_effect=lambda factory: FixtureEnvironment(
                factory, model_port, release_execution,
            ),
        ):
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            process = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
            thread = Thread(target=process.run, kwargs={"sockets": [listener]})
            thread.start()
            try:
                deadline = time.monotonic() + 10
                while not process.started and thread.is_alive() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not process.started:
                    raise RuntimeError("Official fixture server did not start.")
                config = output / "fixtures.json"
                config.write_text(json.dumps({
                    "baseUrl": f"http://127.0.0.1:{port}", "chromePath": str(chrome),
                    "output": str(output), "startup": str(startup), "viser": str(viser), "modelUrl": model_url,
                }))
                subprocess.run(["node", str(Path(__file__).with_suffix(".mjs")), str(config)], check=True)
            finally:
                release_execution.set()
                release_stream.set()
                release_viser.set()
                process.should_exit = True
                thread.join()


if __name__ == "__main__":
    main()
