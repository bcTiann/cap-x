"""FastAPI server for CaP-X interactive web UI."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import tyro
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from capx.llm.client import ModelRequestOptions
from capx.utils.trial_config import resolve_trial_config
from capx.web.async_trial_runner import LaunchArgsCompat, run_trial_async
from capx.web.models import (
    ConfigListResponse,
    LoadConfigRequest,
    LoadConfigResponse,
    SessionState,
    SessionStatusResponse,
    StartTrialRequest,
    StartTrialResponse,
    StopTrialRequest,
    StopTrialResponse,
)
from capx.web.session_manager import Session, SessionManager
from capx.web.session_services import SessionServices

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_app(
    *,
    default_config_path: str | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> FastAPI:
    """Create the interactive server and its session-scoped resources."""
    manager = SessionManager()
    services = SessionServices()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            try:
                await manager.shutdown()
            finally:
                await services.close()

    app = FastAPI(
        title="CaP-X Interactive Web UI",
        description="Real-time interactive interface for CaP-X robot code execution",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.default_config_path = default_config_path

    def applies_startup_overrides(config_path: str) -> bool:
        startup_path = app.state.default_config_path
        return startup_path is not None and (
            Path(config_path).expanduser().resolve() == Path(startup_path).expanduser().resolve()
        )

    async def resolve(config_path: str, edits: dict[str, Any] | None = None):
        try:
            return await asyncio.to_thread(
                resolve_trial_config,
                config_path,
                cli_overrides=cli_overrides if applies_startup_overrides(config_path) else None,
                form_edits=edits,
            )
        except FileNotFoundError:
            raise HTTPException(404, detail="Configuration file not found") from None
        except Exception:
            logger.exception("Could not resolve interactive configuration")
            raise HTTPException(400, detail="Could not load the selected configuration") from None

    def describe_session(session: Session) -> dict[str, Any]:
        settings = dict(session.settings)
        if settings:
            settings["await_user_input_each_turn"] = session.await_user_input_each_turn
        return {
            "session_id": session.session_id,
            "state": session.state,
            "config_path": session.config_path,
            "settings": settings,
            "capabilities": {
                "viser": session.visualization_mode == "viser",
                "camera": session.visualization_mode == "camera",
            },
        }

    # CORS for frontend dev server
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ========================================================================
    # REST API Endpoints
    # ========================================================================

    @app.get("/api/default-config")
    async def get_default_config():
        """Expose the startup configuration without its credentials."""
        path = app.state.default_config_path
        trial = await resolve(path) if path is not None else None
        return {
            "config_path": path,
            "default_config_path": path,
            "auto_start": path is not None,
            "settings": trial.public_settings() if trial is not None else {},
        }

    @app.get("/api/configs", response_model=ConfigListResponse)
    async def list_configs():
        """List available YAML config files from all environment directories."""
        configs_root = Path("env_configs")
        if not configs_root.exists():
            return ConfigListResponse(configs=[])

        configs = []
        for yaml_file in configs_root.rglob("*.yaml"):
            # Skip hillclimb subdirectories (internal experiment configs)
            if "hillclimb" in yaml_file.parts:
                continue
            configs.append(str(yaml_file.relative_to(".")))

        configs.sort()
        return ConfigListResponse(configs=configs)

    @app.post("/api/load-config", response_model=LoadConfigResponse)
    async def load_config(request: LoadConfigRequest):
        """Load the safe projection of the settings for the selected YAML."""
        trial = await resolve(request.config_path)
        return LoadConfigResponse(
            status="loaded",
            config_summary={
                name: trial.config[name] for name in (
                    "record_video", "output_dir", "use_visual_feedback", "use_img_differencing", "total_trials",
                )
            },
            settings=trial.public_settings(),
            task_prompt=trial.env_factory.get("cfg", {}).get("prompt", ""),
        )

    @app.post("/api/start-trial", response_model=StartTrialResponse)
    async def start_trial(request: StartTrialRequest):
        """Reserve one session and start it with the effective settings."""
        config_path = request.config_path
        if request.auto_start and not applies_startup_overrides(config_path):
            raise HTTPException(400, detail="Auto-start must use the startup configuration")

        session, claimed = await manager.claim_start(request.expected_session_id, auto_start=request.auto_start)
        if not claimed:
            return StartTrialResponse(status="recovered", **describe_session(session))

        session.config_path = config_path
        try:
            edits = request.model_dump(
                exclude={"config_path", "auto_start", "expected_session_id"}, exclude_unset=True,
            )
            nullable = {"visual_differencing_model", "visual_differencing_model_server_url"}
            edits = {name: value for name, value in edits.items() if value is not None or name in nullable}
            trial = await resolve(config_path, None if request.auto_start else edits)
            if session.cancel_event.is_set():
                return StartTrialResponse(status="stopped", **describe_session(session))

            args = trial.args
            if trial.config["output_dir"]:
                slug = args.model.replace("/", "_").replace(chr(92), "_")
                slug = slug if slug not in {".", ".."} else "model"
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_dir = Path(trial.config["output_dir"]) / slug / f"{timestamp}_{session.session_id}"
                output_dir.mkdir(parents=True, exist_ok=True)
                trial.config["output_dir"] = str(output_dir)

            session.config = trial.config
            session.env_factory = trial.env_factory
            session.api_servers = trial.api_servers or []
            session.services = services
            session.settings = trial.public_settings()
            session.await_user_input_each_turn = args.await_user_input_each_turn
            session.execution_timeout = args.execution_timeout

            endpoint_options = ModelRequestOptions(use_environment_api_key=False)
            trial_args = LaunchArgsCompat(
                model=args.model,
                server_url=args.server_url,
                api_key=args.api_key,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
                debug=args.debug,
                visual_differencing_model=args.visual_differencing_model,
                visual_differencing_model_server_url=args.visual_differencing_model_server_url,
                visual_differencing_model_api_key=args.visual_differencing_model_api_key,
                request_options=endpoint_options if "server_url" in trial.edited_endpoints else None,
                visual_differencing_request_options=(
                    endpoint_options if "visual_differencing_model_server_url" in trial.edited_endpoints else None
                ),
                use_legacy_multi_turn_decision_prompt=args.use_legacy_multi_turn_decision_prompt,
            )
            session.task = asyncio.create_task(run_trial_async(session=session, args=trial_args))
            return StartTrialResponse(status="started", **describe_session(session))
        except (HTTPException, asyncio.CancelledError):
            if not session.cancel_event.is_set():
                await manager.remove_session(session.session_id)
            raise
        except Exception:
            if not session.cancel_event.is_set():
                await manager.remove_session(session.session_id)
            logger.exception("Failed to start interactive trial")
            raise HTTPException(400, detail="Could not start the trial") from None

    @app.post("/api/stop", response_model=StopTrialResponse)
    async def stop_trial(request: StopTrialRequest):
        """Stop a running trial."""
        success = await manager.stop_session(request.session_id)

        if not success:
            raise HTTPException(status_code=404, detail="Session not found or not running")

        session = await manager.get_session(request.session_id)
        status = "stopping" if session and session.state == SessionState.STOPPING else "stopped"
        return StopTrialResponse(status=status)

    @app.post("/api/inject-prompt")
    async def inject_prompt(session_id: str, text: str):
        """Inject user prompt text into a running session."""
        success = await manager.inject_prompt(session_id, text)

        if not success:
            raise HTTPException(status_code=400, detail="Cannot inject: session not awaiting input")

        return {"status": "injected"}

    @app.get("/api/session/{session_id}", response_model=SessionStatusResponse)
    async def get_session_status(session_id: str):
        """Get the status of a session."""
        session = await manager.get_session(session_id)

        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        return SessionStatusResponse(
            session_id=session.session_id,
            state=session.state,
            current_block_index=session.current_block_index,
            total_code_blocks=session.total_code_blocks,
            num_regenerations=session.num_regenerations,
        )

    @app.get("/api/sessions")
    async def list_sessions():
        """List all active sessions."""
        return {"sessions": manager.list_sessions()}

    @app.get("/api/active-session")
    async def get_active_session():
        """Recover the running, paused, or most recent terminal session."""
        session = manager.get_recoverable_session()
        return describe_session(session) if session else {"session_id": None}

    @app.websocket("/ws/{session_id}")
    async def websocket_endpoint(websocket: WebSocket, session_id: str, after: int = -1):
        """Subscribe to trial events starting after the client's last event."""
        session = await manager.get_session(session_id)
        if session is None:
            await websocket.close(code=4004, reason="Session not found")
            return

        await websocket.accept()
        await session.attach(websocket, after)
        try:
            while True:
                try:
                    message = json.loads(await websocket.receive_text())
                except json.JSONDecodeError:
                    logger.warning("Invalid JSON on trial WebSocket")
                    continue
                if not isinstance(message, dict):
                    continue
                command = message.get("type")
                if command == "stop":
                    await manager.stop_session(session_id)
                elif command == "inject_prompt":
                    text = message.get("text")
                    if isinstance(text, str) and text:
                        await manager.inject_prompt(session_id, text)
                elif command == "resume":
                    await manager.resume_session(session_id)
                elif command == "update_settings":
                    enabled = message.get("await_user_input_each_turn")
                    if isinstance(enabled, bool):
                        await manager.set_await_user_input(session_id, enabled)
        except WebSocketDisconnect:
            pass
        finally:
            await session.detach(websocket)

    # ========================================================================
    # Viser reverse proxy  (avoids port-forwarding issues)
    # ========================================================================

    def active_viser_port() -> int | None:
        session = manager.get_active_session()
        if session and session.visualization_mode == "viser":
            return session.viser_port
        return None

    def read_viser_resource(url: str) -> tuple[bytes, str]:
        with urlopen(url, timeout=5) as response:
            return response.read(), response.headers.get("Content-Type", "application/octet-stream")

    async def _proxy_viser_http(path: str = "", query: str = "") -> Response:
        """Forward an HTTP request to the local Viser server."""
        port = active_viser_port()
        if port is None:
            return Response(
                content="Viser server not available — is the trial running?",
                status_code=503,
            )
        url = f"http://127.0.0.1:{port}/{path}"
        if query:
            url += f"?{query}"
        try:
            content, content_type = await asyncio.to_thread(read_viser_resource, url)
            return Response(content=content, media_type=content_type)
        except Exception as exc:
            return Response(content=f"Proxy error: {exc}", status_code=502)

    @app.api_route("/viser-proxy", methods=["GET", "HEAD"])
    async def proxy_viser_root(request: Request):
        """Proxy the Viser root page (no trailing slash)."""
        return await _proxy_viser_http("", str(request.url.query))

    @app.api_route("/viser-proxy/{path:path}", methods=["GET", "HEAD"])
    async def proxy_viser_path(request: Request, path: str):
        """Proxy Viser sub-paths (assets, hdri, etc.)."""
        return await _proxy_viser_http(path, str(request.url.query))

    @app.websocket("/viser-proxy")
    async def proxy_viser_ws(websocket: WebSocket):
        """Reverse-proxy WebSocket connections to the local Viser server.

        The Viser client constructs the WS URL from ``window.location.href``
        (replacing http→ws and stripping the trailing slash), so the iframe at
        ``/viser-proxy/`` connects to ``ws://host/viser-proxy``.
        """
        port = active_viser_port()
        if port is None:
            await websocket.close(code=1013, reason="Viser not running")
            return

        # Forward subprotocols (Viser expects "viser-v<VERSION>")
        proto_header = websocket.headers.get("sec-websocket-protocol", "")
        client_protocols = [
            s.strip() for s in proto_header.split(",") if s.strip()
        ]

        import websockets
        from websockets.asyncio.client import connect as ws_connect

        try:
            viser_ws = await ws_connect(
                f"ws://127.0.0.1:{port}/",
                subprotocols=(
                    [websockets.Subprotocol(p) for p in client_protocols]
                    if client_protocols
                    else None
                ),
                compression=None,
                max_size=2**24,  # 16 MiB — Viser can send large scene blobs
            )
        except Exception as exc:
            logger.warning(f"Could not connect to Viser WS: {exc}")
            await websocket.close(code=1013, reason=str(exc))
            return

        # Accept the browser connection with Viser's selected subprotocol
        await websocket.accept(subprotocol=viser_ws.subprotocol)

        async def _client_to_viser() -> None:
            try:
                while True:
                    msg = await websocket.receive()
                    if msg.get("type") == "websocket.disconnect":
                        break
                    if "bytes" in msg and msg["bytes"]:
                        await viser_ws.send(msg["bytes"])
                    elif "text" in msg and msg["text"]:
                        await viser_ws.send(msg["text"])
            except (WebSocketDisconnect, Exception):
                pass

        async def _viser_to_client() -> None:
            try:
                async for data in viser_ws:
                    if isinstance(data, bytes):
                        await websocket.send_bytes(data)
                    else:
                        await websocket.send_text(data)
            except Exception:
                pass

        try:
            done, pending = await asyncio.wait(
                [
                    asyncio.create_task(_client_to_viser()),
                    asyncio.create_task(_viser_to_client()),
                ],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        except Exception as exc:
            logger.warning(f"Viser WS proxy error: {exc}")
        finally:
            await viser_ws.close()
            try:
                await websocket.close()
            except Exception:
                pass

    # ========================================================================
    # Static file serving for frontend (production)
    # ========================================================================

    # Check if built frontend exists
    frontend_dist = Path(__file__).parent.parent.parent / "web-ui" / "dist"
    if frontend_dist.exists():
        app.mount("/assets", StaticFiles(directory=frontend_dist / "assets"), name="assets")

        @app.get("/")
        async def serve_frontend():
            return FileResponse(frontend_dist / "index.html")

        @app.get("/{path:path}")
        async def serve_frontend_routes(path: str):
            # Try to serve static file, otherwise serve index.html for SPA routing
            file_path = frontend_dist / path
            if file_path.exists() and file_path.is_file():
                return FileResponse(file_path)
            return FileResponse(frontend_dist / "index.html")

    return app


# ============================================================================
# CLI Entry Point
# ============================================================================


@dataclass
class ServerArgs:
    """Command-line arguments for the web server."""

    host: str = "0.0.0.0"
    """Host to bind the server to."""

    port: int = 8200
    """Port to run the server on."""

    reload: bool = False
    """Enable auto-reload for development."""


def main(args: ServerArgs | None = None) -> None:
    """Run the web server."""
    if args is None:
        args = tyro.cli(ServerArgs)

    app = create_app()

    logger.info(f"Starting CaP-X Interactive Web UI on http://{args.host}:{args.port}")
    logger.info("Frontend dev server should be running on http://localhost:5173")

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
