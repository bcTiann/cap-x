"""Manage interactive-session leases for auxiliary servers declared by profiles."""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import socket
from collections.abc import Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from typing import Any, Literal

logger = logging.getLogger(__name__)

# These FastAPI schemas are available before a client sends any inference
# request. SAM2 and SAM3 use the same route names and different request fields.
_KNOWN_SERVICES = {
    "launch_sam2_server": (8113, "/segment", {"image_base64", "box"}),
    "launch_sam3_server": (8114, "/segment", {"image_base64", "text_prompt"}),
    "launch_contact_graspnet_server": (8115, "/plan_point_clouds", {"pc_full_base64", "pc_segment_base64"}),
    "launch_pyroki_server": (8116, "/plan", {"start_pose_wxyz_xyz", "timesteps"}),
    "launch_owlvit_server": (8117, "/detect", {"image_base64", "texts"}),
    "launch_curobo_server": (8117, "/motion_plan", {"start_joint_positions", "goal_pose_wxyz_xyz"}),
}
_Probe = Literal["missing", "occupied", "ready"]


class ServiceStartupError(RuntimeError):
    """An auxiliary server could not safely be used for the session."""


@dataclass(frozen=True)
class _Service:
    config: dict
    target: str
    host: str
    port: int | None
    contract: tuple[str, set[str]] | None

    @classmethod
    def from_config(cls, source: Mapping[str, Any]):
        config = dict(source)
        target = config.get("_target_")
        if not isinstance(target, str) or not target.strip():
            raise ServiceStartupError("Auxiliary server configuration is missing its target.")
        module = target.rsplit(".", 1)[0]
        known = _KNOWN_SERVICES.get(module.removeprefix("capx.serving.")) if module.startswith("capx.serving.") else None
        port = config.get("port", known[0] if known else None)
        if type(port) is str and port.isdecimal():
            port = int(port)
        if port is not None and (type(port) is not int or not 1 <= port <= 65535):
            raise ServiceStartupError(f"Invalid port for auxiliary server {target}.")
        if port is not None:
            config["port"] = port
        host = config.get("host", "127.0.0.1")
        if not isinstance(host, str) or not host.strip():
            raise ServiceStartupError(f"Invalid host for auxiliary server {target}.")
        if known:
            config.setdefault("host", host)
        host = {"localhost": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(host.lower(), host.lower())
        return cls(config, target, host, port, known[1:] if known else None)

    @property
    def key(self):
        return (self.host, self.port) if self.port is not None else (self.target, None)

    @property
    def label(self):
        return f"{self.target} ({self.host}:{self.port})" if self.port is not None else self.target


@dataclass
class _Lease:
    service: _Service
    users: int = 1
    ready: asyncio.Task | None = None
    closing: asyncio.Task | None = None
    process: BaseProcess | None = None


def _run(config: dict) -> BaseProcess:
    from capx.utils.launch_utils import run_server_proc

    return run_server_proc(config)


def _matches_contract(document: dict, contract: tuple[str, set[str]]) -> bool:
    route, fields = contract
    try:
        request = document["paths"][route]["post"]["requestBody"]["content"]["application/json"]["schema"]
        if isinstance(reference := request.get("$ref"), str) and reference.startswith("#/components/schemas/"):
            request = document["components"]["schemas"][reference.removeprefix("#/components/schemas/")]
        return fields.issubset(request["properties"])
    except (AttributeError, KeyError, TypeError):
        return False


def _probe(service: _Service) -> _Probe:
    if service.port is None:
        return "missing"
    try:
        with socket.create_connection((service.host, service.port), timeout=0.4):
            pass
    except OSError:
        return "missing"
    if service.contract is None:
        return "occupied"
    connection = http.client.HTTPConnection(service.host, service.port, timeout=0.8)
    try:
        connection.request("GET", "/openapi.json")
        response = connection.getresponse()
        if response.status == 200:
            payload = response.read(262_145)
            if len(payload) <= 262_144 and _matches_contract(json.loads(payload), service.contract):
                return "ready"
    except (OSError, ValueError, http.client.HTTPException):
        pass
    finally:
        connection.close()
    return "occupied"


def _stop_process(process: BaseProcess) -> None:
    if process.is_alive():
        process.terminate()
        process.join(timeout=3.0)
    if process.is_alive():
        process.kill()
        process.join(timeout=2.0)
    if process.is_alive():
        raise RuntimeError("Could not stop the owned auxiliary process.")
    process.join()
    process.close()


class SessionServices:
    """Share matching dependencies within one app event loop, keeping process ownership explicit."""

    def __init__(
        self, *, launch: Callable[[dict], BaseProcess] = _run,
        probe: Callable[[_Service], _Probe] = _probe, ready_timeout: float = 300.0,
    ):
        self._launch = launch
        self._probe = probe
        self._ready_timeout = ready_timeout
        self._leases: dict[tuple, _Lease] = {}
        self._lock = asyncio.Lock()
        self._closed = False

    async def _provision(self, lease: _Lease) -> None:
        service = lease.service
        status = await asyncio.to_thread(self._probe, service) if service.port is not None else "missing"
        if status == "ready":
            return  # External service ownership remains with its original launcher.
        if status == "occupied":
            raise ServiceStartupError(f"Another listener occupies {service.label} without a compatible API.")
        try:
            # Start and record ownership before the next cancellation point.
            process = lease.process = self._launch(service.config)
        except Exception as exc:
            raise ServiceStartupError(f"Could not start auxiliary server {service.label}.") from exc
        if service.port is None:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._ready_timeout
        while loop.time() < deadline:
            if process.exitcode is not None:
                raise ServiceStartupError(f"Auxiliary server {service.label} exited during startup (status {process.exitcode}).")
            status = await asyncio.to_thread(self._probe, service)
            if (status == "ready" or (service.contract is None and status == "occupied")) and process.exitcode is None:
                return
            await asyncio.sleep(min(0.25, max(0.0, deadline - loop.time())))
        raise ServiceStartupError(f"Auxiliary server {service.label} did not become ready.")

    async def _claim(self, service: _Service) -> _Lease:
        while True:
            async with self._lock:
                if self._closed:
                    raise RuntimeError("Auxiliary session services are closed.")
                lease = self._leases.get(service.key)
                if lease is None:
                    lease = _Lease(service)
                    lease.ready = asyncio.create_task(self._provision(lease))
                    self._leases[service.key] = lease
                    return lease
                if lease.closing is None:
                    if lease.service.config != service.config:
                        raise ServiceStartupError(f"A different configuration already uses {service.label}.")
                    lease.users += 1
                    return lease
                closing = lease.closing
            await asyncio.shield(closing)

    @staticmethod
    async def _wait_until_ready(lease: _Lease, cancel_event: asyncio.Event | None) -> None:
        assert lease.ready is not None
        if cancel_event is None:
            await asyncio.shield(lease.ready)
        else:
            cancelled = asyncio.create_task(cancel_event.wait())
            try:
                await asyncio.wait((lease.ready, cancelled), return_when=asyncio.FIRST_COMPLETED)
                if cancel_event.is_set():
                    raise asyncio.CancelledError
                await asyncio.shield(lease.ready)
            finally:
                cancelled.cancel()
                await asyncio.gather(cancelled, return_exceptions=True)
        if lease.closing is not None:
            raise ServiceStartupError(f"Auxiliary server {lease.service.label} is stopping.")
        if lease.process is not None and lease.process.exitcode is not None:
            raise ServiceStartupError(f"Auxiliary server {lease.service.label} is no longer running.")

    async def _close_lease(self, lease: _Lease) -> None:
        if lease.ready is not None:
            lease.ready.cancel()
            await asyncio.gather(lease.ready, return_exceptions=True)
        if lease.process is not None:
            await asyncio.to_thread(_stop_process, lease.process)
        async with self._lock:
            del self._leases[lease.service.key]

    def _begin_close(self, lease: _Lease) -> asyncio.Task:
        if lease.closing is None:
            lease.closing = asyncio.create_task(self._close_lease(lease))
        return lease.closing

    async def _release(self, claims: list[_Lease]) -> None:
        closing = []
        async with self._lock:
            for lease in reversed(claims):
                lease.users -= 1
                if lease.users == 0:
                    closing.append(self._begin_close(lease))
        await self._finish_closing(closing)

    @staticmethod
    async def _finish_closing(closing: list[asyncio.Task]) -> None:
        for outcome in await asyncio.gather(*closing, return_exceptions=True):
            if isinstance(outcome, BaseException):
                logger.error("Could not dispose of an owned auxiliary server", exc_info=outcome)

    @asynccontextmanager
    async def acquire(self, configs: Iterable[Mapping[str, Any]] | None, *, cancel_event: asyncio.Event | None = None):
        leases = []
        try:
            for source in configs or ():
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError
                lease = await self._claim(_Service.from_config(source))
                leases.append(lease)
                await self._wait_until_ready(lease, cancel_event)
            yield
        finally:
            await asyncio.shield(self._release(leases))

    async def close(self) -> None:
        """Drain owned services on app shutdown after stopping sessions."""
        async with self._lock:
            self._closed = True
            closing = [self._begin_close(lease) for lease in self._leases.values()]
        await self._finish_closing(closing)
