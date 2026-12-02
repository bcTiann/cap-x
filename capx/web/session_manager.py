"""Keep one official interactive trial and replay its events to connected tabs."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import threading
from typing import TYPE_CHECKING, Any, Callable
import uuid

from fastapi import WebSocket

from capx.web.models import SessionState, StateUpdateEvent, WSEventBase

if TYPE_CHECKING:
    from capx.web.session_services import SessionServices

logger = logging.getLogger(__name__)
RECENT_SESSION_LIMIT = 8
_ACTIVE = {SessionState.LOADING_CONFIG, SessionState.RUNNING, SessionState.AWAITING_USER_INPUT, SessionState.STOPPING}
_TERMINAL = {SessionState.COMPLETE, SessionState.ERROR, SessionState.STOPPED}


class ExecutionInterrupted(BaseException):
    """Interrupt an owned execution without stopping the asyncio event loop."""


def _now():
    return datetime.now(timezone.utc)


async def run_blocking_with_interrupt(
    session: Session, func: Callable[..., Any], *args: Any, **kwargs: Any,
) -> Any:
    """Run a blocking call that can receive the existing Python STOP interrupt."""
    def wrapper():
        with session.execution_worker():
            return func(*args, **kwargs)

    return await asyncio.to_thread(wrapper)


def _raise_exception_in_thread(thread_id: int, exception_type: type[BaseException]) -> bool:
    """Request an interrupt in a still-owned execution thread."""
    try:
        count = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(thread_id), ctypes.py_object(exception_type),
        )
        if count > 1:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), None)
            logger.error("More than one thread matched a trial interrupt")
        return count == 1
    except Exception:
        logger.exception("Could not interrupt the trial execution thread")
        return False


@dataclass
class Session:
    """One trial, with an in-memory journal shared by independent clients."""

    session_id: str
    state: SessionState = SessionState.IDLE
    config_path: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    env_factory: dict[str, Any] | None = None
    api_servers: list[dict[str, Any]] = field(default_factory=list)
    services: SessionServices | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    await_user_input_each_turn: bool = False
    execution_timeout: int = 180
    termination_reason: str | None = None
    visualization_mode: str | None = None
    viser_port: int | None = None

    event_history: list[str] = field(default_factory=list)
    _event_ready: asyncio.Condition = field(default_factory=asyncio.Condition, repr=False)
    _connections: dict[WebSocket, asyncio.Task] = field(default_factory=dict, repr=False)
    _camera_placeholder: tuple[int, str] | None = field(default=None, repr=False)

    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    user_injection_queue: asyncio.Queue[str] = field(default_factory=asyncio.Queue)
    task: asyncio.Task | None = None
    env: Any = None
    execution_thread_id: int | None = None
    _execution_lock: Any = field(default_factory=threading.Lock, repr=False)

    current_block_index: int = 0
    total_code_blocks: int = 0
    num_regenerations: int = 0
    created_at: datetime = field(default_factory=_now)
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @property
    def websockets(self):
        return list(self._connections)

    def has_work(self) -> bool:
        return self.state in _ACTIVE or (self.task is not None and not self.task.done())

    async def emit(self, event: WSEventBase) -> None:
        """Append once, before any connection attempts network delivery."""
        async with self._event_ready:
            payload = event.model_dump(mode="json")
            payload["seq"] = len(self.event_history)
            if event.type == "camera_frame" and payload.get("image_base64"):
                if self._camera_placeholder is not None:
                    old_index, old_event = self._camera_placeholder
                    self.event_history[old_index] = old_event
                # Preserve the sequence and timestamp without retaining every image for replay.
                placeholder = {**payload, "image_base64": None, "status": "superseded"}
                self._camera_placeholder = (payload["seq"], json.dumps(placeholder, separators=(",", ":")))
            self.event_history.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            self._event_ready.notify_all()

    async def set_state(self, state: SessionState) -> None:
        self.state = state
        if state == SessionState.RUNNING and self.started_at is None:
            self.started_at = _now()
        if state in _TERMINAL:
            self.completed_at = _now()
        await self.emit(StateUpdateEvent(session_id=self.session_id, state=state,
                                         settings=self.settings or None))

    async def attach(self, websocket: WebSocket, after: int = -1) -> None:
        """Replay after a cursor, then deliver new events on the same connection."""
        if websocket in self._connections:
            return
        first = max(0, min(after + 1, len(self.event_history)))
        self._connections[websocket] = asyncio.create_task(self._send_events(websocket, first))

    async def _send_events(self, websocket: WebSocket, index: int) -> None:
        try:
            while True:
                async with self._event_ready:
                    await self._event_ready.wait_for(lambda: index < len(self.event_history))
                    message = self.event_history[index]
                    index += 1
                await websocket.send_text(message)
        except Exception:
            logger.debug("Trial WebSocket closed during delivery", exc_info=True)
            try:
                await websocket.close()
            except Exception:
                pass
        finally:
            if self._connections.get(websocket) is asyncio.current_task():
                self._connections.pop(websocket, None)

    async def detach(self, websocket: WebSocket) -> None:
        if (sender := self._connections.pop(websocket, None)) is not None:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    async def close_connections(self) -> None:
        for websocket in self.websockets:
            await self.detach(websocket)
            try:
                await websocket.close(code=1001)
            except Exception:
                pass

    @contextmanager
    def execution_worker(self):
        """Record thread ownership across a single invocation, including its cleanup."""
        worker = threading.get_ident()
        with self._execution_lock:
            if self.cancel_event.is_set():
                raise ExecutionInterrupted
            self.execution_thread_id = worker
        try:
            yield
        finally:
            with self._execution_lock:
                if self.execution_thread_id == worker:
                    self.execution_thread_id = None

    def interrupt_execution(self) -> bool:
        with self._execution_lock:
            thread_id = self.execution_thread_id
            if thread_id is None or not _raise_exception_in_thread(thread_id, ExecutionInterrupted):
                return False
            self.execution_thread_id = None
            return True


class SessionManager:
    """Claim a single running trial while retaining recent results for reconnect."""

    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()

    async def claim_start(self, expected_session_id: str | None = None, *, auto_start: bool = False) -> tuple[Session, bool]:
        async with self._lock:
            self._prune()
            if (active := self.get_active_session()) is not None:
                return active, False
            recent = self.get_recoverable_session()
            if recent is not None and (auto_start or expected_session_id != recent.session_id):
                return recent, False

            session = Session(session_id=str(uuid.uuid4()))
            self._sessions[session.session_id] = session
            await session.set_state(SessionState.LOADING_CONFIG)
            return session, True

    async def create_session(self) -> Session:
        """Return the shared initial session for older callers."""
        session, _ = await self.claim_start()
        return session

    async def get_session(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    async def _request_stop(self, session: Session) -> bool:
        if session.state == SessionState.STOPPING:
            return True
        if not session.has_work():
            return False

        session.cancel_event.set()
        task = session.task
        if task is None or task.done():
            await session.set_state(SessionState.STOPPED)
            return True

        await session.set_state(SessionState.STOPPING)
        session.interrupt_execution()
        task.cancel()
        return True

    async def stop_session(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        if session is None or not await self._request_stop(session):
            return False
        if session.task is not None:
            await asyncio.wait({session.task}, timeout=2)
            if session.task.done() and session.state == SessionState.STOPPING:
                await session.set_state(SessionState.STOPPED)
        return True

    async def remove_session(self, session_id: str) -> None:
        if (session := self._sessions.get(session_id)) is None:
            return
        await self.stop_session(session_id)
        if session.has_work():
            return
        async with self._lock:
            self._sessions.pop(session_id, None)
        await session.close_connections()

    async def shutdown(self) -> None:
        sessions = tuple(self._sessions.values())
        for session in sessions:
            await self._request_stop(session)
        tasks = [session.task for session in sessions if session.task is not None and not session.task.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for session in sessions:
            if session.state == SessionState.STOPPING:
                await session.set_state(SessionState.STOPPED)
            await session.close_connections()

    async def inject_prompt(self, session_id: str, text: str) -> bool:
        session = self._sessions.get(session_id)
        if (session is None or session.state != SessionState.AWAITING_USER_INPUT
                or not session.user_injection_queue.empty()):
            return False
        session.user_injection_queue.put_nowait(text)
        return True

    async def resume_session(self, session_id: str) -> bool:
        return await self.inject_prompt(session_id, "")

    async def set_await_user_input(self, session_id: str, enabled: bool) -> bool:
        session = self._sessions.get(session_id)
        if session is None or not session.has_work():
            return False
        session.await_user_input_each_turn = enabled
        session.settings["await_user_input_each_turn"] = enabled
        if not enabled:
            await self.resume_session(session_id)
        await session.emit(StateUpdateEvent(session_id=session_id, state=session.state, settings=session.settings))
        return True

    def list_sessions(self) -> list[dict[str, Any]]:
        self._prune()
        return [
            {
                "session_id": s.session_id, "state": s.state.value,
                "config_path": s.config_path, "created_at": s.created_at.isoformat(),
            }
            for s in self._sessions.values()
        ]

    def get_active_session(self) -> Session | None:
        return next((session for session in self._sessions.values() if session.has_work()), None)

    def get_recoverable_session(self) -> Session | None:
        return self.get_active_session() or next(reversed(self._sessions.values()), None)

    def _prune(self) -> None:
        terminal = [session for session in self._sessions.values() if not session.has_work()]
        for session in terminal[:-RECENT_SESSION_LIMIT]:
            if not session.websockets:
                self._sessions.pop(session.session_id, None)

    async def on_websocket_disconnect(self, session_id: str) -> None:
        self._prune()


_session_manager = SessionManager()


def get_session_manager() -> SessionManager:
    return _session_manager
