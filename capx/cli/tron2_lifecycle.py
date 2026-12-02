"""Write dashboard attempt lifecycle records for a local TRON2 launcher."""

from datetime import datetime, timezone
import fcntl
import logging
import os
from threading import Event, Lock, Thread
from uuid import uuid4

from capx.web.records import AttemptRecorder, VERSION, write_record


HEARTBEAT_SECONDS = 3
PHASES = ("queued", "running", "finishing")
logger = logging.getLogger(__name__)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class PreviewAttempt:
    """Keep a launcher lease alive independently of the event stream."""

    def __init__(self, attempt, batch, trial, *, seed, task, profile, model):
        self.path = attempt
        self.recorder = AttemptRecorder(attempt, batch, trial, seed=seed, task=task,
                                        profile=profile, model=model, state="queued")
        self._lease = (self.recorder.root / "owner.lock").open("a")
        self._lock = Lock()
        self._stop = Event()
        self._owner = {
            "version": VERSION, "attemptId": self.recorder.ids["attemptId"], "ownerId": uuid4().hex,
            "pid": os.getpid(), "phase": "queued", "phaseStartedAt": utc_now(),
        }
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._heartbeat()
            self._thread = Thread(target=self._maintain_lease, name="capx-preview-heartbeat", daemon=True)
            self._thread.start()
        except BaseException:
            self._lease.close()
            raise

    @classmethod
    def open(cls, *args, **kwargs):
        try:
            return cls(*args, **kwargs)
        except OSError:
            logger.warning("Could not start Web UI recording", exc_info=True)
            return None

    def _heartbeat(self):
        self._owner["heartbeatAt"] = utc_now()
        write_record(self.recorder.root / "owner.json", self._owner)

    def _maintain_lease(self):
        while not self._stop.wait(HEARTBEAT_SECONDS):
            with self._lock:
                if self._stop.is_set():
                    return
                try:
                    self._heartbeat()
                except OSError:
                    logger.warning("Could not write Web UI heartbeat", exc_info=True)

    def transition(self, state):
        with self._lock:
            if self._stop.is_set() or PHASES.index(state) <= PHASES.index(self._owner["phase"]):
                return
            try:
                self.recorder.transition(state)
                self._owner.update(phase=state, phaseStartedAt=utc_now())
                self._heartbeat()
            except (OSError, TypeError, ValueError):
                logger.warning("Could not record Web UI state %s", state, exc_info=True)

    def finish(self, state, result=None, *, reason=None):
        with self._lock:
            if self._stop.is_set():
                return
            self._stop.set()
            try:
                self.recorder.finish(state, result, reason=reason)
            except (OSError, TypeError, ValueError):
                logger.warning("Could not finish Web UI recording", exc_info=True)
            finally:
                self._lease.close()
        self._thread.join()
