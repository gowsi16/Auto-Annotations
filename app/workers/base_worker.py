"""Reusable QRunnable background workers with pause, resume, and cancel controls."""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, Signal

from app.core.exceptions import JobCancelledError
from app.core.logging_config import get_logger

logger = get_logger("workers.base")


class CancellationToken:
    """Cooperative pause/resume/cancel token shared between UI and background workers."""

    def __init__(self) -> None:
        self._cancel_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # Unpaused by default

    def cancel(self) -> None:
        """Request immediate cancellation (also unblocks paused state)."""
        self._cancel_event.set()
        self._pause_event.set()

    def pause(self) -> None:
        """Pause execution at the next checkpoint."""
        if not self._cancel_event.is_set():
            self._pause_event.clear()

    def resume(self) -> None:
        """Resume execution if paused."""
        self._pause_event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set() and not self._cancel_event.is_set()

    def check_point(self) -> None:
        """Wait if paused; raise JobCancelledError if cancelled."""
        while not self._pause_event.wait(timeout=0.15):
            if self._cancel_event.is_set():
                raise JobCancelledError("Operation cancelled by user")
        if self._cancel_event.is_set():
            raise JobCancelledError("Operation cancelled by user")


class WorkerSignals(QObject):
    """Qt signals emitted by background QRunnable tasks."""

    progress = Signal(int, int, str)  # current, total, message
    status_changed = Signal(str)
    result = Signal(object)
    error = Signal(str)
    cancelled = Signal()
    finished = Signal()


class FunctionWorker(QRunnable):
    """Executes a callable in QThreadPool without blocking the Qt UI thread."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: Any,
        token: CancellationToken | None = None,
        pass_progress: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.token = token or CancellationToken()
        self.pass_progress = pass_progress
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            call_kwargs = dict(self.kwargs)
            if self.pass_progress:
                call_kwargs["progress_cb"] = self._emit_progress
                call_kwargs["token"] = self.token
            res = self.fn(*self.args, **call_kwargs)
            self.signals.result.emit(res)
        except JobCancelledError:
            logger.info("Background worker cancelled cleanly.")
            self.signals.cancelled.emit()
        except Exception as exc:
            logger.exception("Background worker error: %s", exc)
            self.signals.error.emit(f"{exc}\n{traceback.format_exc()}")
        finally:
            self.signals.finished.emit()

    def _emit_progress(self, current: int, total: int, message: str = "") -> None:
        self.signals.progress.emit(current, total, message)
