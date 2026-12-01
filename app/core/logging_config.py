"""Structured rotating file and stream logging configuration."""

from __future__ import annotations

from collections import deque
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable


class InMemoryLogBufferHandler(logging.Handler):
    """Keeps recent formatted log entries in memory and notifies optional listeners."""

    def __init__(self, max_entries: int = 500) -> None:
        super().__init__()
        self._buffer: deque[str] = deque(maxlen=max_entries)
        self._listeners: list[Callable[[str], None]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._buffer.append(msg)
            for listener in list(self._listeners):
                try:
                    listener(msg)
                except Exception:
                    pass
        except Exception:
            self.handleError(record)

    def recent_lines(self) -> list[str]:
        return list(self._buffer)

    def add_listener(self, callback: Callable[[str], None]) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[str], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)


_MEMORY_HANDLER: InMemoryLogBufferHandler | None = None


def configure_logging(logs_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure application-wide structured logging."""
    global _MEMORY_HANDLER
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "auto_annotations.log"

    root_logger = logging.getLogger("auto_annotations")
    root_logger.setLevel(level)

    for existing in list(root_logger.handlers):
        root_logger.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)

    _MEMORY_HANDLER = InMemoryLogBufferHandler(max_entries=1000)
    _MEMORY_HANDLER.setFormatter(formatter)
    _MEMORY_HANDLER.setLevel(level)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(_MEMORY_HANDLER)
    root_logger.propagate = False
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under ``auto_annotations``."""
    if name.startswith("auto_annotations"):
        return logging.getLogger(name)
    return logging.getLogger(f"auto_annotations.{name}")


def get_memory_log_handler() -> InMemoryLogBufferHandler | None:
    """Return the active in-memory log buffer handler, if configured."""
    return _MEMORY_HANDLER
