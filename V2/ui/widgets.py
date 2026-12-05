"""Shared UI building blocks and background-worker helpers for Auto-Annotations V2."""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app import V2ApplicationContext
from core.workers import BackgroundWorker, CancellationToken
from ui.theme import COLORS


class PageHeader(QWidget):
    def __init__(self, title: str, subtitle: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 6)
        txt = QVBoxLayout()
        txt.setSpacing(2)
        t_lbl = QLabel(title)
        t_lbl.setObjectName("PageTitle")
        txt.addWidget(t_lbl)
        if subtitle:
            s_lbl = QLabel(subtitle)
            s_lbl.setObjectName("PageSubtitle")
            s_lbl.setWordWrap(True)
            txt.addWidget(s_lbl)
        lay.addLayout(txt, stretch=1)
        self.actions_layout = QHBoxLayout()
        self.actions_layout.setSpacing(8)
        lay.addLayout(self.actions_layout)


class MetricCard(QFrame):
    def __init__(self, label: str, value: str = "0", accent: str = COLORS["cyan"], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(4)
        self.lbl_title = QLabel(label)
        self.lbl_title.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px; background: transparent;")
        self.lbl_value = QLabel(value)
        self.lbl_value.setStyleSheet(f"color: {accent}; font-size: 22px; font-weight: 700; background: transparent;")
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_value)

    def set_value(self, value: str) -> None:
        self.lbl_value.setText(value)


class AsyncTaskMixin:
    """Reusable QThreadPool launcher keeping V2 pages responsive during ML jobs."""

    _active_token: CancellationToken | None = None

    def launch_task(
        self,
        ctx: V2ApplicationContext,
        fn: Callable[..., Any],
        *args: Any,
        progress_bar: QProgressBar | None = None,
        status_label: QLabel | None = None,
        cancel_btn: QPushButton | None = None,
        on_success: Callable[[Any], None] | None = None,
        on_done: Callable[[], None] | None = None,
        pass_progress: bool = True,
        **kwargs: Any,
    ) -> None:
        if self._active_token is not None:
            QMessageBox.information(self, "Task Running", "Wait for the active background task or cancel it first.")  # type: ignore[arg-type]
            return
        token = CancellationToken()
        self._active_token = token
        worker = BackgroundWorker(fn, *args, token=token, pass_progress=pass_progress, **kwargs)
        if progress_bar is not None:
            progress_bar.setRange(0, 0)
        if cancel_btn is not None:
            cancel_btn.setEnabled(True)

        def _on_prog(cur: int, tot: int, msg: str) -> None:
            if progress_bar is not None:
                progress_bar.setRange(0, max(1, tot))
                progress_bar.setValue(cur)
                progress_bar.setFormat(f"{msg} (%p%)")
            if status_label is not None:
                status_label.setText(msg)

        def _on_result(res: Any) -> None:
            if on_success is not None:
                on_success(res)

        def _on_error(err: str) -> None:
            if status_label is not None:
                status_label.setText(f"Error: {err.splitlines()[0]}")
            QMessageBox.warning(self, "Operation Error", err.splitlines()[0])  # type: ignore[arg-type]

        def _on_cancelled() -> None:
            if status_label is not None:
                status_label.setText("Cancelled cleanly.")

        def _on_finished() -> None:
            self._active_token = None
            if progress_bar is not None and progress_bar.maximum() == 0:
                progress_bar.setRange(0, 1)
                progress_bar.setValue(1)
            if cancel_btn is not None:
                cancel_btn.setEnabled(False)
            if on_done is not None:
                on_done()

        worker.signals.progress.connect(_on_prog)
        worker.signals.result.connect(_on_result)
        worker.signals.error.connect(_on_error)
        worker.signals.cancelled.connect(_on_cancelled)
        worker.signals.finished.connect(_on_finished)
        ctx.thread_pool.start(worker)

    def cancel_active_task(self) -> None:
        if self._active_token is not None:
            self._active_token.cancel()
