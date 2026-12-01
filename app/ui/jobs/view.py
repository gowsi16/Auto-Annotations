"""Batch Annotation Jobs Monitor, Pause/Resume/Cancel, and Crash Recovery UI."""

from __future__ import annotations

import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import JobStatus
from app.core.context import AppContext
from app.ui.theme import COLORS
from app.ui.widgets.common import PageHeader
from app.workers.base_worker import CancellationToken, FunctionWorker


class JobsPage(QWidget):
    """Monitor running and historical batch annotation jobs with pause/resume/cancel/recovery."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._active_job_id: str | None = None
        self._active_token: CancellationToken | None = None
        self._selected_job_id: str | None = None

        self._build_ui()
        self.ctx.signals.jobs_updated.connect(self.refresh)
        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = PageHeader(
            "Batch Annotation Jobs & Recovery",
            "Execute, pause, resume, cancel, or recover interrupted batch auto-annotation pipelines.",
        )
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh)
        header.actions_layout.addWidget(refresh_btn)
        root.addWidget(header)

        # Active Worker Controls Card
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_row = QHBoxLayout(ctrl_card)
        ctrl_row.setContentsMargins(14, 10, 14, 10)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Idle")

        self.btn_resume = QPushButton("Start / Resume Selected")
        self.btn_resume.setObjectName("PrimaryButton")
        self.btn_resume.clicked.connect(self._start_or_resume_selected)

        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._toggle_pause)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("DangerButton")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_active)

        ctrl_row.addWidget(self.progress_bar, stretch=1)
        ctrl_row.addWidget(self.btn_resume)
        ctrl_row.addWidget(self.btn_pause)
        ctrl_row.addWidget(self.btn_cancel)
        root.addWidget(ctrl_card)

        splitter = QSplitter(Qt.Orientation.Vertical)

        # Jobs Table
        top_card = QFrame()
        top_card.setObjectName("Card")
        top_layout = QVBoxLayout(top_card)
        top_layout.setContentsMargins(12, 12, 12, 12)
        self.jobs_table = QTableWidget(0, 7)
        self.jobs_table.setHorizontalHeaderLabels(
            ["Job ID", "Status", "Progress", "Empty", "Failed", "Annotations", "Created"]
        )
        self.jobs_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.jobs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.jobs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.jobs_table.verticalHeader().setVisible(False)
        self.jobs_table.currentCellChanged.connect(self._on_job_selected)
        top_layout.addWidget(self.jobs_table)

        # Job Report & Errors Inspector
        bot_card = QFrame()
        bot_card.setObjectName("Card")
        bot_layout = QVBoxLayout(bot_card)
        bot_layout.setContentsMargins(12, 12, 12, 12)
        rep_lbl = QLabel("Processing Report & Failed Image Diagnostics")
        rep_lbl.setObjectName("SectionTitle")
        self.report_txt = QPlainTextEdit()
        self.report_txt.setReadOnly(True)
        self.report_txt.setStyleSheet('font-family: "Consolas", monospace; font-size: 12px;')
        bot_layout.addWidget(rep_lbl)
        bot_layout.addWidget(self.report_txt)

        splitter.addWidget(top_card)
        splitter.addWidget(bot_card)
        splitter.setSizes([380, 260])
        root.addWidget(splitter, stretch=1)

    def start_job(self, job_id: str) -> None:
        """Start executing or resuming a batch job asynchronously."""
        if self._active_token is not None:
            QMessageBox.information(self, "Job Busy", "Another batch job is already running.")
            return

        self._selected_job_id = job_id
        self._active_job_id = job_id
        token = CancellationToken()
        self._active_token = token

        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("Pause")
        self.btn_cancel.setEnabled(True)
        self.btn_resume.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat(f"Running job {job_id[:8]}...")

        worker = FunctionWorker(self.ctx.annotation_engine.run_job, job_id, token=token, pass_progress=True)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.result.connect(self._on_job_complete)
        worker.signals.error.connect(self._on_job_error)
        worker.signals.cancelled.connect(self._on_job_cancelled)
        worker.signals.finished.connect(self._on_worker_finished)
        self.ctx.thread_pool.start(worker)
        self.refresh()

    def refresh(self) -> None:
        jobs = self.ctx.annotation_engine.list_jobs(limit=50)
        self.jobs_table.setRowCount(len(jobs))
        for r, job in enumerate(jobs):
            id_item = QTableWidgetItem(job.id[:12])
            id_item.setData(Qt.ItemDataRole.UserRole, job.id)
            self.jobs_table.setItem(r, 0, id_item)
            self.jobs_table.setItem(r, 1, QTableWidgetItem(job.status))
            self.jobs_table.setItem(r, 2, QTableWidgetItem(f"{job.processed_images}/{job.total_images}"))
            self.jobs_table.setItem(r, 3, QTableWidgetItem(str(job.empty_images)))
            self.jobs_table.setItem(r, 4, QTableWidgetItem(str(job.failed_images)))
            self.jobs_table.setItem(r, 5, QTableWidgetItem(str(job.annotations_created)))
            self.jobs_table.setItem(r, 6, QTableWidgetItem(job.created_at[:19].replace("T", " ")))

    def _on_job_selected(self, row: int, _c: int, _pr: int, _pc: int) -> None:
        if row < 0:
            return
        item = self.jobs_table.item(row, 0)
        if not item:
            return
        self._selected_job_id = str(item.data(Qt.ItemDataRole.UserRole))
        job = self.ctx.annotation_engine.get_job(self._selected_job_id)
        payload = {
            "job_id": job.id,
            "status": job.status,
            "error_message": job.error_message,
            "report": job.report,
        }
        self.report_txt.setPlainText(json.dumps(payload, indent=2))

    def _start_or_resume_selected(self) -> None:
        if self._active_token is not None and self._active_token.is_paused:
            self._active_token.resume()
            self.btn_pause.setText("Pause")
            return
        if not self._selected_job_id:
            QMessageBox.information(self, "Select Job", "Select a queued, paused, or interrupted job from the table.")
            return
        job = self.ctx.annotation_engine.get_job(self._selected_job_id)
        if job.status == JobStatus.COMPLETED.value:
            QMessageBox.information(self, "Already Completed", "This job has already completed all images.")
            return
        self.start_job(job.id)

    def _toggle_pause(self) -> None:
        if self._active_token is None:
            return
        if self._active_token.is_paused:
            self._active_token.resume()
            self.btn_pause.setText("Pause")
            self.progress_bar.setFormat("Resuming...")
        else:
            self._active_token.pause()
            self.btn_pause.setText("Resume")
            self.progress_bar.setFormat("Paused (safe checkpoint saved)")
            self.refresh()

    def _cancel_active(self) -> None:
        if self._active_token is not None:
            self._active_token.cancel()

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(cur)
        self.progress_bar.setFormat(msg)

    def _on_job_complete(self, job) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(f"Completed: {job.annotations_created} annotations created")
        self.ctx.signals.annotations_updated.emit(job.project_id)
        self.ctx.signals.jobs_updated.emit()

    def _on_job_error(self, err: str) -> None:
        self.progress_bar.setFormat("Job failed")
        self.ctx.signals.jobs_updated.emit()
        QMessageBox.critical(self, "Batch Job Error", err.splitlines()[0])

    def _on_job_cancelled(self) -> None:
        self.progress_bar.setFormat("Job cancelled (completed items preserved)")
        self.ctx.signals.jobs_updated.emit()

    def _on_worker_finished(self) -> None:
        self._active_token = None
        self._active_job_id = None
        self.btn_pause.setEnabled(False)
        self.btn_pause.setText("Pause")
        self.btn_cancel.setEnabled(False)
        self.btn_resume.setEnabled(True)
        self.refresh()
