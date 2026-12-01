"""Unified Auto Annotate Workspace: Beginner-first configuration, Advanced Prediction Settings, and Job Monitor."""

from __future__ import annotations

import json
from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import (
    CombinedPredictionMode,
    DatasetRole,
    JobStatus,
    TaskType,
)
from app.core.context import AppContext
from app.core.exceptions import AutoAnnotationsError
from app.database.models import AnnotationJob
from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID
from app.modules.gpt_vision.combined_predictor import CombinedBatchSummary
from app.modules.gpt_vision.gpt_settings import DEFAULT_GPT_MODEL_ID, sanitize_secrets
from app.modules.model_adapters.base import AdapterType
from app.ui.theme import COLORS
from app.ui.widgets.common import PageHeader
from app.workers.base_worker import CancellationToken, FunctionWorker

PREDICTION_METHODS: tuple[tuple[str, str], ...] = (
    ("yolo_detection", "YOLO Detection (Local • Fast Bounding Boxes)"),
    ("yolo_segmentation", "YOLO Segmentation (Local • Polygons / Masks)"),
    ("yolo_sam", "YOLO + SAM (Local • YOLO Boxes + SAM Refinement)"),
    ("gpt_yolo_sam", "GPT + YOLO + SAM (Reference-Guided + OpenAI Vision)"),
    ("gemini_yolo_sam", "Gemini + YOLO + SAM (Reference-Guided + Gemini Vision)"),
    ("gpt_vision", "GPT Vision (OpenAI Cloud Detection)"),
    ("gemini_vision", "Gemini Vision (Google Cloud Detection)"),
    ("vision_sam", "GPT / Gemini + SAM (Pure Vision + SAM Masks)"),
)

_LAST_CONFIG_SETTING_KEY = "v2_auto_annotate_last_config"


class AutoAnnotatePage(QWidget):
    """Unified AI auto-annotation workspace integrating Reference Guidance, Pipeline Execution, and Job Recovery."""

    def __init__(
        self,
        ctx: AppContext,
        navigate_cb: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.navigate_cb = navigate_cb
        self._active_token: CancellationToken | None = None
        self._active_job_id: str | None = None
        self._selected_job_id: str | None = None
        self._loading_ui = True

        self._build_ui()
        self._restore_last_config()
        self._loading_ui = False

        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.ctx.signals.models_updated.connect(self.refresh)
        self.ctx.signals.jobs_updated.connect(self._refresh_jobs_table)
        self.ctx.signals.settings_updated.connect(self._refresh_api_status)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        header = PageHeader(
            "Auto Annotate — Unified AI Workspace",
            "Pick your Reference Dataset, Target Dataset, and Prediction Method to auto-annotate images safely in background jobs.",
        )
        self.btn_save_pipeline = QPushButton("Save Config as Pipeline")
        self.btn_save_pipeline.clicked.connect(self._save_as_pipeline)
        self.btn_open_review = QPushButton("Open Review && Edit →")
        self.btn_open_review.clicked.connect(lambda: self._go("review_edit"))
        header.actions_layout.addWidget(self.btn_save_pipeline)
        header.actions_layout.addWidget(self.btn_open_review)
        root.addWidget(header)

        # Scrollable main body so smaller screens never clip controls
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 6, 0)
        body_layout.setSpacing(12)

        # ── Default Workflow Configuration Card ──────────────────────────────────
        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        cfg_layout = QVBoxLayout(cfg_card)
        cfg_layout.setContentsMargins(16, 14, 16, 14)
        cfg_layout.setSpacing(10)

        cfg_head = QHBoxLayout()
        cfg_title = QLabel("1. Auto Annotation Configuration")
        cfg_title.setObjectName("SectionTitle")
        self.api_status_lbl = QLabel("")
        self.api_status_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px; background: transparent;")
        cfg_head.addWidget(cfg_title)
        cfg_head.addStretch(1)
        cfg_head.addWidget(self.api_status_lbl)
        cfg_layout.addLayout(cfg_head)

        grid = QGridLayout()
        grid.setSpacing(10)

        self.ref_dataset_combo = QComboBox()
        self.ref_dataset_combo.currentIndexChanged.connect(self._on_ref_dataset_changed)
        self.tgt_dataset_combo = QComboBox()
        self.tgt_dataset_combo.currentIndexChanged.connect(self._on_target_dataset_changed)
        self.task_combo = QComboBox()
        self.task_combo.addItems([TaskType.DETECTION.value, TaskType.SEGMENTATION.value])
        self.task_combo.currentIndexChanged.connect(self._save_last_config)

        self.method_combo = QComboBox()
        for key, label in PREDICTION_METHODS:
            self.method_combo.addItem(label, key)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)

        self.use_refs_chk = QCheckBox("Use Reference Dataset Ground Truth to guide classes / vision understanding")
        self.use_refs_chk.setChecked(True)
        self.use_refs_chk.toggled.connect(self._save_last_config)

        grid.addWidget(QLabel("Reference Dataset:"), 0, 0)
        grid.addWidget(self.ref_dataset_combo, 0, 1)
        grid.addWidget(QLabel("Target Dataset *:"), 0, 2)
        grid.addWidget(self.tgt_dataset_combo, 0, 3)

        grid.addWidget(QLabel("Task Type:"), 1, 0)
        grid.addWidget(self.task_combo, 1, 1)
        grid.addWidget(QLabel("Prediction Method *:"), 1, 2)
        grid.addWidget(self.method_combo, 1, 3)

        grid.addWidget(self.use_refs_chk, 2, 0, 1, 4)
        cfg_layout.addLayout(grid)

        # Collapsible Advanced Prediction Configuration
        adv_bar = QHBoxLayout()
        self.adv_toggle_btn = QPushButton("Advanced Prediction Configuration ▸")
        self.adv_toggle_btn.setCheckable(True)
        self.adv_toggle_btn.setChecked(False)
        self.adv_toggle_btn.clicked.connect(self._toggle_advanced)
        adv_bar.addWidget(self.adv_toggle_btn)
        adv_bar.addStretch(1)
        cfg_layout.addLayout(adv_bar)

        self.adv_panel = QFrame()
        self.adv_panel.setObjectName("Card")
        self.adv_panel.setVisible(False)
        adv_grid = QGridLayout(self.adv_panel)
        adv_grid.setContentsMargins(12, 10, 12, 10)
        adv_grid.setSpacing(8)

        self.vision_provider_combo = QComboBox()
        self.vision_provider_combo.addItem("OpenAI GPT Vision", "openai")
        self.vision_provider_combo.addItem("Google Gemini Vision", "gemini")
        self.vision_provider_combo.currentIndexChanged.connect(self._on_adv_vision_provider_changed)

        self.vision_model_combo = QComboBox()
        self.vision_model_combo.setEditable(True)
        self.vision_model_combo.addItems([DEFAULT_GPT_MODEL_ID, "gpt-4.1", "gpt-4o", DEFAULT_GEMINI_MODEL_ID, "gemini-2.5-pro"])

        self.yolo_combo = QComboBox()
        self.sam_combo = QComboBox()

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)

        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.05, 0.99)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(0.45)

        self.dup_iou_spin = QDoubleSpinBox()
        self.dup_iou_spin.setRange(0.10, 0.99)
        self.dup_iou_spin.setSingleStep(0.05)
        self.dup_iou_spin.setValue(0.85)

        self.ref_count_spin = QSpinBox()
        self.ref_count_spin.setRange(1, 500)
        self.ref_count_spin.setValue(25)

        self.ref_strategy_combo = QComboBox()
        self.ref_strategy_combo.addItems(["evenly_spaced", "random"])

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(self.ctx.config.default_batch_size)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda:0"])

        self.filter_classes_chk = QCheckBox("Filter predictions to active Project / Reference classes")
        self.filter_classes_chk.setChecked(True)
        self.sam_refine_chk = QCheckBox("Enable SAM mask refinement when supported")
        self.sam_refine_chk.setChecked(True)

        self.class_filter_edit = QLineEdit()
        self.class_filter_edit.setPlaceholderText("Optional comma-separated class subset (blank = all project classes)")
        self.per_class_edit = QLineEdit("{}")
        self.per_class_edit.setPlaceholderText('Per-class confidence JSON, e.g. {"defect": 0.4}')

        adv_grid.addWidget(QLabel("Vision Provider:"), 0, 0)
        adv_grid.addWidget(self.vision_provider_combo, 0, 1)
        adv_grid.addWidget(QLabel("Vision Model:"), 0, 2)
        adv_grid.addWidget(self.vision_model_combo, 0, 3)

        adv_grid.addWidget(QLabel("YOLO Model:"), 1, 0)
        adv_grid.addWidget(self.yolo_combo, 1, 1)
        adv_grid.addWidget(QLabel("SAM Model:"), 1, 2)
        adv_grid.addWidget(self.sam_combo, 1, 3)

        adv_grid.addWidget(QLabel("Confidence:"), 2, 0)
        adv_grid.addWidget(self.conf_spin, 2, 1)
        adv_grid.addWidget(QLabel("NMS IoU:"), 2, 2)
        adv_grid.addWidget(self.iou_spin, 2, 3)

        adv_grid.addWidget(QLabel("Duplicate IoU:"), 3, 0)
        adv_grid.addWidget(self.dup_iou_spin, 3, 1)
        adv_grid.addWidget(QLabel("Batch Size:"), 3, 2)
        adv_grid.addWidget(self.batch_spin, 3, 3)

        adv_grid.addWidget(QLabel("Reference Count:"), 4, 0)
        adv_grid.addWidget(self.ref_count_spin, 4, 1)
        adv_grid.addWidget(QLabel("Ref Selection:"), 4, 2)
        adv_grid.addWidget(self.ref_strategy_combo, 4, 3)

        adv_grid.addWidget(QLabel("Class Filter:"), 5, 0)
        adv_grid.addWidget(self.class_filter_edit, 5, 1)
        adv_grid.addWidget(QLabel("Device:"), 5, 2)
        adv_grid.addWidget(self.device_combo, 5, 3)

        adv_grid.addWidget(QLabel("Per-Class Conf:"), 6, 0)
        adv_grid.addWidget(self.per_class_edit, 6, 1, 1, 3)

        adv_grid.addWidget(self.filter_classes_chk, 7, 0, 1, 2)
        adv_grid.addWidget(self.sam_refine_chk, 7, 2, 1, 2)
        cfg_layout.addWidget(self.adv_panel)

        # Action Controls Row
        cta_row = QHBoxLayout()
        cta_row.setSpacing(10)
        self.start_btn = QPushButton("★ Start Auto Annotation")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setMinimumHeight(40)
        self.start_btn.clicked.connect(self.start_auto_annotation)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setEnabled(False)
        self.pause_btn.setMinimumHeight(40)
        self.pause_btn.clicked.connect(self._toggle_pause)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setMinimumHeight(40)
        self.cancel_btn.clicked.connect(self._cancel_active)

        self.recover_btn = QPushButton("Recover Interrupted Jobs")
        self.recover_btn.setMinimumHeight(40)
        self.recover_btn.clicked.connect(self._recover_interrupted_jobs)

        cta_row.addWidget(self.start_btn, stretch=2)
        cta_row.addWidget(self.pause_btn, stretch=1)
        cta_row.addWidget(self.cancel_btn, stretch=1)
        cta_row.addWidget(self.recover_btn, stretch=1)
        cfg_layout.addLayout(cta_row)
        body_layout.addWidget(cfg_card)

        # ── Integrated Job Progress & Monitoring Card ─────────────────────────────
        mon_card = QFrame()
        mon_card.setObjectName("Card")
        mon_layout = QVBoxLayout(mon_card)
        mon_layout.setContentsMargins(16, 12, 16, 12)
        mon_layout.setSpacing(8)

        mon_head = QHBoxLayout()
        mon_title = QLabel("2. Live Job Monitor & Diagnostics")
        mon_title.setObjectName("SectionTitle")
        self.lbl_current_img = QLabel("Idle")
        self.lbl_current_img.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px; background: transparent;")
        mon_head.addWidget(mon_title)
        mon_head.addStretch(1)
        mon_head.addWidget(self.lbl_current_img)
        mon_layout.addLayout(mon_head)

        kpi_strip = QHBoxLayout()
        self.lbl_job_status = QLabel("Status: IDLE")
        self.lbl_job_total = QLabel("Total: 0")
        self.lbl_job_completed = QLabel("Completed: 0")
        self.lbl_job_failed = QLabel("Failed: 0")
        self.lbl_job_remaining = QLabel("Remaining: 0")
        self.lbl_job_pct = QLabel("Progress: 0%")
        for lbl in (
            self.lbl_job_status,
            self.lbl_job_total,
            self.lbl_job_completed,
            self.lbl_job_failed,
            self.lbl_job_remaining,
            self.lbl_job_pct,
        ):
            lbl.setStyleSheet(
                f"background-color: {COLORS['bg_elevated']}; border: 1px solid {COLORS['border']}; "
                "border-radius: 5px; padding: 5px 10px; font-weight: 600; font-size: 12px;"
            )
            kpi_strip.addWidget(lbl)
        mon_layout.addLayout(kpi_strip)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Ready to start")
        mon_layout.addWidget(self.progress_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Job History Table + Resume button
        jobs_wrap = QWidget()
        jobs_v = QVBoxLayout(jobs_wrap)
        jobs_v.setContentsMargins(0, 0, 0, 0)
        jobs_top = QHBoxLayout()
        jobs_top.addWidget(QLabel("Job History & Recovery Queue"))
        jobs_top.addStretch(1)
        self.btn_resume_selected = QPushButton("Resume Selected Job")
        self.btn_resume_selected.setObjectName("SuccessButton")
        self.btn_resume_selected.clicked.connect(self._resume_selected_job)
        jobs_top.addWidget(self.btn_resume_selected)
        jobs_v.addLayout(jobs_top)

        self.jobs_table = QTableWidget(0, 7)
        self.jobs_table.setHorizontalHeaderLabels(
            ["Job ID", "Method / Task", "Status", "Done", "Failed", "Anns", "Created"]
        )
        self.jobs_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.jobs_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.jobs_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.jobs_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.jobs_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.jobs_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.jobs_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self.jobs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.jobs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.jobs_table.verticalHeader().setVisible(False)
        self.jobs_table.currentCellChanged.connect(self._on_job_selected)
        jobs_v.addWidget(self.jobs_table)

        # Right: Diagnostics & Errors Output
        diag_wrap = QWidget()
        diag_v = QVBoxLayout(diag_wrap)
        diag_v.setContentsMargins(0, 0, 0, 0)
        diag_v.addWidget(QLabel("Job Report & Failed Image Diagnostics"))
        self.diagnostics_txt = QPlainTextEdit()
        self.diagnostics_txt.setReadOnly(True)
        self.diagnostics_txt.setStyleSheet('font-family: "Consolas", monospace; font-size: 12px;')
        self.diagnostics_txt.setPlaceholderText("Job diagnostics, failed image details, and prediction counts appear here.")
        diag_v.addWidget(self.diagnostics_txt)

        splitter.addWidget(jobs_wrap)
        splitter.addWidget(diag_wrap)
        splitter.setSizes([540, 420])
        mon_layout.addWidget(splitter, stretch=1)

        body_layout.addWidget(mon_card, stretch=1)
        scroll.setWidget(body)
        root.addWidget(scroll, stretch=1)

    def _go(self, key: str) -> None:
        if self.navigate_cb is not None:
            self.navigate_cb(key)

    def _toggle_advanced(self) -> None:
        exp = self.adv_toggle_btn.isChecked()
        self.adv_panel.setVisible(exp)
        self.adv_toggle_btn.setText(
            "Advanced Prediction Configuration ▾" if exp else "Advanced Prediction Configuration ▸"
        )

    # ── Populate Combos & Sync State ─────────────────────────────────────────────
    def refresh(self) -> None:
        self._loading_ui = True
        try:
            pid = self.ctx.active_project_id
            self.ref_dataset_combo.clear()
            self.tgt_dataset_combo.clear()
            self.ref_dataset_combo.addItem("(None — Zero-Shot / No Reference Examples)", None)

            if pid:
                all_ds = self.ctx.dataset_manager.list_datasets(pid)
                ref_ds = [d for d in all_ds if getattr(d, "role", DatasetRole.TARGET.value) == DatasetRole.REFERENCE.value]
                tgt_ds = [d for d in all_ds if getattr(d, "role", DatasetRole.TARGET.value) == DatasetRole.TARGET.value]
                for ds in ref_ds:
                    self.ref_dataset_combo.addItem(f"{ds.name} ({ds.image_count} imgs)", ds.id)
                if not ref_ds:
                    for ds in all_ds:
                        self.ref_dataset_combo.addItem(f"{ds.name} ({ds.image_count} imgs • {ds.role})", ds.id)
                for ds in tgt_ds:
                    self.tgt_dataset_combo.addItem(f"{ds.name} ({ds.image_count} imgs)", ds.id)

                if self.ctx.active_reference_dataset_id:
                    idx = self.ref_dataset_combo.findData(self.ctx.active_reference_dataset_id)
                    if idx >= 0:
                        self.ref_dataset_combo.setCurrentIndex(idx)
                elif self.ref_dataset_combo.count() > 1:
                    self.ref_dataset_combo.setCurrentIndex(1)

                if self.ctx.active_target_dataset_id:
                    idx = self.tgt_dataset_combo.findData(self.ctx.active_target_dataset_id)
                    if idx >= 0:
                        self.tgt_dataset_combo.setCurrentIndex(idx)
                elif self.tgt_dataset_combo.count() > 0:
                    self.tgt_dataset_combo.setCurrentIndex(0)

            self._populate_models()
        finally:
            self._loading_ui = False

        self._refresh_api_status()
        self._refresh_jobs_table()

    def _populate_models(self) -> None:
        prev_yolo = self.yolo_combo.currentData()
        prev_sam = self.sam_combo.currentData()
        self.yolo_combo.clear()
        self.sam_combo.clear()
        self.sam_combo.addItem("(None)", None)

        for m in self.ctx.combined_predictor.list_available_yolo_models():
            self.yolo_combo.addItem(f"{m.name} ({m.task_type})", m.id)
        for m in self.ctx.combined_predictor.list_available_sam_models():
            self.sam_combo.addItem(f"{m.name} ({m.adapter_type})", m.id)

        if prev_yolo:
            idx = self.yolo_combo.findData(prev_yolo)
            if idx >= 0:
                self.yolo_combo.setCurrentIndex(idx)
        if prev_sam:
            idx = self.sam_combo.findData(prev_sam)
            if idx >= 0:
                self.sam_combo.setCurrentIndex(idx)

    def _on_ref_dataset_changed(self) -> None:
        if not self._loading_ui:
            self.ctx.active_reference_dataset_id = self.ref_dataset_combo.currentData()

    def _on_target_dataset_changed(self) -> None:
        if not self._loading_ui:
            ds_id = self.tgt_dataset_combo.currentData()
            self.ctx.active_target_dataset_id = ds_id
            if ds_id:
                self.ctx.active_dataset_id = ds_id

    def _on_adv_vision_provider_changed(self) -> None:
        prov = str(self.vision_provider_combo.currentData() or "openai")
        self.vision_model_combo.blockSignals(True)
        self.vision_model_combo.clear()
        if prov == "gemini":
            self.vision_model_combo.addItems([DEFAULT_GEMINI_MODEL_ID, "gemini-3.8-pro", "gemini-2.5-pro"])
        else:
            self.vision_model_combo.addItems([DEFAULT_GPT_MODEL_ID, "gpt-4.1", "gpt-4o"])
        self.vision_model_combo.blockSignals(False)
        self._refresh_api_status()
        self._save_last_config()

    def _on_method_changed(self) -> None:
        method = str(self.method_combo.currentData() or "yolo_detection")
        if method in {"yolo_segmentation", "yolo_sam", "gpt_yolo_sam", "gemini_yolo_sam", "vision_sam"}:
            self.task_combo.setCurrentText(TaskType.SEGMENTATION.value)
        elif method in {"yolo_detection", "gpt_vision", "gemini_vision"}:
            self.task_combo.setCurrentText(TaskType.DETECTION.value)

        if method in {"gemini_vision", "gemini_yolo_sam"}:
            idx = self.vision_provider_combo.findData("gemini")
            if idx >= 0:
                self.vision_provider_combo.setCurrentIndex(idx)
        elif method in {"gpt_vision", "gpt_yolo_sam"}:
            idx = self.vision_provider_combo.findData("openai")
            if idx >= 0:
                self.vision_provider_combo.setCurrentIndex(idx)

        self._refresh_api_status()
        self._save_last_config()

    def _refresh_api_status(self) -> None:
        method = str(self.method_combo.currentData() or "yolo_detection")
        if method in {"yolo_detection", "yolo_segmentation", "yolo_sam"}:
            self.api_status_lbl.setText("Local Mode: Works offline with zero cloud API key required")
            self.api_status_lbl.setStyleSheet(f"color: {COLORS['emerald']}; font-weight: 600; background: transparent;")
            return

        prov = str(self.vision_provider_combo.currentData() or "openai")
        if "gemini" in method or (method == "vision_sam" and prov == "gemini"):
            has_key = self.ctx.gemini_settings_manager.has_api_key()
            summary = self.ctx.gemini_settings_manager.key_source_summary()
            color = COLORS["emerald"] if has_key else COLORS["accent"]
            self.api_status_lbl.setText(f"Gemini Vision: {summary}")
            self.api_status_lbl.setStyleSheet(f"color: {color}; font-weight: 600; background: transparent;")
        else:
            has_key = self.ctx.gpt_settings_manager.has_api_key()
            summary = self.ctx.gpt_settings_manager.key_source_summary()
            color = COLORS["emerald"] if has_key else COLORS["accent"]
            self.api_status_lbl.setText(f"OpenAI GPT Vision: {summary}")
            self.api_status_lbl.setStyleSheet(f"color: {color}; font-weight: 600; background: transparent;")

    # ── Last Config Persistence ──────────────────────────────────────────────────
    def _save_last_config(self) -> None:
        if self._loading_ui:
            return
        payload = {
            "method": self.method_combo.currentData(),
            "task_type": self.task_combo.currentText(),
            "use_refs": self.use_refs_chk.isChecked(),
            "vision_provider": self.vision_provider_combo.currentData(),
            "vision_model": self.vision_model_combo.currentText(),
            "conf": float(self.conf_spin.value()),
            "iou": float(self.iou_spin.value()),
            "dup_iou": float(self.dup_iou_spin.value()),
            "ref_count": int(self.ref_count_spin.value()),
            "ref_strategy": self.ref_strategy_combo.currentText(),
            "batch_size": int(self.batch_spin.value()),
            "filter_classes": self.filter_classes_chk.isChecked(),
            "sam_refine": self.sam_refine_chk.isChecked(),
            "device": self.device_combo.currentText(),
        }
        try:
            self.ctx.settings_repo.set_json(_LAST_CONFIG_SETTING_KEY, payload)
        except Exception:
            pass

    def _restore_last_config(self) -> None:
        try:
            cfg = self.ctx.settings_repo.get_json(_LAST_CONFIG_SETTING_KEY, default=None)
        except Exception:
            cfg = None
        if not isinstance(cfg, dict):
            return
        if cfg.get("method"):
            i = self.method_combo.findData(cfg["method"])
            if i >= 0:
                self.method_combo.setCurrentIndex(i)
        if cfg.get("task_type"):
            i = self.task_combo.findText(str(cfg["task_type"]))
            if i >= 0:
                self.task_combo.setCurrentIndex(i)
        if "use_refs" in cfg:
            self.use_refs_chk.setChecked(bool(cfg["use_refs"]))
        if cfg.get("vision_provider"):
            i = self.vision_provider_combo.findData(cfg["vision_provider"])
            if i >= 0:
                self.vision_provider_combo.setCurrentIndex(i)
        if cfg.get("vision_model"):
            self.vision_model_combo.setCurrentText(str(cfg["vision_model"]))
        if "conf" in cfg:
            self.conf_spin.setValue(float(cfg["conf"]))
        if "iou" in cfg:
            self.iou_spin.setValue(float(cfg["iou"]))
        if "dup_iou" in cfg:
            self.dup_iou_spin.setValue(float(cfg["dup_iou"]))
        if "ref_count" in cfg:
            self.ref_count_spin.setValue(int(cfg["ref_count"]))
        if "batch_size" in cfg:
            self.batch_spin.setValue(int(cfg["batch_size"]))
        if "filter_classes" in cfg:
            self.filter_classes_chk.setChecked(bool(cfg["filter_classes"]))
        if "sam_refine" in cfg:
            self.sam_refine_chk.setChecked(bool(cfg["sam_refine"]))

    # ── Execution Engine Dispatch ────────────────────────────────────────────────
    def _collect_config_snapshot(self) -> dict[str, Any]:
        try:
            per_cls = json.loads(self.per_class_edit.text().strip() or "{}")
            if not isinstance(per_cls, dict):
                per_cls = {}
        except json.JSONDecodeError:
            per_cls = {}

        custom_cls = [c.strip() for c in self.class_filter_edit.text().split(",") if c.strip()]
        return {
            "task_type": self.task_combo.currentText(),
            "method": self.method_combo.currentData(),
            "batch_size": int(self.batch_spin.value()),
            "skip_existing_approved": True,
            "skip_verified_reference": True,
            "auto_register_classes": True,
            "use_reference_dataset": self.use_refs_chk.isChecked(),
            "reference_dataset_id": self.ref_dataset_combo.currentData(),
            "selected_classes": custom_cls,
            "post_processing": {
                "default_confidence": float(self.conf_spin.value()),
                "per_class_confidence": per_cls,
                "nms_iou_threshold": float(self.iou_spin.value()),
                "duplicate_iou_threshold": float(self.dup_iou_spin.value()),
                "class_agnostic_nms": False,
            },
            "device": self.device_combo.currentText(),
        }

    def _find_registered_vision_model(self, provider: str) -> str | None:
        target_adapter = AdapterType.GEMINI_VISION.value if provider == "gemini" else AdapterType.GPT_VISION.value
        for m in self.ctx.model_registry.list_models():
            if m.adapter_type == target_adapter and m.is_available:
                return m.id
        return None

    def _find_matching_yolo_model(self, task_type: str) -> str | None:
        sel = self.yolo_combo.currentData()
        if sel:
            rec = self.ctx.model_registry.get_model(str(sel))
            if rec and (rec.task_type == task_type or task_type == TaskType.DETECTION.value):
                return rec.id
        for m in self.ctx.combined_predictor.list_available_yolo_models():
            if m.task_type == task_type:
                return m.id
        return str(sel) if sel else None

    def start_auto_annotation(self) -> None:
        if self._active_token is not None:
            QMessageBox.information(self, "Busy", "An auto-annotation run is already in progress.")
            return

        pid = self.ctx.active_project_id
        tgt_ds_id = self.tgt_dataset_combo.currentData()
        ref_ds_id = self.ref_dataset_combo.currentData() if self.use_refs_chk.isChecked() else None
        if not pid or not tgt_ds_id:
            QMessageBox.warning(
                self,
                "Missing Selection",
                "Select an active Project and an Unannotated Target Dataset before starting Auto Annotation.",
            )
            return

        self._save_last_config()
        method = str(self.method_combo.currentData() or "yolo_detection")
        task_type = self.task_combo.currentText()
        snapshot = self._collect_config_snapshot()
        yolo_id = self._find_matching_yolo_model(task_type)
        sam_id = self.sam_combo.currentData() if self.sam_refine_chk.isChecked() else None
        prov = str(self.vision_provider_combo.currentData() or "openai")

        # Validate cloud keys only when needed
        if method in {"gpt_vision", "gpt_yolo_sam"} or (method == "vision_sam" and prov == "openai"):
            if not self.ctx.gpt_settings_manager.has_api_key():
                QMessageBox.warning(
                    self,
                    "OpenAI API Key Required",
                    "Configure your OpenAI API key in Advanced Settings → GPT & Vision Providers (or select a local YOLO method).",
                )
                return
        if method in {"gemini_vision", "gemini_yolo_sam"} or (method == "vision_sam" and prov == "gemini"):
            if not self.ctx.gemini_settings_manager.has_api_key():
                QMessageBox.warning(
                    self,
                    "Gemini API Key Required",
                    "Configure your Gemini API key in Advanced Settings → GPT & Vision Providers (or select a local YOLO method).",
                )
                return

        # Branch 1: Combined / Reference + SAM workflows via CombinedPredictionEngine
        if method in {"yolo_sam", "gpt_yolo_sam", "gemini_yolo_sam", "vision_sam"}:
            eff_prov = "gemini" if method == "gemini_yolo_sam" else ("openai" if method == "gpt_yolo_sam" else prov)
            combined_mode = {
                "yolo_sam": CombinedPredictionMode.YOLO_SAM.value,
                "gpt_yolo_sam": CombinedPredictionMode.GPT_YOLO_SAM.value,
                "gemini_yolo_sam": CombinedPredictionMode.GPT_YOLO_SAM.value,
                "vision_sam": CombinedPredictionMode.GPT_SAM.value,
            }[method]
            default_mid = DEFAULT_GEMINI_MODEL_ID if eff_prov == "gemini" else DEFAULT_GPT_MODEL_ID
            vision_model = self.vision_model_combo.currentText().strip() or default_mid

            self._launch_combined_worker(
                project_id=pid,
                target_dataset_id=str(tgt_ds_id),
                reference_dataset_id=str(ref_ds_id) if ref_ds_id else None,
                mode=combined_mode,
                yolo_model_id=str(yolo_id) if yolo_id else None,
                sam_model_id=str(sam_id) if sam_id else None,
                vision_model=vision_model,
                vision_provider=eff_prov,
            )
            return

        # Branch 2: Standard Resumable Job Engine (YOLO Detection / YOLO Seg / GPT Vision / Gemini Vision)
        if method in {"gpt_vision", "gemini_vision"}:
            v_prov = "gemini" if method == "gemini_vision" else "openai"
            model_id = self._find_registered_vision_model(v_prov)
            snapshot["gpt"] = {"model_id": self.vision_model_combo.currentText().strip()}
        else:
            model_id = yolo_id

        if not model_id:
            QMessageBox.warning(
                self,
                "Model Required",
                "No matching AI model is registered for this prediction method. Check Advanced Settings → Model Registry.",
            )
            return

        try:
            job = self.ctx.annotation_engine.create_job(
                project_id=pid,
                dataset_id=str(tgt_ds_id),
                model_id=str(model_id),
                refinement_model_id=str(sam_id) if (task_type == TaskType.SEGMENTATION.value and sam_id) else None,
                reference_dataset_id=str(ref_ds_id) if ref_ds_id else None,
                task_type=task_type,
                config_snapshot=snapshot,
            )
            self._launch_job_worker(job.id)
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Auto Annotation Failed", str(exc))

    def _launch_job_worker(self, job_id: str) -> None:
        token = CancellationToken()
        self._active_token = token
        self._active_job_id = job_id
        self._set_running_ui(True, f"Running job {job_id[:8]}...")

        worker = FunctionWorker(self.ctx.annotation_engine.run_job, job_id, token=token, pass_progress=True)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.result.connect(self._on_job_complete)
        worker.signals.error.connect(self._on_worker_error)
        worker.signals.cancelled.connect(self._on_worker_cancelled)
        worker.signals.finished.connect(self._on_worker_finished)
        self.ctx.thread_pool.start(worker)
        self._refresh_jobs_table()

    def _launch_combined_worker(
        self,
        *,
        project_id: str,
        target_dataset_id: str,
        reference_dataset_id: str | None,
        mode: str,
        yolo_model_id: str | None,
        sam_model_id: str | None,
        vision_model: str,
        vision_provider: str,
    ) -> None:
        token = CancellationToken()
        self._active_token = token
        self._active_job_id = None
        self._set_running_ui(True, f"Starting {mode} ({vision_provider})...")

        worker = FunctionWorker(
            self.ctx.combined_predictor.run_prediction,
            project_id=project_id,
            dataset_id=target_dataset_id,
            reference_dataset_id=reference_dataset_id,
            mode=mode,
            yolo_model_id=yolo_model_id,
            sam_model_id=sam_model_id,
            gpt_model_id=vision_model,
            confidence_threshold=float(self.conf_spin.value()),
            iou_threshold=float(self.iou_spin.value()),
            match_yolo_to_reference_classes=self.filter_classes_chk.isChecked(),
            batch_size=int(self.batch_spin.value()),
            token=token,
            pass_progress=True,
            vision_provider=vision_provider,
        )
        worker.signals.progress.connect(self._on_progress)
        worker.signals.result.connect(self._on_combined_complete)
        worker.signals.error.connect(self._on_worker_error)
        worker.signals.cancelled.connect(self._on_worker_cancelled)
        worker.signals.finished.connect(self._on_worker_finished)
        self.ctx.thread_pool.start(worker)

    def _set_running_ui(self, running: bool, msg: str = "") -> None:
        self.start_btn.setEnabled(not running)
        self.pause_btn.setEnabled(running and self._active_job_id is not None)
        self.pause_btn.setText("Pause")
        self.cancel_btn.setEnabled(running)
        if running:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat(msg or "Running...")
            self.lbl_job_status.setText("Status: RUNNING")

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(cur)
            pct = int(round((cur / total) * 100.0))
            self.lbl_job_total.setText(f"Total: {total}")
            self.lbl_job_completed.setText(f"Completed: {cur}")
            self.lbl_job_remaining.setText(f"Remaining: {max(0, total - cur)}")
            self.lbl_job_pct.setText(f"Progress: {pct}%")
        self.progress_bar.setFormat(msg)
        self.lbl_current_img.setText(msg)

    def _on_job_complete(self, job: AnnotationJob) -> None:
        self._update_job_kpis(job)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(f"Completed: {job.annotations_created} annotations created")
        self.diagnostics_txt.setPlainText(
            json.dumps(
                {
                    "job_id": job.id,
                    "status": job.status,
                    "processed": job.processed_images,
                    "total": job.total_images,
                    "failed": job.failed_images,
                    "annotations_created": job.annotations_created,
                    "report": job.report,
                },
                indent=2,
            )
        )
        self.ctx.signals.annotations_updated.emit(job.project_id)
        self.ctx.signals.jobs_updated.emit()

    def _on_combined_complete(self, summary: CombinedBatchSummary) -> None:
        total = summary.total_targets
        done = summary.processed_images
        failed = len(summary.errors)
        self.lbl_job_status.setText("Status: COMPLETED")
        self.lbl_job_total.setText(f"Total: {total}")
        self.lbl_job_completed.setText(f"Completed: {done}")
        self.lbl_job_failed.setText(f"Failed: {failed}")
        self.lbl_job_remaining.setText(f"Remaining: {max(0, total - done)}")
        self.lbl_job_pct.setText("Progress: 100%")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat(
            f"Done ({summary.mode}): {summary.annotations_created} annotations, {summary.sam_masks_generated} SAM masks"
        )
        self.diagnostics_txt.setPlainText(
            json.dumps(
                {
                    "mode": summary.mode,
                    "processed_images": done,
                    "total_targets": total,
                    "annotations_created": summary.annotations_created,
                    "sam_masks_generated": summary.sam_masks_generated,
                    "failed": failed,
                    "errors": summary.errors,
                },
                indent=2,
            )
        )
        self.ctx.signals.annotations_updated.emit(summary.project_id)
        self.ctx.signals.projects_updated.emit()

    def _on_worker_error(self, err: str) -> None:
        clean = sanitize_secrets(err.splitlines()[0] if err else "Unknown error")
        self.lbl_job_status.setText("Status: FAILED")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFormat(f"Error: {clean}")
        self.diagnostics_txt.setPlainText(sanitize_secrets(err or clean))
        self.ctx.signals.jobs_updated.emit()
        QMessageBox.warning(self, "Auto Annotation Failed", clean)

    def _on_worker_cancelled(self) -> None:
        self.lbl_job_status.setText("Status: CANCELLED")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFormat("Cancelled (completed predictions preserved)")
        self.ctx.signals.jobs_updated.emit()

    def _on_worker_finished(self) -> None:
        self._active_token = None
        self._active_job_id = None
        self.start_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.pause_btn.setText("Pause")
        self.cancel_btn.setEnabled(False)
        self._refresh_jobs_table()

    def _toggle_pause(self) -> None:
        if self._active_token is None:
            return
        if self._active_token.is_paused:
            self._active_token.resume()
            self.pause_btn.setText("Pause")
            self.lbl_job_status.setText("Status: RUNNING")
            self.progress_bar.setFormat("Resuming...")
        else:
            self._active_token.pause()
            self.pause_btn.setText("Resume")
            self.lbl_job_status.setText("Status: PAUSED")
            self.progress_bar.setFormat("Paused (checkpoint saved)")

    def _cancel_active(self) -> None:
        if self._active_token is not None:
            self._active_token.cancel()

    def _recover_interrupted_jobs(self) -> None:
        count = self.ctx.annotation_engine.mark_interrupted_jobs_paused()
        self._refresh_jobs_table()
        QMessageBox.information(
            self,
            "Job Recovery Check",
            f"Recovered {count} interrupted running job(s) to paused state. Select a paused job to resume.",
        )

    def _resume_selected_job(self) -> None:
        if self._active_token is not None:
            QMessageBox.information(self, "Busy", "Another job is already running.")
            return
        if not self._selected_job_id:
            QMessageBox.information(self, "Select Job", "Select a queued or paused job in the table first.")
            return
        job = self.ctx.annotation_engine.get_job(self._selected_job_id)
        if job.status == JobStatus.COMPLETED.value:
            QMessageBox.information(self, "Completed", "Selected job is already completed.")
            return
        self._launch_job_worker(job.id)

    def _refresh_jobs_table(self) -> None:
        pid = self.ctx.active_project_id
        jobs = self.ctx.annotation_engine.list_jobs(project_id=pid, limit=30) if pid else self.ctx.annotation_engine.list_jobs(limit=30)
        self.jobs_table.setRowCount(len(jobs))
        for r, job in enumerate(jobs):
            id_item = QTableWidgetItem(job.id[:10])
            id_item.setData(Qt.ItemDataRole.UserRole, job.id)
            snap = job.config_snapshot or {}
            method_or_task = str(snap.get("method") or snap.get("task_type") or "")
            self.jobs_table.setItem(r, 0, id_item)
            self.jobs_table.setItem(r, 1, QTableWidgetItem(method_or_task))
            self.jobs_table.setItem(r, 2, QTableWidgetItem(job.status))
            self.jobs_table.setItem(r, 3, QTableWidgetItem(f"{job.processed_images}/{job.total_images}"))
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
        try:
            job = self.ctx.annotation_engine.get_job(self._selected_job_id)
        except AutoAnnotationsError:
            return
        self._update_job_kpis(job)
        self.diagnostics_txt.setPlainText(
            json.dumps(
                {
                    "job_id": job.id,
                    "status": job.status,
                    "reference_dataset_id": job.reference_dataset_id,
                    "error_message": job.error_message,
                    "report": job.report,
                },
                indent=2,
            )
        )

    def _update_job_kpis(self, job: AnnotationJob) -> None:
        total = max(0, int(job.total_images))
        done = max(0, int(job.processed_images))
        failed = max(0, int(job.failed_images))
        rem = max(0, total - done)
        pct = int(round((done / total) * 100.0)) if total > 0 else 0
        self.lbl_job_status.setText(f"Status: {job.status.upper()}")
        self.lbl_job_total.setText(f"Total: {total}")
        self.lbl_job_completed.setText(f"Completed: {done}")
        self.lbl_job_failed.setText(f"Failed: {failed}")
        self.lbl_job_remaining.setText(f"Remaining: {rem}")
        self.lbl_job_pct.setText(f"Progress: {pct}%")

    def _save_as_pipeline(self) -> None:
        pid = self.ctx.active_project_id
        if not pid:
            QMessageBox.information(self, "No Project", "Select a project first.")
            return
        task = self.task_combo.currentText()
        model_id = self._find_matching_yolo_model(task)
        if not model_id:
            QMessageBox.warning(self, "No Model", "No primary YOLO model found to save with pipeline.")
            return
        name, ok = QInputDialog.getText(self, "Save Pipeline Profile", "Pipeline Name:", text=f"{self.method_combo.currentData()}_{task}")
        if not ok or not name.strip():
            return
        self.ctx.annotation_engine.create_pipeline(
            project_id=pid,
            name=name.strip(),
            model_id=model_id,
            refinement_model_id=self.sam_combo.currentData(),
            task_type=task,
            config=self._collect_config_snapshot(),
        )
        QMessageBox.information(self, "Saved", f"Saved reusable pipeline profile '{name.strip()}'.")
