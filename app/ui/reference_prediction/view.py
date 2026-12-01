"""Reference-Based AI Prediction UI: GPT reference understanding + YOLO proposals + SAM masks."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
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

from app.core.annotation_types import AnnotationSource, CombinedPredictionMode, ReviewStatus
from app.core.context import AppContext
from app.core.exceptions import AutoAnnotationsError
from app.database.models import AnnotationRecord, ImageRecord
from app.modules.gemini_vision.gemini_api_client import GeminiApiClient
from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID
from app.modules.gpt_vision.combined_predictor import CombinedBatchSummary
from app.modules.gpt_vision.gpt_api_client import ConnectionTestResult, GptApiClient
from app.modules.gpt_vision.gpt_reference_analyzer import (
    CachedReferenceKnowledge,
    render_annotated_preview,
)
from app.modules.gpt_vision.gpt_settings import DEFAULT_GPT_MODEL_ID, sanitize_secrets
from app.ui.theme import COLORS
from app.ui.widgets.common import PageHeader
from app.utils.image_utils import load_image_bgr
from app.workers.base_worker import CancellationToken, FunctionWorker


def _bgr_to_pixmap(bgr: np.ndarray, max_w: int = 440, max_h: int = 290) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(
        QSize(max_w, max_h),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


class EditPredictionDialog(QDialog):
    """Inline editor allowing human adjustment of class label and bounding box geometry."""

    def __init__(
        self,
        record: AnnotationRecord,
        classes: list[str],
        image_w: int,
        image_h: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Prediction Annotation")
        self.setMinimumWidth(380)
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.class_combo = QComboBox()
        for cname in classes:
            self.class_combo.addItem(cname)
        idx = self.class_combo.findText(record.class_name)
        if idx >= 0:
            self.class_combo.setCurrentIndex(idx)

        bx = record.bbox or [0.0, 0.0, float(image_w), float(image_h)]
        self.x1_spin = QDoubleSpinBox()
        self.y1_spin = QDoubleSpinBox()
        self.x2_spin = QDoubleSpinBox()
        self.y2_spin = QDoubleSpinBox()
        for sp, mx, val in (
            (self.x1_spin, image_w, bx[0]),
            (self.y1_spin, image_h, bx[1]),
            (self.x2_spin, image_w, bx[2]),
            (self.y2_spin, image_h, bx[3]),
        ):
            sp.setRange(0.0, float(mx))
            sp.setDecimals(1)
            sp.setValue(float(val))

        form.addRow("Class Name", self.class_combo)
        form.addRow("X1 (px)", self.x1_spin)
        form.addRow("Y1 (px)", self.y1_spin)
        form.addRow("X2 (px)", self.x2_spin)
        form.addRow("Y2 (px)", self.y2_spin)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> tuple[str, list[float]]:
        return self.class_combo.currentText(), [
            self.x1_spin.value(),
            self.y1_spin.value(),
            self.x2_spin.value(),
            self.y2_spin.value(),
        ]


class ReferencePredictionPage(QWidget):
    """Dedicated workflow screen: Reference-Based AI Prediction (GPT + YOLO + SAM)."""

    def __init__(
        self,
        ctx: AppContext,
        on_open_studio_cb: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.on_open_studio_cb = on_open_studio_cb
        self._active_token: CancellationToken | None = None
        self._ref_images: list[ImageRecord] = []
        self._target_images: list[ImageRecord] = []
        self._current_target_id: str | None = None
        self._current_target_anns: list[AnnotationRecord] = []
        self._last_summary: CombinedBatchSummary | None = None

        self._build_ui()
        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.projects_updated.connect(self.refresh)
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.ctx.signals.models_updated.connect(self._populate_model_combos)
        self.ctx.signals.settings_updated.connect(self._refresh_gpt_status)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        header = PageHeader(
            "Reference-Based AI Prediction",
            "Analyze 10–100 annotated reference examples with GPT Vision once, then predict using GPT + YOLO + SAM, YOLO + SAM, or GPT + SAM.",
        )
        self.btn_test_api = QPushButton("Test GPT API")
        self.btn_test_api.clicked.connect(self._test_gpt_connection)
        self.btn_upload_refs = QPushButton("Upload Annotated Refs...")
        self.btn_upload_refs.setObjectName("SuccessButton")
        self.btn_upload_refs.clicked.connect(self._upload_annotated_references_dialog)
        self.export_format_combo = QComboBox()
        self.export_format_combo.addItem("YOLO Detection", "yolo_detection")
        self.export_format_combo.addItem("YOLO Segmentation", "yolo_segmentation")
        self.export_format_combo.addItem("COCO JSON", "coco_json")
        self.btn_quick_export = QPushButton("Export Verified...")
        self.btn_quick_export.clicked.connect(self._quick_export_dialog)

        header.actions_layout.addWidget(self.btn_test_api)
        header.actions_layout.addWidget(self.btn_upload_refs)
        header.actions_layout.addWidget(self.export_format_combo)
        header.actions_layout.addWidget(self.btn_quick_export)
        root.addWidget(header)

        # Status bar strip
        status_card = QFrame()
        status_card.setObjectName("Card")
        status_row = QHBoxLayout(status_card)
        status_row.setContentsMargins(12, 8, 12, 8)
        self.gpt_status_lbl = QLabel("GPT API: Checking...")
        self.gpt_status_lbl.setWordWrap(True)
        self.ref_count_lbl = QLabel("Reference Images: 0 | Target Images: 0")
        self.ref_count_lbl.setStyleSheet(f"color: {COLORS['cyan']}; font-weight: 600; background: transparent;")
        self.cache_status_lbl = QLabel("Reference Cache: Not Analyzed")
        self.cache_status_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent;")
        status_row.addWidget(self.gpt_status_lbl, stretch=1)
        status_row.addWidget(self.ref_count_lbl)
        status_row.addWidget(self.cache_status_lbl)
        root.addWidget(status_card)

        main_split = QSplitter(Qt.Orientation.Horizontal)

        # ── LEFT: Reference Manager, Annotation Preview & Cached Knowledge ─────────
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(8)

        ds_row = QHBoxLayout()
        ds_row.addWidget(QLabel("Dataset:"))
        self.dataset_combo = QComboBox()
        self.dataset_combo.currentIndexChanged.connect(lambda _idx: self._load_dataset_items())
        ds_row.addWidget(self.dataset_combo, stretch=1)
        left_layout.addLayout(ds_row)

        ref_hdr = QHBoxLayout()
        ref_hdr_lbl = QLabel("Reference Images (10–100 Annotated)")
        ref_hdr_lbl.setObjectName("SectionTitle")
        self.auto_ref_spin = QSpinBox()
        self.auto_ref_spin.setRange(1, 200)
        self.auto_ref_spin.setValue(10)
        auto_ref_btn = QPushButton("Auto-Pick N Refs")
        auto_ref_btn.clicked.connect(self._auto_select_refs)
        ref_hdr.addWidget(ref_hdr_lbl)
        ref_hdr.addStretch(1)
        ref_hdr.addWidget(self.auto_ref_spin)
        ref_hdr.addWidget(auto_ref_btn)
        left_layout.addLayout(ref_hdr)

        self.ref_list = QListWidget()
        self.ref_list.setMaximumHeight(140)
        self.ref_list.currentRowChanged.connect(self._on_ref_selected)
        left_layout.addWidget(self.ref_list)

        ref_prev_lbl = QLabel("Reference Annotation Preview")
        ref_prev_lbl.setObjectName("SectionTitle")
        left_layout.addWidget(ref_prev_lbl)
        self.ref_preview_lbl = QLabel("Select a reference image to inspect boxes/polygons.")
        self.ref_preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ref_preview_lbl.setMinimumHeight(180)
        self.ref_preview_lbl.setStyleSheet(
            f"background-color: {COLORS['bg_canvas']}; border: 1px solid {COLORS['border']}; border-radius: 6px;"
        )
        left_layout.addWidget(self.ref_preview_lbl)

        analyze_row = QHBoxLayout()
        self.btn_analyze_refs = QPushButton("Analyze References with GPT (Cache)")
        self.btn_analyze_refs.setObjectName("PrimaryButton")
        self.btn_analyze_refs.clicked.connect(lambda: self.run_reference_analysis_async(force_refresh=True))
        analyze_row.addWidget(self.btn_analyze_refs)
        left_layout.addLayout(analyze_row)

        self.ref_summary_txt = QPlainTextEdit()
        self.ref_summary_txt.setReadOnly(True)
        self.ref_summary_txt.setPlaceholderText("Cached GPT visual summary of reference classes will appear here...")
        self.ref_summary_txt.setMaximumHeight(150)
        left_layout.addWidget(self.ref_summary_txt, stretch=1)

        # ── RIGHT: Controls + Side-by-Side Comparison + Review Table ───────────────
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_outer = QVBoxLayout(right_card)
        right_outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll_w = QWidget()
        right_layout = QVBoxLayout(scroll_w)
        right_layout.setContentsMargins(14, 12, 14, 12)
        right_layout.setSpacing(10)

        cfg_box = QFrame()
        cfg_box.setObjectName("Card")
        cfg_grid = QFormLayout(cfg_box)
        cfg_grid.setContentsMargins(12, 10, 12, 10)
        cfg_grid.setSpacing(8)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("A. GPT + YOLO + SAM (Hybrid Class & Mask)", CombinedPredictionMode.GPT_YOLO_SAM.value)
        self.mode_combo.addItem("B. YOLO + SAM (Fast Local Detection + Masks)", CombinedPredictionMode.YOLO_SAM.value)
        self.mode_combo.addItem("C. GPT + SAM (Zero-Shot Reference Boxes + Masks)", CombinedPredictionMode.GPT_SAM.value)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.vision_provider_combo = QComboBox()
        self.vision_provider_combo.addItem("OpenAI (GPT Vision)", "openai")
        self.vision_provider_combo.addItem("Google (Gemini Vision)", "gemini")
        self.vision_provider_combo.currentIndexChanged.connect(self._on_vision_provider_changed)

        self.gpt_model_combo = QComboBox()
        self.gpt_model_combo.setEditable(True)
        self.gpt_model_combo.addItems([DEFAULT_GPT_MODEL_ID, "gpt-4.1", "gpt-4o"])

        self.yolo_combo = QComboBox()
        self.sam_combo = QComboBox()

        thresh_row = QHBoxLayout()
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.10, 0.95)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(0.45)
        self.chk_match_yolo_classes = QCheckBox("Filter YOLO to reference classes (YOLO+SAM)")
        self.chk_match_yolo_classes.setChecked(True)
        thresh_row.addWidget(QLabel("Conf:"))
        thresh_row.addWidget(self.conf_spin)
        thresh_row.addWidget(QLabel("IoU:"))
        thresh_row.addWidget(self.iou_spin)
        thresh_row.addWidget(self.chk_match_yolo_classes, stretch=1)

        run_row = QHBoxLayout()
        self.btn_run_predict = QPushButton("Run Auto Prediction")
        self.btn_run_predict.setObjectName("PrimaryButton")
        self.btn_run_predict.clicked.connect(self.run_auto_prediction_async)
        self.btn_cancel_predict = QPushButton("Cancel")
        self.btn_cancel_predict.setObjectName("DangerButton")
        self.btn_cancel_predict.setEnabled(False)
        self.btn_cancel_predict.clicked.connect(self._cancel_active)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Idle")
        run_row.addWidget(self.btn_run_predict)
        run_row.addWidget(self.btn_cancel_predict)
        run_row.addWidget(self.progress_bar, stretch=1)

        cfg_grid.addRow("Prediction Mode", self.mode_combo)
        cfg_grid.addRow("Vision Provider", self.vision_provider_combo)
        cfg_grid.addRow("Vision Model", self.gpt_model_combo)
        cfg_grid.addRow("YOLO Model", self.yolo_combo)
        cfg_grid.addRow("SAM Model", self.sam_combo)
        cfg_grid.addRow("Thresholds", thresh_row)
        cfg_grid.addRow("Execution", run_row)
        right_layout.addWidget(cfg_box)

        # Target Image Selector + Side-by-Side Comparison
        tgt_hdr = QHBoxLayout()
        tgt_hdr.addWidget(QLabel("Target Image Result:"))
        self.target_combo = QComboBox()
        self.target_combo.currentIndexChanged.connect(lambda _i: self._on_target_selected())
        self.chk_selected_only = QCheckBox("Run only on selected target image")
        tgt_hdr.addWidget(self.target_combo, stretch=1)
        tgt_hdr.addWidget(self.chk_selected_only)
        right_layout.addLayout(tgt_hdr)

        sbs_row = QHBoxLayout()
        orig_box = QVBoxLayout()
        orig_lbl = QLabel("Original Target Image")
        orig_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.orig_preview_lbl = QLabel("Original preview")
        self.orig_preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.orig_preview_lbl.setMinimumHeight(230)
        self.orig_preview_lbl.setStyleSheet(
            f"background-color: {COLORS['bg_canvas']}; border: 1px solid {COLORS['border']}; border-radius: 6px;"
        )
        orig_box.addWidget(orig_lbl)
        orig_box.addWidget(self.orig_preview_lbl, stretch=1)

        ann_box = QVBoxLayout()
        ann_lbl = QLabel("Annotated AI Prediction (Boxes + SAM Masks)")
        ann_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pred_preview_lbl = QLabel("Annotated preview")
        self.pred_preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pred_preview_lbl.setMinimumHeight(230)
        self.pred_preview_lbl.setStyleSheet(
            f"background-color: {COLORS['bg_canvas']}; border: 1px solid {COLORS['border']}; border-radius: 6px;"
        )
        ann_box.addWidget(ann_lbl)
        ann_box.addWidget(self.pred_preview_lbl, stretch=1)

        sbs_row.addLayout(orig_box, stretch=1)
        sbs_row.addLayout(ann_box, stretch=1)
        right_layout.addLayout(sbs_row)

        # Annotations Review Table & Controls
        self.pred_table = QTableWidget(0, 6)
        self.pred_table.setHorizontalHeaderLabels(
            ["Class", "Confidence", "Type", "Provider", "Status", "GPT / Visual Reason"]
        )
        self.pred_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.pred_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.pred_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.pred_table.verticalHeader().setVisible(False)
        self.pred_table.setMaximumHeight(175)
        right_layout.addWidget(self.pred_table)

        act_row = QHBoxLayout()
        self.btn_accept = QPushButton("Accept")
        self.btn_accept.setObjectName("SuccessButton")
        self.btn_accept.clicked.connect(self.accept_selected_prediction)
        self.btn_reject = QPushButton("Reject")
        self.btn_reject.setObjectName("DangerButton")
        self.btn_reject.clicked.connect(self.reject_selected_prediction)
        self.btn_edit = QPushButton("Edit Class / Box...")
        self.btn_edit.clicked.connect(self.edit_selected_prediction)
        self.btn_accept_all = QPushButton("Accept All on Image")
        self.btn_accept_all.setObjectName("PrimaryButton")
        self.btn_accept_all.clicked.connect(self.accept_all_on_target)
        self.btn_open_studio = QPushButton("Open Full Editor")
        self.btn_open_studio.clicked.connect(self._open_studio)
        act_row.addWidget(self.btn_accept)
        act_row.addWidget(self.btn_reject)
        act_row.addWidget(self.btn_edit)
        act_row.addWidget(self.btn_accept_all)
        act_row.addStretch(1)
        act_row.addWidget(self.btn_open_studio)
        right_layout.addLayout(act_row)

        scroll.setWidget(scroll_w)
        right_outer.addWidget(scroll)

        main_split.addWidget(left_card)
        main_split.addWidget(right_card)
        main_split.setSizes([410, 720])
        root.addWidget(main_split, stretch=1)
        self._on_mode_changed()

    def refresh(self) -> None:
        self._refresh_gpt_status()
        self._populate_model_combos()
        self._populate_datasets()

    def _active_vision_provider(self) -> str:
        return str(self.vision_provider_combo.currentData() or "openai")

    def _on_vision_provider_changed(self) -> None:
        prov = self._active_vision_provider()
        self.gpt_model_combo.blockSignals(True)
        self.gpt_model_combo.clear()
        if prov == "gemini":
            self.gpt_model_combo.addItems([DEFAULT_GEMINI_MODEL_ID, "gemini-3.8-pro", "gemini-2.5-pro"])
        else:
            self.gpt_model_combo.addItems([DEFAULT_GPT_MODEL_ID, "gpt-4.1", "gpt-4o"])
        self.gpt_model_combo.blockSignals(False)
        self._refresh_gpt_status()

    def _refresh_gpt_status(self) -> None:
        prov = self._active_vision_provider()
        if prov == "gemini":
            cfg = self.ctx.gemini_settings_manager.load()
            idx = self.gpt_model_combo.findText(cfg.model_id)
            if idx >= 0:
                self.gpt_model_combo.setCurrentIndex(idx)
            else:
                self.gpt_model_combo.setCurrentText(cfg.model_id)
            has_key = self.ctx.gemini_settings_manager.has_api_key()
            summary = self.ctx.gemini_settings_manager.key_source_summary()
            st = cfg.last_connection_status
            color = COLORS["emerald"] if (st == "connected" and has_key) else (COLORS["cyan"] if has_key else COLORS["accent"])
            self.gpt_status_lbl.setText(f"Gemini API ({st.upper()}): {summary}")
            self.gpt_status_lbl.setStyleSheet(f"color: {color}; font-weight: 600; background: transparent;")
            return

        cfg = self.ctx.gpt_settings_manager.load()
        idx = self.gpt_model_combo.findText(cfg.model_id)
        if idx >= 0:
            self.gpt_model_combo.setCurrentIndex(idx)
        else:
            self.gpt_model_combo.setCurrentText(cfg.model_id)

        has_key = self.ctx.gpt_settings_manager.has_api_key()
        summary = self.ctx.gpt_settings_manager.key_source_summary()
        st = cfg.last_connection_status
        color = COLORS["emerald"] if (st == "connected" and has_key) else (COLORS["cyan"] if has_key else COLORS["accent"])
        self.gpt_status_lbl.setText(f"GPT API ({st.upper()}): {summary}")
        self.gpt_status_lbl.setStyleSheet(f"color: {color}; font-weight: 600; background: transparent;")

    def _populate_model_combos(self) -> None:
        prev_yolo = self.yolo_combo.currentData()
        prev_sam = self.sam_combo.currentData()
        self.yolo_combo.clear()
        self.sam_combo.clear()

        for m in self.ctx.combined_predictor.list_available_yolo_models():
            self.yolo_combo.addItem(f"{m.name} ({m.task_type})", m.id)
        for m in self.ctx.combined_predictor.list_available_sam_models():
            self.sam_combo.addItem(f"{m.name} ({m.adapter_type})", m.id)

        if prev_yolo:
            i = self.yolo_combo.findData(prev_yolo)
            if i >= 0:
                self.yolo_combo.setCurrentIndex(i)
        if prev_sam:
            i = self.sam_combo.findData(prev_sam)
            if i >= 0:
                self.sam_combo.setCurrentIndex(i)

    def _populate_datasets(self) -> None:
        prev_ds = self.dataset_combo.currentData()
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        pid = self.ctx.active_project_id
        if pid:
            for ds in self.ctx.dataset_manager.list_datasets(pid):
                self.dataset_combo.addItem(f"{ds.name} (v{ds.version}, {ds.image_count} imgs)", ds.id)
            if prev_ds:
                idx = self.dataset_combo.findData(prev_ds)
                if idx >= 0:
                    self.dataset_combo.setCurrentIndex(idx)
            elif self.ctx.active_dataset_id:
                idx = self.dataset_combo.findData(self.ctx.active_dataset_id)
                if idx >= 0:
                    self.dataset_combo.setCurrentIndex(idx)
        self.dataset_combo.blockSignals(False)
        self._load_dataset_items()

    def _load_dataset_items(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        self.ref_list.clear()
        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        self._ref_images = []
        self._target_images = []

        if pid:
            self._ref_images = self.ctx.reference_engine.list_project_reference_images(pid, dataset_id=str(ds_id) if ds_id else None)
            for im in self._ref_images:
                anns = [
                    a
                    for a in self.ctx.review_engine.get_image_annotations(im.id, include_rejected=False)
                    if a.source != AnnotationSource.AI.value
                ]
                gt_tag = " [GT]" if im.is_verified_ground_truth else ""
                item = QListWidgetItem(f"{im.file_name}{gt_tag} ({len(anns)} anns)")
                item.setData(Qt.ItemDataRole.UserRole, im.id)
                self.ref_list.addItem(item)

        if ds_id:
            all_ds = [im for im in self.ctx.dataset_manager.list_images(str(ds_id)) if not im.is_corrupt]
            self._target_images = [im for im in all_ds if not im.is_reference and not im.is_verified_ground_truth]
            if not self._target_images:
                self._target_images = [im for im in all_ds if not im.is_verified_ground_truth]
            for im in self._target_images:
                self.target_combo.addItem(f"{im.file_name} [{im.annotation_status}]", im.id)

            if pid:
                cached = self.ctx.combined_predictor.analyzer.get_latest_for_dataset(pid, str(ds_id))
                if cached is not None:
                    self._display_reference_knowledge(cached)
                else:
                    self.cache_status_lbl.setText("Reference Cache: Not Analyzed")
                    self.ref_summary_txt.clear()

        self.target_combo.blockSignals(False)
        self.ref_count_lbl.setText(f"Refs: {len(self._ref_images)} | Targets: {len(self._target_images)}")
        if self.ref_list.count() > 0:
            self.ref_list.setCurrentRow(0)
        else:
            self.ref_preview_lbl.clear()
            self.ref_preview_lbl.setText("No reference images yet. Upload 10–100 annotated references or auto-pick from dataset.")
        self._on_target_selected()

    def _on_mode_changed(self) -> None:
        mode = str(self.mode_combo.currentData() or CombinedPredictionMode.GPT_YOLO_SAM.value)
        uses_gpt = mode != CombinedPredictionMode.YOLO_SAM.value
        uses_yolo = mode != CombinedPredictionMode.GPT_SAM.value
        self.gpt_model_combo.setEnabled(uses_gpt)
        self.yolo_combo.setEnabled(uses_yolo)
        self.chk_match_yolo_classes.setEnabled(mode == CombinedPredictionMode.YOLO_SAM.value)

    def _on_ref_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._ref_images):
            return
        im = self._ref_images[row]
        overlay_path = str((im.metadata or {}).get("annotated_reference_path", ""))
        if overlay_path and Path(overlay_path).exists():
            bgr = load_image_bgr(Path(overlay_path))
            if bgr is not None:
                self.ref_preview_lbl.setPixmap(_bgr_to_pixmap(bgr, 360, 210))
                return
        bgr = load_image_bgr(Path(im.file_path))
        if bgr is None:
            return
        anns = [
            a
            for a in self.ctx.review_engine.get_image_annotations(im.id, include_rejected=False)
            if a.source != AnnotationSource.AI.value
        ]
        vis = render_annotated_preview(bgr, anns, show_labels=True)
        self.ref_preview_lbl.setPixmap(_bgr_to_pixmap(vis, 360, 210))

    def _display_reference_knowledge(self, cached: CachedReferenceKnowledge) -> None:
        tag = "CACHED" if cached.from_cache else "FRESH API"
        self.cache_status_lbl.setText(
            f"Ref Cache [{tag}]: {cached.reference_count} refs ({cached.model_name})"
        )
        self.cache_status_lbl.setStyleSheet(f"color: {COLORS['emerald']}; font-weight: 600; background: transparent;")
        self.ref_summary_txt.setPlainText(cached.format_prompt_context())

    def _test_gpt_connection(self) -> None:
        prov = self._active_vision_provider()
        default_mid = DEFAULT_GEMINI_MODEL_ID if prov == "gemini" else DEFAULT_GPT_MODEL_ID
        model_id = self.gpt_model_combo.currentText().strip() or default_mid
        self.btn_test_api.setEnabled(False)

        if prov == "gemini":
            api_key = self.ctx.gemini_settings_manager.get_api_key()
            self.gpt_status_lbl.setText(f"Testing Google Gemini API ({model_id})...")

            def _ping() -> ConnectionTestResult:
                return GeminiApiClient().test_connection(api_key=api_key, model_id=model_id)
        else:
            api_key = self.ctx.gpt_settings_manager.get_api_key()
            self.gpt_status_lbl.setText(f"Testing OpenAI Responses API ({model_id})...")

            def _ping() -> ConnectionTestResult:
                return GptApiClient().test_connection(api_key=api_key, model_id=model_id)

        worker = FunctionWorker(_ping)
        worker.signals.result.connect(self._on_api_test_done)
        worker.signals.error.connect(lambda err: self._on_api_test_err(err))
        worker.signals.finished.connect(lambda: self.btn_test_api.setEnabled(True))
        self.ctx.thread_pool.start(worker)

    def _on_api_test_done(self, res: ConnectionTestResult) -> None:
        if self._active_vision_provider() == "gemini":
            self.ctx.gemini_settings_manager.update_connection_status(res.status, res.message)
        else:
            self.ctx.gpt_settings_manager.update_connection_status(res.status, res.message)
        self._refresh_gpt_status()

    def _on_api_test_err(self, err: str) -> None:
        if self._active_vision_provider() == "gemini":
            self.ctx.gemini_settings_manager.update_connection_status("error", sanitize_secrets(err.splitlines()[0]))
        else:
            self.ctx.gpt_settings_manager.update_connection_status("error", sanitize_secrets(err.splitlines()[0]))
        self._refresh_gpt_status()

    def _upload_annotated_references_dialog(self) -> None:
        pid = self.ctx.active_project_id
        if not pid:
            QMessageBox.information(self, "Select Project", "Create or select a project first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Annotated Reference Folder (Images + Labels/JSON)")
        if not folder:
            return
        try:
            ds_id = self.dataset_combo.currentData()
            summary = self.ctx.reference_engine.import_annotated_references(
                project_id=pid,
                source_paths=[Path(folder)],
                dataset_id=str(ds_id) if ds_id else None,
            )
            self.ctx.active_dataset_id = summary["dataset_id"]
            self.ctx.signals.datasets_updated.emit(pid)
            self.ctx.signals.projects_updated.emit()
            QMessageBox.information(
                self,
                "References Imported",
                f"Uploaded {summary['uploaded_count']} reference image(s) with {summary['annotations_imported']} annotation(s).",
            )
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Reference Import Error", str(exc))

    def _auto_select_refs(self) -> None:
        ds_id = self.dataset_combo.currentData()
        if not ds_id:
            return
        try:
            chosen = self.ctx.reference_engine.auto_select_reference_images(str(ds_id), int(self.auto_ref_spin.value()))
            self._load_dataset_items()
            QMessageBox.information(self, "References Selected", f"{len(chosen)} reference image(s) marked.")
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Reference Selection Failed", str(exc))

    def run_reference_analysis_async(self, force_refresh: bool = True) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        if not pid or not ds_id or not self._ref_images:
            QMessageBox.warning(self, "Missing References", "Select a project/dataset with annotated reference images first.")
            return
        prov = self._active_vision_provider()
        default_mid = DEFAULT_GEMINI_MODEL_ID if prov == "gemini" else DEFAULT_GPT_MODEL_ID
        model_id = self.gpt_model_combo.currentText().strip() or default_mid
        classes = [c.name for c in self.ctx.class_manager.list_classes(pid)]
        anns_by_img = {
            im.id: [
                a
                for a in self.ctx.review_engine.get_image_annotations(im.id, include_rejected=False)
                if a.source != AnnotationSource.AI.value
            ]
            for im in self._ref_images
        }

        self.btn_analyze_refs.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat(f"Analyzing reference set with {prov.upper()} Vision...")

        worker = FunctionWorker(
            self.ctx.combined_predictor.analyzer.analyze_or_load_cached,
            pid,
            str(ds_id),
            list(self._ref_images),
            anns_by_img,
            classes,
            model_id,
            force_refresh,
            vision_provider=prov,
        )
        worker.signals.result.connect(self._on_analysis_complete)
        worker.signals.error.connect(lambda err: QMessageBox.warning(self, "Reference Analysis Error", sanitize_secrets(err.splitlines()[0])))
        worker.signals.finished.connect(lambda: (self.btn_analyze_refs.setEnabled(True), self.progress_bar.setRange(0, 100), self.progress_bar.setValue(100), self.progress_bar.setFormat("Ready")))
        self.ctx.thread_pool.start(worker)

    def _on_analysis_complete(self, knowledge: CachedReferenceKnowledge) -> None:
        self._display_reference_knowledge(knowledge)
        self.ctx.signals.settings_updated.emit()

    def run_auto_prediction_async(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        if not pid or not ds_id:
            QMessageBox.warning(self, "Missing Selection", "Select an active project and dataset.")
            return
        if self._active_token is not None:
            QMessageBox.information(self, "Busy", "A prediction run is already active.")
            return

        prov = self._active_vision_provider()
        default_mid = DEFAULT_GEMINI_MODEL_ID if prov == "gemini" else DEFAULT_GPT_MODEL_ID
        mode = str(self.mode_combo.currentData() or CombinedPredictionMode.GPT_YOLO_SAM.value)
        yolo_id = self.yolo_combo.currentData()
        sam_id = self.sam_combo.currentData()
        gpt_model = self.gpt_model_combo.currentText().strip() or default_mid
        target_ids = [self._current_target_id] if (self.chk_selected_only.isChecked() and self._current_target_id) else None

        token = CancellationToken()
        self._active_token = token
        self.btn_run_predict.setEnabled(False)
        self.btn_cancel_predict.setEnabled(True)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat(f"Starting {mode} ({prov})...")

        worker = FunctionWorker(
            self.ctx.combined_predictor.run_prediction,
            project_id=pid,
            dataset_id=str(ds_id),
            mode=mode,
            yolo_model_id=str(yolo_id) if yolo_id else None,
            sam_model_id=str(sam_id) if sam_id else None,
            gpt_model_id=gpt_model,
            target_image_ids=target_ids,
            confidence_threshold=float(self.conf_spin.value()),
            iou_threshold=float(self.iou_spin.value()),
            match_yolo_to_reference_classes=self.chk_match_yolo_classes.isChecked(),
            token=token,
            pass_progress=True,
            vision_provider=prov,
        )
        worker.signals.progress.connect(self._on_predict_progress)
        worker.signals.result.connect(self._on_predict_done)
        worker.signals.error.connect(self._on_predict_error)
        worker.signals.cancelled.connect(self._on_predict_cancelled)
        worker.signals.finished.connect(self._on_predict_finished)
        self.ctx.thread_pool.start(worker)

    def _on_predict_progress(self, cur: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(cur)
        self.progress_bar.setFormat(msg)

    def _on_predict_done(self, summary: CombinedBatchSummary) -> None:
        self._last_summary = summary
        if summary.reference_knowledge is not None:
            self._display_reference_knowledge(summary.reference_knowledge)
        self._load_dataset_items()
        self._refresh_gpt_status()
        if self.ctx.active_project_id:
            self.ctx.signals.annotations_updated.emit(self.ctx.active_project_id)
            self.ctx.signals.projects_updated.emit()
        self.progress_bar.setFormat(
            f"Done ({summary.mode}): {summary.processed_images} imgs, {summary.annotations_created} anns, {summary.sam_masks_generated} SAM masks"
        )

    def _on_predict_error(self, err: str) -> None:
        QMessageBox.warning(self, "Prediction Failed", sanitize_secrets(err.splitlines()[0] if err else "Unknown error"))
        self.progress_bar.setFormat("Error")

    def _on_predict_cancelled(self) -> None:
        self.progress_bar.setFormat("Cancelled")

    def _on_predict_finished(self) -> None:
        self._active_token = None
        self.btn_run_predict.setEnabled(True)
        self.btn_cancel_predict.setEnabled(False)
        self.progress_bar.setRange(0, 100)

    def _cancel_active(self) -> None:
        if self._active_token is not None:
            self._active_token.cancel()

    def _on_target_selected(self) -> None:
        tid = self.target_combo.currentData()
        self._current_target_id = str(tid) if tid else None
        if not self._current_target_id:
            self.orig_preview_lbl.clear()
            self.orig_preview_lbl.setText("No target image selected")
            self.pred_preview_lbl.clear()
            self.pred_preview_lbl.setText("No prediction preview")
            self.pred_table.setRowCount(0)
            self._current_target_anns = []
            return

        im = self.ctx.dataset_manager.image_repo.get(self._current_target_id)
        if im is None:
            return
        bgr = load_image_bgr(Path(im.file_path))
        if bgr is not None:
            self.orig_preview_lbl.setPixmap(_bgr_to_pixmap(bgr, 430, 260))

        anns = self.ctx.review_engine.get_image_annotations(im.id, include_rejected=True)
        self._current_target_anns = anns
        if bgr is not None:
            vis = render_annotated_preview(bgr, [a for a in anns if a.review_status != ReviewStatus.REJECTED.value], show_labels=True)
            self.pred_preview_lbl.setPixmap(_bgr_to_pixmap(vis, 430, 260))

        self.pred_table.setRowCount(len(anns))
        for r, a in enumerate(anns):
            meta = a.metadata or {}
            cls_item = QTableWidgetItem(a.class_name)
            cls_item.setData(Qt.ItemDataRole.UserRole, a.id)
            conf_txt = f"{a.confidence:.2f}" if a.confidence is not None else "--"
            if meta.get("uncertainty_level"):
                conf_txt += f" ({meta['uncertainty_level']})"
            geom_txt = "poly+mask" if a.polygon else "bbox"
            reason_txt = str(meta.get("reason") or meta.get("description") or "").strip()
            self.pred_table.setItem(r, 0, cls_item)
            self.pred_table.setItem(r, 1, QTableWidgetItem(conf_txt))
            self.pred_table.setItem(r, 2, QTableWidgetItem(geom_txt))
            self.pred_table.setItem(r, 3, QTableWidgetItem(a.provider_type))
            self.pred_table.setItem(r, 4, QTableWidgetItem(a.review_status))
            self.pred_table.setItem(r, 5, QTableWidgetItem(reason_txt))

    def _selected_ann(self) -> AnnotationRecord | None:
        row = self.pred_table.currentRow()
        if row < 0 or row >= len(self._current_target_anns):
            return None
        return self._current_target_anns[row]

    def accept_selected_prediction(self) -> None:
        ann = self._selected_ann()
        if ann is None:
            return
        self.ctx.review_engine.approve_annotation(ann.id)
        self._on_target_selected()

    def reject_selected_prediction(self) -> None:
        ann = self._selected_ann()
        if ann is None:
            return
        self.ctx.review_engine.reject_annotation(ann.id)
        self._on_target_selected()

    def accept_all_on_target(self) -> None:
        if not self._current_target_id:
            return
        self.ctx.review_engine.approve_all_pending_for_image(self._current_target_id)
        self._on_target_selected()

    def edit_selected_prediction(self, show_dialog: bool = True) -> None:
        ann = self._selected_ann()
        if ann is None or not self._current_target_id or not self.ctx.active_project_id:
            return
        im = self.ctx.dataset_manager.image_repo.get(self._current_target_id)
        if im is None:
            return
        classes = self.ctx.class_manager.list_classes(self.ctx.active_project_id)
        class_names = [c.name for c in classes]
        if show_dialog:
            dlg = EditPredictionDialog(ann, class_names, im.width, im.height, parent=self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            new_cls, new_box = dlg.values()
        else:
            new_cls, new_box = ann.class_name, ann.bbox or [0.0, 0.0, float(im.width), float(im.height)]

        cls_obj = next((c for c in classes if c.name == new_cls), None)
        self.ctx.review_engine.update_annotation(
            annotation_id=ann.id,
            bbox=new_box,
            class_id=cls_obj.id if cls_obj else ann.class_id,
            class_index=cls_obj.class_index if cls_obj else ann.class_index,
            class_name=new_cls,
        )
        self._on_target_selected()

    def _open_studio(self) -> None:
        if self.on_open_studio_cb is not None:
            self.on_open_studio_cb()

    def _quick_export_dialog(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        if not pid or not ds_id:
            QMessageBox.information(self, "Select Dataset", "Select an active project and dataset first.")
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Choose Export Output Directory")
        if not out_dir:
            return
        fmt = str(self.export_format_combo.currentData() or "yolo_segmentation")
        try:
            _rec, rep = self.ctx.export_engine.export_dataset(
                project_id=pid,
                dataset_id=str(ds_id),
                format_name=fmt,
                output_dir=Path(out_dir),
            )
            QMessageBox.information(
                self,
                "Export Complete",
                f"Format: {fmt}\nImages exported: {rep.exported_images}\nAnnotations exported: {rep.exported_annotations}\nPath: {out_dir}",
            )
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Export Failed", str(exc))
