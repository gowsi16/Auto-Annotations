"""Auto-Annotation Pipelines Configuration & Job Launch UI."""

from __future__ import annotations

import json
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import ImageStatus, TaskType
from app.core.context import AppContext
from app.core.exceptions import AutoAnnotationsError
from app.modules.gpt_vision.gpt_cost_tracker import BatchCostEstimate, GptCostTracker
from app.modules.gpt_vision.gpt_settings import DEFAULT_GPT_MODEL_ID, VALID_DETAIL_LEVELS
from app.modules.model_adapters.base import AdapterType
from app.ui.theme import COLORS
from app.ui.widgets.common import PageHeader

PROVIDER_MODES: tuple[tuple[str, str], ...] = (
    ("yolo_detection", "YOLO Detection"),
    ("yolo_segmentation", "YOLO Segmentation"),
    ("gpt_detection", "GPT Vision Detection"),
    ("gpt_sam2_segmentation", "GPT + SAM2 Segmentation"),
)


class ImageSelectionDialog(QDialog):
    """Multi-select dialog allowing users to pick exact dataset images for a GPT/AI batch."""

    def __init__(
        self,
        images: list,
        preselected_ids: set[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select Dataset Images for Batch")
        self.setMinimumSize(460, 420)
        layout = QVBoxLayout(self)
        info = QLabel("Check the specific images to include in this batch prediction run:")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.list_widget = QListWidget()
        pre = preselected_ids or set()
        for im in images:
            item = QListWidgetItem(f"{im.file_name} [{im.annotation_status}] ({im.width}x{im.height})")
            item.setData(Qt.ItemDataRole.UserRole, im.id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if (not pre or im.id in pre) else Qt.CheckState.Unchecked)
            self.list_widget.addItem(item)
        layout.addWidget(self.list_widget, stretch=1)

        btn_row = QHBoxLayout()
        all_btn = QPushButton("Select All")
        none_btn = QPushButton("Clear All")
        all_btn.clicked.connect(lambda: self._set_all(Qt.CheckState.Checked))
        none_btn.clicked.connect(lambda: self._set_all(Qt.CheckState.Unchecked))
        btn_row.addWidget(all_btn)
        btn_row.addWidget(none_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _set_all(self, state: Qt.CheckState) -> None:
        for i in range(self.list_widget.count()):
            self.list_widget.item(i).setCheckState(state)

    def selected_ids(self) -> list[str]:
        out: list[str] = []
        for i in range(self.list_widget.count()):
            it = self.list_widget.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                out.append(str(it.data(Qt.ItemDataRole.UserRole)))
        return out


class GptBatchConfirmDialog(QDialog):
    """Explicit chargeable API confirmation modal before sending images to OpenAI."""

    def __init__(
        self,
        estimate: BatchCostEstimate,
        selected_classes: list[str],
        sam2_name: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Confirm GPT Vision API Batch")
        self.setMinimumWidth(500)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        warn = QLabel("Chargeable OpenAI API Notice")
        warn.setObjectName("SectionTitle")
        warn.setStyleSheet(f"color: {COLORS['accent']}; font-size: 14px; font-weight: 700;")
        layout.addWidget(warn)

        details = [
            f"• Images selected for API upload: {estimate.image_count}",
            f"• OpenAI GPT Model: {estimate.model_name}",
            f"• Image detail level: {estimate.detail_level}",
            f"• Allowed project classes ({len(selected_classes)}): {', '.join(selected_classes) or '(None)'}",
        ]
        if sam2_name:
            details.append(f"• Mask generation refiner: {sam2_name} (local SAM2 on candidate boxes)")
        details.append("")
        details.append(estimate.chargeable_notice)
        details.append(estimate.estimate_note)
        details.append("")
        details.append("Predictions remain PENDING_REVIEW and require human approval before becoming Ground Truth.")

        body = QLabel("\n".join(details))
        body.setWordWrap(True)
        layout.addWidget(body)

        buttons = QDialogButtonBox()
        confirm_btn = buttons.addButton("Confirm & Start API Batch", QDialogButtonBox.ButtonRole.AcceptRole)
        confirm_btn.setObjectName("PrimaryButton")
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class PipelinesPage(QWidget):
    """Configure auto-annotation pipelines and launch batch jobs."""

    def __init__(
        self,
        ctx: AppContext,
        on_launch_job_cb: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.on_launch_job_cb = on_launch_job_cb
        self._selected_pipeline_id: str | None = None
        self._selected_image_ids: list[str] = []
        self._build_ui()
        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.projects_updated.connect(self.refresh)
        self.ctx.signals.models_updated.connect(self.refresh)
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.ctx.signals.settings_updated.connect(self._sync_gpt_defaults_from_settings)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = PageHeader(
            "Auto-Annotation Pipelines",
            "Bind models, class-specific thresholds, NMS, duplicate suppression, and optional SAM2/MobileSAM refinement.",
        )
        new_btn = QPushButton("+ New Pipeline")
        new_btn.clicked.connect(self._reset_form)
        run_btn = QPushButton("Launch Auto-Annotation Job")
        run_btn.setObjectName("PrimaryButton")
        run_btn.clicked.connect(lambda: self._launch_job(confirm_gpt=True))
        header.actions_layout.addWidget(new_btn)
        header.actions_layout.addWidget(run_btn)
        root.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Saved Pipelines
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_lbl = QLabel("Saved Project Pipelines")
        left_lbl.setObjectName("SectionTitle")
        self.pipeline_list = QListWidget()
        self.pipeline_list.currentItemChanged.connect(self._on_pipeline_selected)
        del_btn = QPushButton("Delete Selected")
        del_btn.setObjectName("DangerButton")
        del_btn.clicked.connect(self._delete_pipeline)
        left_layout.addWidget(left_lbl)
        left_layout.addWidget(self.pipeline_list, stretch=1)
        left_layout.addWidget(del_btn)

        # Right: Scrollable Pipeline Builder Form
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_outer = QVBoxLayout(right_card)
        right_outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll_inner = QWidget()
        right_layout = QVBoxLayout(scroll_inner)
        right_layout.setContentsMargins(16, 14, 16, 14)
        right_layout.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(9)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g., Standard Detection + SAM2 Refine or GPT + SAM2")
        self.provider_mode_combo = QComboBox()
        for key, label in PROVIDER_MODES:
            self.provider_mode_combo.addItem(label, key)
        self.provider_mode_combo.currentIndexChanged.connect(self._on_provider_mode_changed)

        self.dataset_combo = QComboBox()
        self.task_combo = QComboBox()
        self.task_combo.addItems([TaskType.DETECTION.value, TaskType.SEGMENTATION.value])
        self.primary_model_combo = QComboBox()
        self.primary_model_combo.currentIndexChanged.connect(self._on_primary_model_changed)
        self.sam_model_combo = QComboBox()

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        self.batch_spin.setValue(self.ctx.config.default_batch_size)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.0, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)

        self.nms_spin = QDoubleSpinBox()
        self.nms_spin.setRange(0.05, 0.99)
        self.nms_spin.setSingleStep(0.05)
        self.nms_spin.setValue(0.45)

        self.dup_spin = QDoubleSpinBox()
        self.dup_spin.setRange(0.10, 0.99)
        self.dup_spin.setSingleStep(0.05)
        self.dup_spin.setValue(0.85)

        self.agnostic_nms_chk = QCheckBox("Class-agnostic NMS")
        self.skip_approved_chk = QCheckBox("Skip already human-approved images")
        self.skip_approved_chk.setChecked(True)
        self.skip_ref_chk = QCheckBox("Skip Verified Reference Ground Truth images (annotate remaining only)")
        self.skip_ref_chk.setChecked(True)
        self.auto_cls_chk = QCheckBox("Auto-register unmapped model classes into project")
        self.auto_cls_chk.setChecked(True)

        self.per_class_edit = QPlainTextEdit()
        self.per_class_edit.setMaximumHeight(80)
        self.per_class_edit.setPlaceholderText('Optional per-class thresholds JSON, e.g. {"defect": 0.40}')
        self.per_class_edit.setPlainText("{}")
        self.per_class_edit.setStyleSheet('font-family: "Consolas", monospace; font-size: 12px;')

        form.addRow("Pipeline Name *", self.name_edit)
        form.addRow("Prediction Provider *", self.provider_mode_combo)
        form.addRow("Target Dataset *", self.dataset_combo)
        form.addRow("Task Type", self.task_combo)
        form.addRow("Primary Model *", self.primary_model_combo)
        form.addRow("SAM Refiner (Optional)", self.sam_model_combo)
        form.addRow("Batch Size", self.batch_spin)
        form.addRow("Default Confidence", self.conf_spin)
        form.addRow("NMS IoU Threshold", self.nms_spin)
        form.addRow("Duplicate IoU Threshold", self.dup_spin)
        form.addRow("Per-Class Confidences", self.per_class_edit)
        form.addRow("Options", self.agnostic_nms_chk)
        form.addRow("", self.skip_approved_chk)
        form.addRow("", self.skip_ref_chk)
        form.addRow("", self.auto_cls_chk)

        # GPT Vision API Batch Controls Card
        self.gpt_group = QFrame()
        self.gpt_group.setObjectName("Card")
        gpt_form = QFormLayout(self.gpt_group)
        gpt_form.setContentsMargins(12, 10, 12, 10)
        gpt_form.setSpacing(8)
        gpt_title = QLabel("GPT Vision Provider & Batch Controls")
        gpt_title.setObjectName("SectionTitle")

        self.gpt_model_edit = QLineEdit(DEFAULT_GPT_MODEL_ID)
        self.gpt_detail_combo = QComboBox()
        self.gpt_detail_combo.addItems(list(VALID_DETAIL_LEVELS))
        self.gpt_max_batch_spin = QSpinBox()
        self.gpt_max_batch_spin.setRange(1, 100)
        self.gpt_max_batch_spin.setValue(10)
        self.gpt_timeout_spin = QSpinBox()
        self.gpt_timeout_spin.setRange(5, 600)
        self.gpt_timeout_spin.setSuffix(" s")
        self.gpt_timeout_spin.setValue(60)
        self.gpt_retry_spin = QSpinBox()
        self.gpt_retry_spin.setRange(0, 6)
        self.gpt_retry_spin.setValue(2)
        self.gpt_instructions_edit = QPlainTextEdit()
        self.gpt_instructions_edit.setMaximumHeight(64)
        self.gpt_instructions_edit.setPlaceholderText(
            "Optional GPT Vision prompt instructions (never hardcodes classes; always uses checked project classes below)"
        )

        self.gpt_classes_list = QListWidget()
        self.gpt_classes_list.setMaximumHeight(95)

        scope_row = QHBoxLayout()
        self.batch_scope_combo = QComboBox()
        self.batch_scope_combo.addItem("All Eligible Images", "all")
        self.batch_scope_combo.addItem("First N Eligible (Max Batch Cap)", "capped")
        self.batch_scope_combo.addItem("Selected Specific Images...", "picked")
        self.pick_images_btn = QPushButton("Choose Images...")
        self.pick_images_btn.clicked.connect(self._choose_batch_images)
        self.pick_count_lbl = QLabel("All eligible selected")
        self.pick_count_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 11px;")
        scope_row.addWidget(self.batch_scope_combo, stretch=1)
        scope_row.addWidget(self.pick_images_btn)

        gpt_form.addRow(gpt_title)
        gpt_form.addRow("GPT Model ID", self.gpt_model_edit)
        gpt_form.addRow("Image Detail Level", self.gpt_detail_combo)
        gpt_form.addRow("Max Images / Batch", self.gpt_max_batch_spin)
        gpt_form.addRow("Request Timeout", self.gpt_timeout_spin)
        gpt_form.addRow("Retry Count", self.gpt_retry_spin)
        gpt_form.addRow("Prompt Instructions", self.gpt_instructions_edit)
        gpt_form.addRow("Target Project Classes", self.gpt_classes_list)
        gpt_form.addRow("Image Batch Scope", scope_row)
        gpt_form.addRow("", self.pick_count_lbl)
        self.gpt_group.setVisible(False)

        save_btn = QPushButton("Save Pipeline Profile")
        save_btn.setObjectName("SuccessButton")
        save_btn.clicked.connect(self._save_pipeline)

        right_layout.addLayout(form)
        right_layout.addWidget(self.gpt_group)
        right_layout.addWidget(save_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        right_layout.addStretch(1)

        scroll.setWidget(scroll_inner)
        right_outer.addWidget(scroll)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([270, 740])
        root.addWidget(splitter, stretch=1)
        self._sync_gpt_defaults_from_settings()

    def _sync_gpt_defaults_from_settings(self) -> None:
        g = self.ctx.gpt_settings_manager.load()
        self.gpt_model_edit.setText(g.model_id)
        d_idx = self.gpt_detail_combo.findText(g.detail_level)
        if d_idx >= 0:
            self.gpt_detail_combo.setCurrentIndex(d_idx)
        self.gpt_max_batch_spin.setValue(g.max_images_per_batch)
        self.gpt_timeout_spin.setValue(int(g.request_timeout_sec))
        self.gpt_retry_spin.setValue(g.retry_count)
        if not self.gpt_instructions_edit.toPlainText().strip() and g.custom_instructions:
            self.gpt_instructions_edit.setPlainText(g.custom_instructions)

    def _selected_model_adapter(self) -> str:
        mid = self.primary_model_combo.currentData()
        if not mid:
            return ""
        try:
            return self.ctx.model_registry.get_model(str(mid)).adapter_type
        except Exception:
            return ""

    def _on_provider_mode_changed(self) -> None:
        mode = str(self.provider_mode_combo.currentData() or "")
        all_models = self.ctx.model_registry.list_models()
        target_adapter = {
            "yolo_detection": AdapterType.YOLO_DETECTION.value,
            "yolo_segmentation": AdapterType.YOLO_SEGMENTATION.value,
            "gpt_detection": AdapterType.GPT_VISION.value,
            "gpt_sam2_segmentation": AdapterType.GPT_VISION.value,
        }.get(mode, "")

        if target_adapter:
            for i in range(self.primary_model_combo.count()):
                mid = self.primary_model_combo.itemData(i)
                matched = next((m for m in all_models if m.id == mid and m.adapter_type == target_adapter), None)
                if matched is not None:
                    self.primary_model_combo.setCurrentIndex(i)
                    break

        if mode in {"yolo_segmentation", "gpt_sam2_segmentation"}:
            t_idx = self.task_combo.findText(TaskType.SEGMENTATION.value)
        else:
            t_idx = self.task_combo.findText(TaskType.DETECTION.value)
        if t_idx >= 0:
            self.task_combo.setCurrentIndex(t_idx)

        if mode == "gpt_sam2_segmentation":
            # Prefer a SAM2 refiner if currently None
            if self.sam_model_combo.currentData() is None:
                for i in range(self.sam_model_combo.count()):
                    if self.sam_model_combo.itemData(i) is not None:
                        self.sam_model_combo.setCurrentIndex(i)
                        break
        elif mode == "gpt_detection":
            self.sam_model_combo.setCurrentIndex(0)

        self._on_primary_model_changed()

    def _on_primary_model_changed(self) -> None:
        is_gpt = self._selected_model_adapter() == AdapterType.GPT_VISION.value
        self.gpt_group.setVisible(is_gpt)

    def _choose_batch_images(self) -> None:
        ds_id = self.dataset_combo.currentData()
        if not ds_id:
            return
        imgs = self.ctx.dataset_manager.image_repo.list_by_dataset(str(ds_id))
        dlg = ImageSelectionDialog(imgs, preselected_ids=set(self._selected_image_ids), parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._selected_image_ids = dlg.selected_ids()
            p_idx = self.batch_scope_combo.findData("picked")
            if p_idx >= 0:
                self.batch_scope_combo.setCurrentIndex(p_idx)
            self.pick_count_lbl.setText(f"{len(self._selected_image_ids)} specific image(s) picked")

    def refresh(self) -> None:
        prev_ds = self.dataset_combo.currentData()
        prev_primary = self.primary_model_combo.currentData()
        prev_sam = self.sam_model_combo.currentData()

        pid = self.ctx.active_project_id
        self.pipeline_list.blockSignals(True)
        self.primary_model_combo.blockSignals(True)
        self.pipeline_list.clear()
        self.dataset_combo.clear()
        self.primary_model_combo.clear()
        self.sam_model_combo.clear()
        self.gpt_classes_list.clear()
        self.sam_model_combo.addItem("(None — No SAM Refinement)", None)

        all_models = self.ctx.model_registry.list_models()
        for m in all_models:
            if m.adapter_type in {AdapterType.SAM2.value, AdapterType.MOBILE_SAM.value}:
                self.sam_model_combo.addItem(f"{m.name} ({m.adapter_type})", m.id)
            else:
                self.primary_model_combo.addItem(f"{m.name} [{m.adapter_type}/{m.task_type}]", m.id)

        if pid:
            for ds in self.ctx.dataset_manager.list_datasets(pid):
                self.dataset_combo.addItem(f"{ds.name} (v{ds.version} • {ds.image_count} imgs)", ds.id)
            for pl in self.ctx.annotation_engine.list_pipelines(pid):
                item = QListWidgetItem(f"{pl.name} [{pl.task_type}]")
                item.setData(Qt.ItemDataRole.UserRole, pl.id)
                self.pipeline_list.addItem(item)
            for cls_def in self.ctx.class_manager.list_classes(pid):
                c_item = QListWidgetItem(cls_def.name)
                c_item.setFlags(c_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                c_item.setCheckState(Qt.CheckState.Checked)
                self.gpt_classes_list.addItem(c_item)

        if prev_ds is not None:
            self._set_combo_by_data(self.dataset_combo, prev_ds)
        if prev_primary is not None:
            self._set_combo_by_data(self.primary_model_combo, prev_primary)
        if prev_sam is not None:
            self._set_combo_by_data(self.sam_model_combo, prev_sam)

        self.primary_model_combo.blockSignals(False)
        self.pipeline_list.blockSignals(False)
        self._on_primary_model_changed()

    def _reset_form(self) -> None:
        self._selected_pipeline_id = None
        self.pipeline_list.clearSelection()
        self.name_edit.clear()
        self.per_class_edit.setPlainText("{}")

    def _on_pipeline_selected(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if not current:
            return
        pl_id = str(current.data(Qt.ItemDataRole.UserRole))
        pl = self.ctx.annotation_engine.pipeline_repo.get(pl_id)
        if not pl:
            return
        self._selected_pipeline_id = pl.id
        self.name_edit.setText(pl.name)
        t_idx = self.task_combo.findText(pl.task_type)
        if t_idx >= 0:
            self.task_combo.setCurrentIndex(t_idx)
        self._set_combo_by_data(self.primary_model_combo, pl.model_id)
        self._set_combo_by_data(self.sam_model_combo, pl.refinement_model_id)

        cfg = pl.config or {}
        if cfg.get("provider_mode"):
            self._set_combo_by_data(self.provider_mode_combo, cfg.get("provider_mode"))
        self.batch_spin.setValue(int(cfg.get("batch_size", 8)))
        self.conf_spin.setValue(float(cfg.get("confidence_thresholds", {}).get("default", 0.25)))
        self.per_class_edit.setPlainText(json.dumps(cfg.get("confidence_thresholds", {}).get("per_class", {}), indent=2))
        pp = cfg.get("post_processing", {})
        self.nms_spin.setValue(float(pp.get("nms_iou_threshold", 0.45)))
        self.dup_spin.setValue(float(pp.get("duplicate_iou_threshold", 0.85)))
        self.agnostic_nms_chk.setChecked(bool(pp.get("class_agnostic_nms", False)))
        self.skip_approved_chk.setChecked(bool(cfg.get("skip_existing_approved", True)))
        self.skip_ref_chk.setChecked(bool(cfg.get("skip_verified_reference", True)))
        self.auto_cls_chk.setChecked(bool(cfg.get("auto_register_classes", True)))
        if "gpt" in cfg:
            g = cfg["gpt"]
            self.gpt_model_edit.setText(str(g.get("model_id", DEFAULT_GPT_MODEL_ID)))
            d_idx = self.gpt_detail_combo.findText(str(g.get("detail_level", "auto")))
            if d_idx >= 0:
                self.gpt_detail_combo.setCurrentIndex(d_idx)
            self.gpt_max_batch_spin.setValue(int(g.get("max_images_per_batch", 10)))
            self.gpt_timeout_spin.setValue(int(float(g.get("request_timeout_sec", 60.0))))
            self.gpt_retry_spin.setValue(int(g.get("retry_count", 2)))
            self.gpt_instructions_edit.setPlainText(str(g.get("custom_instructions", "")))
        self._on_primary_model_changed()

    def _collect_config(self) -> dict:
        raw_pc = self.per_class_edit.toPlainText().strip() or "{}"
        per_class = json.loads(raw_pc)
        if not isinstance(per_class, dict):
            raise ValueError("Per-class thresholds must be a JSON dictionary.")

        selected_classes: list[str] = []
        for i in range(self.gpt_classes_list.count()):
            it = self.gpt_classes_list.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                selected_classes.append(it.text().strip())

        is_gpt = self._selected_model_adapter() == AdapterType.GPT_VISION.value
        cfg: dict = {
            "provider_mode": str(self.provider_mode_combo.currentData() or ""),
            "task_type": self.task_combo.currentText(),
            "batch_size": int(self.batch_spin.value()),
            "skip_existing_approved": self.skip_approved_chk.isChecked(),
            "skip_verified_reference": self.skip_ref_chk.isChecked(),
            "auto_register_classes": False if is_gpt else self.auto_cls_chk.isChecked(),
            "refinement_model_id": self.sam_model_combo.currentData(),
            "confidence_thresholds": {
                "default": float(self.conf_spin.value()),
                "per_class": per_class,
            },
            "post_processing": {
                "nms_enabled": True,
                "nms_iou_threshold": float(self.nms_spin.value()),
                "class_agnostic_nms": self.agnostic_nms_chk.isChecked(),
                "duplicate_removal_enabled": True,
                "duplicate_iou_threshold": float(self.dup_spin.value()),
            },
        }
        if is_gpt:
            cfg["selected_classes"] = selected_classes
            cfg["gpt"] = {
                "model_id": self.gpt_model_edit.text().strip() or DEFAULT_GPT_MODEL_ID,
                "detail_level": self.gpt_detail_combo.currentText(),
                "max_images_per_batch": int(self.gpt_max_batch_spin.value()),
                "request_timeout_sec": float(self.gpt_timeout_spin.value()),
                "retry_count": int(self.gpt_retry_spin.value()),
                "custom_instructions": self.gpt_instructions_edit.toPlainText().strip(),
            }
        return cfg

    def _save_pipeline(self) -> None:
        if not self.ctx.active_project_id:
            QMessageBox.information(self, "Select Project", "Select or create a project first.")
            return
        try:
            cfg = self._collect_config()
            name = self.name_edit.text().strip() or f"Pipeline_{self.task_combo.currentText()}"
            model_id = self.primary_model_combo.currentData()
            ref_id = self.sam_model_combo.currentData()
            if self._selected_pipeline_id:
                pl = self.ctx.annotation_engine.pipeline_repo.get(self._selected_pipeline_id)
                if pl:
                    pl.name = name
                    pl.model_id = model_id
                    pl.refinement_model_id = ref_id
                    pl.task_type = self.task_combo.currentText()
                    pl.config = cfg
                    self.ctx.annotation_engine.update_pipeline(pl)
            else:
                pl = self.ctx.annotation_engine.create_pipeline(
                    project_id=self.ctx.active_project_id,
                    name=name,
                    model_id=model_id,
                    refinement_model_id=ref_id,
                    task_type=self.task_combo.currentText(),
                    config=cfg,
                )
                self._selected_pipeline_id = pl.id
            self.refresh()
            QMessageBox.information(self, "Saved", f"Pipeline '{name}' saved.")
        except Exception as exc:
            QMessageBox.warning(self, "Save Failed", str(exc))

    def _delete_pipeline(self) -> None:
        if self._selected_pipeline_id:
            self.ctx.annotation_engine.delete_pipeline(self._selected_pipeline_id)
            self._reset_form()
            self.refresh()

    def _resolve_batch_image_ids(self, dataset_id: str, cfg: dict) -> list[str]:
        """Compute eligible image IDs respecting reference GT, approved skip, scope, and max batch cap."""
        images = self.ctx.dataset_manager.image_repo.list_by_dataset(dataset_id)
        skip_approved = bool(cfg.get("skip_existing_approved", True))
        skip_ref = bool(cfg.get("skip_verified_reference", True))
        scope = str(self.batch_scope_combo.currentData() or "all")
        if scope == "picked" and self._selected_image_ids:
            sel_set = set(self._selected_image_ids)
            images = [im for im in images if im.id in sel_set]
        eligible = [
            im
            for im in images
            if not (skip_ref and im.is_verified_ground_truth)
            and not (skip_approved and im.annotation_status == ImageStatus.APPROVED.value)
        ]
        if not eligible:
            eligible = [im for im in images if not (skip_ref and im.is_verified_ground_truth)]
        if scope == "capped":
            cap = int((cfg.get("gpt") or {}).get("max_images_per_batch", cfg.get("batch_size", 10)))
            eligible = eligible[: max(1, cap)]
        return [im.id for im in eligible]

    def _launch_job(self, *, confirm_gpt: bool = True) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        model_id = self.primary_model_combo.currentData()
        if not pid or not ds_id or not model_id:
            QMessageBox.warning(self, "Missing Selection", "Ensure an active project, dataset, and primary model are selected.")
            return
        try:
            cfg = self._collect_config()
            model_rec = self.ctx.model_registry.get_model(str(model_id))
            if model_rec.adapter_type == AdapterType.GPT_VISION.value:
                if not self.ctx.gpt_settings_manager.has_api_key():
                    QMessageBox.warning(
                        self,
                        "OpenAI API Key Required",
                        "No OpenAI API key is configured. Open Settings -> OpenAI / GPT Vision API Configuration first.",
                    )
                    return
                selected_classes = list(cfg.get("selected_classes") or [])
                if not selected_classes:
                    QMessageBox.warning(
                        self,
                        "Project Classes Required",
                        "Select at least one active project class for GPT Vision detection.",
                    )
                    return
                if self.task_combo.currentText() == TaskType.SEGMENTATION.value and not self.sam_model_combo.currentData():
                    QMessageBox.warning(
                        self,
                        "SAM2 Model Required for Segmentation",
                        "GPT Vision provides candidate bounding boxes, not pixel masks. "
                        "Select a SAM2 refiner model (GPT + SAM2 Segmentation) or switch Task Type to Detection.",
                    )
                    return

                target_ids = self._resolve_batch_image_ids(str(ds_id), cfg)
                if not target_ids:
                    QMessageBox.warning(self, "No Eligible Images", "No eligible non-Ground-Truth images match your batch scope.")
                    return
                cfg["selected_image_ids"] = target_ids

                gpt_info = cfg.get("gpt", {})
                estimate = GptCostTracker.estimate_batch_usage(
                    image_count=len(target_ids),
                    model_name=str(gpt_info.get("model_id", DEFAULT_GPT_MODEL_ID)),
                    detail_level=str(gpt_info.get("detail_level", "auto")),
                )
                sam_name = None
                if self.sam_model_combo.currentData():
                    sam_name = self.sam_model_combo.currentText()
                if confirm_gpt:
                    dlg = GptBatchConfirmDialog(
                        estimate=estimate,
                        selected_classes=selected_classes,
                        sam2_name=sam_name,
                        parent=self,
                    )
                    if dlg.exec() != QDialog.DialogCode.Accepted:
                        return

            job = self.ctx.annotation_engine.create_job(
                project_id=pid,
                dataset_id=str(ds_id),
                model_id=str(model_id),
                pipeline_id=self._selected_pipeline_id,
                refinement_model_id=self.sam_model_combo.currentData(),
                task_type=self.task_combo.currentText(),
                config_snapshot=cfg,
            )
            self.ctx.signals.jobs_updated.emit()
            if self.on_launch_job_cb is not None:
                self.on_launch_job_cb(job.id)
        except (AutoAnnotationsError, Exception) as exc:
            QMessageBox.warning(self, "Job Creation Failed", str(exc))

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, target) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == target:
                combo.setCurrentIndex(i)
                return
