"""Auto-Annotation Pipelines Configuration & Job Launch UI."""

from __future__ import annotations

import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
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

from app.core.annotation_types import CombinedPredictionMode, ImageStatus, TaskType
from app.core.context import AppContext
from app.modules.model_adapters.base import AdapterType
from app.modules.post_processor.service import PostProcessConfig
from app.ui.widgets.common import PageHeader
from app.workers.base_worker import FunctionWorker

PROVIDER_MODES = (
    (CombinedPredictionMode.GPT_YOLO_SAM.value, "A. Qwen + YOLO + SAM"),
    (CombinedPredictionMode.YOLO_SAM.value, "B. YOLO + SAM"),
)


class PipelinesPage(QWidget):
    """Configure auto-annotation pipelines and launch batch jobs."""

    def __init__(
        self,
        ctx: AppContext,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._selected_pipeline_id: str | None = None
        self._build_ui()
        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.projects_updated.connect(self.refresh)
        self.ctx.signals.models_updated.connect(self.refresh)
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = PageHeader(
            "Auto-Annotation Pipelines",
            "Bind models, class-specific thresholds, NMS, duplicate suppression, and SAM refinement.",
        )
        new_btn = QPushButton("+ New Pipeline")
        new_btn.clicked.connect(self._reset_form)
        self.run_btn = QPushButton("Run Pipeline")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self._launch_job)
        header.actions_layout.addWidget(new_btn)
        header.actions_layout.addWidget(self.run_btn)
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
        self.name_edit.setPlaceholderText("e.g., Product Inspection")
        self.provider_mode_combo = QComboBox()
        for key, label in PROVIDER_MODES:
            self.provider_mode_combo.addItem(label, key)

        self.dataset_combo = QComboBox()
        self.task_combo = QComboBox()
        self.task_combo.addItem(TaskType.SEGMENTATION.value)
        self.primary_model_combo = QComboBox()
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
        form.addRow("SAM Model *", self.sam_model_combo)
        form.addRow("Batch Size", self.batch_spin)
        form.addRow("Default Confidence", self.conf_spin)
        form.addRow("NMS IoU Threshold", self.nms_spin)
        form.addRow("Duplicate IoU Threshold", self.dup_spin)
        form.addRow("Per-Class Confidences", self.per_class_edit)
        form.addRow("Options", self.agnostic_nms_chk)
        form.addRow("", self.skip_approved_chk)
        form.addRow("", self.auto_cls_chk)

        save_btn = QPushButton("Save Pipeline Profile")
        save_btn.setObjectName("SuccessButton")
        save_btn.clicked.connect(self._save_pipeline)

        right_layout.addLayout(form)
        right_layout.addWidget(save_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        right_layout.addStretch(1)

        scroll.setWidget(scroll_inner)
        right_outer.addWidget(scroll)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([270, 740])
        root.addWidget(splitter, stretch=1)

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
        self.sam_model_combo.addItem("(Select SAM Model)", None)

        all_models = self.ctx.model_registry.list_models()
        for m in all_models:
            if m.adapter_type in {AdapterType.SAM2.value, AdapterType.MOBILE_SAM.value}:
                self.sam_model_combo.addItem(f"{m.name} ({m.adapter_type})", m.id)
            elif m.adapter_type in {AdapterType.YOLO_DETECTION.value, AdapterType.YOLO_SEGMENTATION.value}:
                self.primary_model_combo.addItem(f"{m.name} [{m.adapter_type}/{m.task_type}]", m.id)

        if pid:
            for ds in self.ctx.dataset_manager.list_datasets(pid):
                self.dataset_combo.addItem(f"{ds.name} (v{ds.version} • {ds.image_count} imgs)", ds.id)
            for pl in self.ctx.annotation_engine.list_pipelines(pid):
                item = QListWidgetItem(f"{pl.name} [{pl.task_type}]")
                item.setData(Qt.ItemDataRole.UserRole, pl.id)
                self.pipeline_list.addItem(item)
        if prev_ds is not None:
            self._set_combo_by_data(self.dataset_combo, prev_ds)
        if prev_primary is not None:
            self._set_combo_by_data(self.primary_model_combo, prev_primary)
        if prev_sam is not None:
            self._set_combo_by_data(self.sam_model_combo, prev_sam)

        self.primary_model_combo.blockSignals(False)
        self.pipeline_list.blockSignals(False)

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
        mode = cfg.get("provider_mode") or cfg.get("method")
        if mode in {CombinedPredictionMode.GPT_YOLO_SAM.value, "ollama_yolo_sam"}:
            self.provider_mode_combo.setCurrentIndex(0)
        else:
            self.provider_mode_combo.setCurrentIndex(1)
        self.batch_spin.setValue(int(cfg.get("batch_size", 8)))
        self.conf_spin.setValue(float(cfg.get("confidence_thresholds", {}).get("default", 0.25)))
        self.per_class_edit.setPlainText(json.dumps(cfg.get("confidence_thresholds", {}).get("per_class", {}), indent=2))
        pp = cfg.get("post_processing", {})
        self.nms_spin.setValue(float(pp.get("nms_iou_threshold", 0.45)))
        self.dup_spin.setValue(float(pp.get("duplicate_iou_threshold", 0.85)))
        self.agnostic_nms_chk.setChecked(bool(pp.get("class_agnostic_nms", False)))
        self.skip_approved_chk.setChecked(bool(cfg.get("skip_existing_approved", True)))
        self.auto_cls_chk.setChecked(bool(cfg.get("auto_register_classes", True)))
    def _collect_config(self) -> dict:
        raw_pc = self.per_class_edit.toPlainText().strip() or "{}"
        per_class = json.loads(raw_pc)
        if not isinstance(per_class, dict):
            raise ValueError("Per-class thresholds must be a JSON dictionary.")

        cfg: dict = {
            "provider_mode": str(self.provider_mode_combo.currentData() or ""),
            "task_type": self.task_combo.currentText(),
            "batch_size": int(self.batch_spin.value()),
            "skip_existing_approved": self.skip_approved_chk.isChecked(),
            "skip_verified_reference": True,
            "auto_register_classes": self.auto_cls_chk.isChecked(),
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

    def _launch_job(self) -> None:
        pid = self.ctx.active_project_id
        dataset_id = self.dataset_combo.currentData()
        yolo_id = self.primary_model_combo.currentData()
        sam_id = self.sam_model_combo.currentData()
        if not pid or not dataset_id or not yolo_id or not sam_id:
            QMessageBox.warning(self, "Missing Selection", "Select a project, target dataset, YOLO model, and SAM model.")
            return
        targets = [
            image.id for image in self.ctx.dataset_manager.image_repo.list_by_dataset(dataset_id)
            if not image.is_reference and not image.is_verified_ground_truth and not image.is_corrupt
            and not (self.skip_approved_chk.isChecked() and image.annotation_status == ImageStatus.APPROVED.value)
        ]
        if not targets:
            QMessageBox.warning(self, "No Eligible Images", "No eligible target images were found.")
            return
        try:
            postprocess = PostProcessConfig.from_dict(self._collect_config())
        except (ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Invalid Pipeline Settings", str(exc))
            return
        self.run_btn.setEnabled(False)
        worker = FunctionWorker(
            self.ctx.combined_predictor.run_prediction,
            project_id=pid,
            dataset_id=dataset_id,
            mode=self.provider_mode_combo.currentData(),
            yolo_model_id=yolo_id,
            sam_model_id=sam_id,
            target_image_ids=targets,
            reference_dataset_id=self.ctx.active_reference_dataset_id,
            confidence_threshold=self.conf_spin.value(),
            iou_threshold=self.nms_spin.value(),
            batch_size=self.batch_spin.value(),
            vision_provider="ollama",
            postprocess_config=postprocess,
            match_yolo_to_reference_classes=not self.auto_cls_chk.isChecked(),
        )
        worker.signals.result.connect(self._on_prediction_done)
        worker.signals.error.connect(lambda error: QMessageBox.warning(self, "Prediction Failed", error.splitlines()[0]))
        worker.signals.finished.connect(lambda: self.run_btn.setEnabled(True))
        self.ctx.thread_pool.start(worker)

    def _on_prediction_done(self, summary) -> None:
        self.ctx.signals.jobs_updated.emit()
        self.ctx.signals.datasets_updated.emit(summary.project_id)
        QMessageBox.information(self, "Prediction Finished", f"Processed {summary.processed_images} image(s), with {summary.failed_images} failure(s).")

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, target) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == target:
                combo.setCurrentIndex(i)
                return
