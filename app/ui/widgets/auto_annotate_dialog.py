"""Reusable Auto-Annotate Unannotated Images dialog & background execution runner."""

from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import CombinedPredictionMode, ImageStatus
from app.core.context import AppContext
from app.database.models import ImageRecord
from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID
from app.modules.gpt_vision.combined_predictor import CombinedBatchSummary
from app.modules.gpt_vision.gpt_settings import DEFAULT_GPT_MODEL_ID, sanitize_secrets
from app.ui.theme import COLORS
from app.workers.base_worker import CancellationToken, FunctionWorker


class AutoAnnotateUnannotatedDialog(QDialog):
    """Configures AI auto-annotation for selected or all unannotated images in a dataset."""

    def __init__(
        self,
        ctx: AppContext,
        project_id: str,
        dataset_id: str,
        unannotated_images: list[ImageRecord],
        current_image: ImageRecord | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.unannotated_images = unannotated_images
        self.current_image = current_image

        self.setWindowTitle("Auto Annotate Unannotated Images")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        info_lbl = QLabel(
            f"Found {len(unannotated_images)} unannotated image(s) in the selected dataset."
        )
        info_lbl.setStyleSheet(f"color: {COLORS['cyan']}; font-weight: 600;")
        layout.addWidget(info_lbl)

        form = QFormLayout()
        form.setSpacing(8)

        self.scope_combo = QComboBox()
        if unannotated_images:
            self.scope_combo.addItem(
                f"All Unannotated Images ({len(unannotated_images)} imgs)",
                "all_unannotated",
            )
        if current_image is not None and not current_image.is_corrupt:
            self.scope_combo.addItem(
                f"Current Selected Image Only ({current_image.file_name})",
                "current",
            )

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("B. YOLO + SAM (Fast Local Detection + Masks)", CombinedPredictionMode.YOLO_SAM.value)
        self.mode_combo.addItem("A. Vision AI + YOLO + SAM (Reference-Guided)", CombinedPredictionMode.GPT_YOLO_SAM.value)
        self.mode_combo.addItem("C. Vision AI + SAM (Zero-Shot Reference Boxes + Masks)", CombinedPredictionMode.GPT_SAM.value)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.vision_provider_combo = QComboBox()
        self.vision_provider_combo.addItem("Google (Gemini Vision)", "gemini")
        self.vision_provider_combo.addItem("OpenAI (GPT Vision)", "openai")
        self.vision_provider_combo.currentIndexChanged.connect(self._on_provider_changed)

        self.vision_model_combo = QComboBox()
        self.vision_model_combo.setEditable(True)

        self.yolo_combo = QComboBox()
        for m in ctx.combined_predictor.list_available_yolo_models():
            self.yolo_combo.addItem(f"{m.name} ({m.task_type})", m.id)

        self.sam_combo = QComboBox()
        for m in ctx.combined_predictor.list_available_sam_models():
            self.sam_combo.addItem(f"{m.name} ({m.adapter_type})", m.id)

        thresh_row = QHBoxLayout()
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.25)
        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.10, 0.95)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setValue(0.45)
        thresh_row.addWidget(QLabel("Conf:"))
        thresh_row.addWidget(self.conf_spin)
        thresh_row.addWidget(QLabel("IoU:"))
        thresh_row.addWidget(self.iou_spin)
        thresh_row.addStretch(1)

        self.chk_filter_ref = QCheckBox("Filter YOLO labels to project/reference classes (uncheck for generic COCO YOLO)")
        self.chk_filter_ref.setChecked(True)

        # Smart default vision provider: prefer Gemini if gemini key ready, else OpenAI
        if not ctx.gemini_settings_manager.has_api_key() and ctx.gpt_settings_manager.has_api_key():
            idx = self.vision_provider_combo.findData("openai")
            if idx >= 0:
                self.vision_provider_combo.setCurrentIndex(idx)

        form.addRow("Target Scope", self.scope_combo)
        form.addRow("Prediction Mode", self.mode_combo)
        form.addRow("Vision Provider", self.vision_provider_combo)
        form.addRow("Vision Model", self.vision_model_combo)
        form.addRow("YOLO Model", self.yolo_combo)
        form.addRow("SAM Model", self.sam_combo)
        form.addRow("Thresholds", thresh_row)
        form.addRow("", self.chk_filter_ref)
        layout.addLayout(form)

        buttons = QDialogButtonBox()
        run_btn = buttons.addButton("Start Auto Annotate", QDialogButtonBox.ButtonRole.AcceptRole)
        run_btn.setObjectName("PrimaryButton")
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._on_provider_changed()
        self._on_mode_changed()

    def _on_provider_changed(self) -> None:
        prov = str(self.vision_provider_combo.currentData() or "gemini")
        self.vision_model_combo.clear()
        if prov == "gemini":
            cur = self.ctx.gemini_settings_manager.load().model_id
            for item in dict.fromkeys([cur, DEFAULT_GEMINI_MODEL_ID, "gemini-3.8-pro"]):
                self.vision_model_combo.addItem(item)
        else:
            cur = self.ctx.gpt_settings_manager.load().model_id
            for item in dict.fromkeys([cur, DEFAULT_GPT_MODEL_ID, "gpt-4.1"]):
                self.vision_model_combo.addItem(item)

    def _on_mode_changed(self) -> None:
        mode = str(self.mode_combo.currentData() or CombinedPredictionMode.YOLO_SAM.value)
        uses_vlm = mode != CombinedPredictionMode.YOLO_SAM.value
        uses_yolo = mode != CombinedPredictionMode.GPT_SAM.value
        self.vision_provider_combo.setEnabled(uses_vlm)
        self.vision_model_combo.setEnabled(uses_vlm)
        self.yolo_combo.setEnabled(uses_yolo)
        self.chk_filter_ref.setEnabled(mode == CombinedPredictionMode.YOLO_SAM.value)

    def params(self) -> dict[str, Any]:
        scope = str(self.scope_combo.currentData() or "all_unannotated")
        if scope == "current" and self.current_image is not None:
            target_ids = [self.current_image.id]
        else:
            target_ids = [im.id for im in self.unannotated_images]
        return {
            "project_id": self.project_id,
            "dataset_id": self.dataset_id,
            "mode": str(self.mode_combo.currentData()),
            "vision_provider": str(self.vision_provider_combo.currentData()),
            "gpt_model_id": self.vision_model_combo.currentText().strip(),
            "yolo_model_id": str(self.yolo_combo.currentData()) if self.yolo_combo.currentData() else None,
            "sam_model_id": str(self.sam_combo.currentData()) if self.sam_combo.currentData() else None,
            "target_image_ids": target_ids,
            "confidence_threshold": float(self.conf_spin.value()),
            "iou_threshold": float(self.iou_spin.value()),
            "match_yolo_to_reference_classes": self.chk_filter_ref.isChecked(),
        }


def launch_auto_annotate_unannotated(
    parent: QWidget,
    ctx: AppContext,
    project_id: str | None,
    dataset_id: str | None,
    current_image: ImageRecord | None = None,
    on_complete_cb: Callable[[CombinedBatchSummary], None] | None = None,
) -> None:
    """Open the Auto-Annotate Unannotated configuration dialog and run prediction on QThreadPool."""
    if not project_id or not dataset_id:
        QMessageBox.information(parent, "Select Dataset", "Select an active project and dataset first.")
        return

    all_imgs = [im for im in ctx.dataset_manager.list_images(dataset_id) if not im.is_corrupt]
    unannotated = [
        im
        for im in all_imgs
        if im.annotation_status == ImageStatus.UNANNOTATED.value and not im.is_verified_ground_truth
    ]
    if not unannotated and current_image is None:
        QMessageBox.information(parent, "No Unannotated Images", "No unannotated images found in this dataset.")
        return
    if not unannotated and current_image is not None:
        unannotated = [current_image]

    dlg = AutoAnnotateUnannotatedDialog(
        ctx=ctx,
        project_id=project_id,
        dataset_id=dataset_id,
        unannotated_images=unannotated,
        current_image=current_image,
        parent=parent,
    )
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return

    cfg = dlg.params()
    if not cfg.get("sam_model_id"):
        QMessageBox.warning(parent, "Missing SAM Model", "No SAM2 / MobileSAM model is available in Model Registry.")
        return

    token = CancellationToken()
    prog = QProgressDialog("Running auto-annotation on unannotated images...", "Cancel", 0, len(cfg["target_image_ids"]), parent)
    prog.setWindowTitle("Auto Annotating")
    prog.setWindowModality(Qt.WindowModality.WindowModal)
    prog.setMinimumDuration(0)
    prog.setValue(0)
    prog.canceled.connect(token.cancel)

    worker = FunctionWorker(
        ctx.combined_predictor.run_prediction,
        token=token,
        pass_progress=True,
        **cfg,
    )

    def _on_progress(cur: int, total: int, msg: str) -> None:
        if total > 0:
            prog.setMaximum(total)
            prog.setValue(cur)
        prog.setLabelText(msg)

    def _on_done(summary: CombinedBatchSummary) -> None:
        prog.close()
        ctx.signals.annotations_updated.emit(project_id)
        ctx.signals.datasets_updated.emit(project_id)
        ctx.signals.projects_updated.emit()
        if on_complete_cb is not None:
            on_complete_cb(summary)
        QMessageBox.information(
            parent,
            "Auto Annotation Complete",
            f"Processed: {summary.processed_images} image(s)\n"
            f"Created annotations: {summary.annotations_created}\n"
            f"SAM masks generated: {summary.sam_masks_generated}",
        )

    def _on_error(err: str) -> None:
        prog.close()
        QMessageBox.warning(parent, "Auto Annotation Failed", sanitize_secrets(err.splitlines()[0] if err else "Unknown error"))

    def _on_cancelled() -> None:
        prog.close()
        ctx.signals.annotations_updated.emit(project_id)
        ctx.signals.datasets_updated.emit(project_id)
        QMessageBox.information(parent, "Cancelled", "Auto annotation cancelled.")

    worker.signals.progress.connect(_on_progress)
    worker.signals.result.connect(_on_done)
    worker.signals.error.connect(_on_error)
    worker.signals.cancelled.connect(_on_cancelled)
    # Keep dialog reference alive cleanly until finished
    parent._auto_ann_prog_ref = prog  # type: ignore[attr-defined]
    ctx.thread_pool.start(worker)
