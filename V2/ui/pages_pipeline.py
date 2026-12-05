"""Annotation Engine, Seed Preparation, Training (R1/R2), and Active Learning pages for V2."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from active_learning.sampler import ActiveLearningEngine, SamplingWeights
from annotation.intelligence import AnnotationPipelineConfig
from app import V2ApplicationContext
from core.types import TaskType
from engines.sam.engine import SamRefinementCriteria
from training.trainer import TrainingConfig
from ui.widgets import AsyncTaskMixin, PageHeader


class AnnotationEnginePage(QWidget, AsyncTaskMixin):
    """4. Annotation Engine: YOLO proposals + SAM mask refinement + 3-tier categorization."""

    def __init__(self, ctx: V2ApplicationContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        hdr = PageHeader(
            "YOLO + SAM Annotation Intelligence Engine",
            "Run local YOLO detection/segmentation + SAM refinement with High/Medium/Low confidence & no-detection queues.",
        )
        root.addWidget(hdr)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(14, 12, 14, 12)

        self.dataset_combo = QComboBox()
        self.yolo_combo = QComboBox()
        self.sam_combo = QComboBox()
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setValue(ctx.config.default_confidence)
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(128, 2048)
        self.imgsz_spin.setValue(ctx.config.default_imgsz)
        self.auto_approve_chk = QCheckBox("Auto-approve clean high-confidence detections")
        self.auto_approve_chk.setChecked(ctx.config.auto_approve_high_confidence)

        form.addRow("Target Dataset", self.dataset_combo)
        form.addRow("YOLO Model", self.yolo_combo)
        form.addRow("SAM Model", self.sam_combo)
        form.addRow("Confidence Threshold", self.conf_spin)
        form.addRow("YOLO Image Size", self.imgsz_spin)
        form.addRow("", self.auto_approve_chk)
        root.addWidget(card)

        ctrl = QHBoxLayout()
        btn_run = QPushButton("Run YOLO + SAM Annotation")
        btn_run.setObjectName("PrimaryButton")
        btn_run.clicked.connect(self._run)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_active_task)
        ctrl.addWidget(btn_run)
        ctrl.addWidget(self.btn_cancel)
        ctrl.addStretch(1)
        root.addLayout(ctrl)

        self.progress = QProgressBar()
        self.status_lbl = QLabel("Idle.")
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        root.addWidget(self.progress)
        root.addWidget(self.status_lbl)
        root.addWidget(self.output, stretch=1)

    def refresh(self) -> None:
        self.dataset_combo.clear()
        pid = self.ctx.active_project_id
        if pid:
            datasets = sorted(
                self.ctx.datasets.list_datasets(pid),
                key=lambda d: (0 if d.role == "target" else 1, d.created_at),
            )
            for d in datasets:
                self.dataset_combo.addItem(f"{d.name} ({d.role})", d.id)
        self.yolo_combo.clear()
        proj_task = self.ctx.projects.get_project(pid).task_type if pid else TaskType.SEGMENTATION.value
        best_ckpt = self.ctx.active_best_checkpoint or ""
        yolos = sorted(
            self.ctx.models.list_yolo_models(),
            key=lambda m: (
                0 if m.weights_path == best_ckpt else 1,
                0 if "round" in m.version.lower() else 1,
                0 if m.task_type == proj_task else 1,
                0 if "11n" in m.name else 1,
                m.name,
            ),
        )
        for m in yolos:
            self.yolo_combo.addItem(f"{m.name} ({m.task_type})", m.id)
        self.sam_combo.clear()
        self.sam_combo.addItem("(None — YOLO only)", None)
        for m in self.ctx.models.list_sam_models():
            self.sam_combo.addItem(m.name, m.id)

    def _run(self) -> None:
        if not self.ctx.active_project_id or not self.dataset_combo.currentData() or not self.yolo_combo.currentData():
            QMessageBox.information(self, "Missing Input", "Select project, dataset, and YOLO model.")
            return
        yolo_rec = self.ctx.models.get_model(self.yolo_combo.currentData())
        sam_id = self.sam_combo.currentData()
        sam_path = Path(self.ctx.models.get_model(sam_id).weights_path) if sam_id else None
        cfg = AnnotationPipelineConfig(
            task_type=yolo_rec.task_type,
            conf_threshold=self.conf_spin.value(),
            imgsz=self.imgsz_spin.value(),
            device=self.ctx.config.default_device,
            batch_size=self.ctx.config.batch_size,
            high_conf_threshold=self.ctx.config.high_confidence_threshold,
            medium_conf_threshold=self.ctx.config.medium_confidence_threshold,
            auto_approve_high_confidence=self.auto_approve_chk.isChecked(),
            sam_criteria=SamRefinementCriteria(
                min_area_px=self.ctx.config.sam_min_area_px,
                min_box_iou=self.ctx.config.sam_min_box_iou,
                min_yolo_sam_mask_iou=self.ctx.config.sam_min_mask_iou,
            ),
        )
        self.launch_task(
            self.ctx,
            self.ctx.intelligence.annotate_images,
            project_id=self.ctx.active_project_id,
            dataset_id=self.dataset_combo.currentData(),
            yolo_weights=Path(yolo_rec.weights_path),
            sam_weights=sam_path,
            pipeline_cfg=cfg,
            progress_bar=self.progress,
            status_label=self.status_lbl,
            cancel_btn=self.btn_cancel,
            on_success=lambda rep: (
                self.output.setPlainText(
                    f"Processed: {rep.processed_images}/{rep.total_images} | Saved Annotations: {rep.total_annotations}\n"
                    f"Category A (High Conf): {len(rep.high_confidence_queue)} (Auto-approved: {len(rep.auto_approved_image_ids)})\n"
                    f"Category B (Medium Conf -> Review): {len(rep.medium_confidence_queue)}\n"
                    f"Category C (Low/Suspicious -> Priority Review): {len(rep.low_or_suspicious_queue)}\n"
                    f"No-Detection Inspection Queue: {len(rep.no_detection_queue)}"
                ),
                self.ctx.signals.annotations_updated.emit(self.ctx.active_project_id or ""),
            ),
        )


class SeedPrepPage(QWidget):
    """5. Seed Preparation: build leakage-free Round 1 training dataset version."""

    def __init__(self, ctx: V2ApplicationContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        hdr = PageHeader(
            "Seed Dataset Preparation",
            "Build an immutable, group-leakage-checked YOLO training/validation split from approved/reference GT.",
        )
        root.addWidget(hdr)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(14, 12, 14, 12)
        self.dataset_combo = QComboBox()
        self.task_combo = QComboBox()
        self.task_combo.addItems([TaskType.SEGMENTATION.value, TaskType.DETECTION.value])
        self.val_ratio_spin = QDoubleSpinBox()
        self.val_ratio_spin.setRange(0.05, 0.5)
        self.val_ratio_spin.setValue(0.2)
        btn_build = QPushButton("Build Seed Dataset Version")
        btn_build.setObjectName("PrimaryButton")
        btn_build.clicked.connect(self._build)
        form.addRow("Seed / Reference Dataset", self.dataset_combo)
        form.addRow("Task Type", self.task_combo)
        form.addRow("Validation Ratio", self.val_ratio_spin)
        form.addRow("", btn_build)
        root.addWidget(card)

        self.summary_txt = QPlainTextEdit()
        self.summary_txt.setReadOnly(True)
        root.addWidget(self.summary_txt, stretch=1)

    def refresh(self) -> None:
        self.dataset_combo.clear()
        pid = self.ctx.active_project_id
        if pid:
            datasets = sorted(
                self.ctx.datasets.list_datasets(pid),
                key=lambda d: (0 if d.role == "reference" else 1, d.created_at),
            )
            for d in datasets:
                self.dataset_combo.addItem(f"{d.name} ({d.role})", d.id)

    def _build(self) -> None:
        if not self.ctx.active_project_id or not self.dataset_combo.currentData():
            return
        try:
            prep = self.ctx.seed_preparer.prepare_round_dataset(
                project_id=self.ctx.active_project_id,
                dataset_ids=[self.dataset_combo.currentData()],
                round_number=1,
                task_type=self.task_combo.currentText(),
                val_ratio=self.val_ratio_spin.value(),
            )
            self.ctx.active_round1_prepared = prep
            self.summary_txt.setPlainText(json.dumps(prep.to_dict(), indent=2))
        except Exception as exc:
            QMessageBox.warning(self, "Seed Preparation Error", str(exc))


class TrainingPage(QWidget, AsyncTaskMixin):
    """6. Training: Round 1 training and Round 2 active-learning retraining + frozen comparison."""

    def __init__(self, ctx: V2ApplicationContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        hdr = PageHeader(
            "YOLO Training & Round Comparison",
            "Train Round 1 on seed data, or fine-tune Round 2 on reviewed corrections and compare on the frozen validation set.",
        )
        root.addWidget(hdr)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(14, 12, 14, 12)
        self.base_model_combo = QComboBox()
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 300)
        self.epochs_spin.setValue(5)
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(64, 1280)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(640)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 64)
        self.batch_spin.setValue(4)
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(4)
        self.lr_spin.setRange(0.0001, 0.1)
        self.lr_spin.setValue(0.01)

        form.addRow("Base YOLO Model", self.base_model_combo)
        form.addRow("Epochs", self.epochs_spin)
        form.addRow("Image Size", self.imgsz_spin)
        form.addRow("Batch Size", self.batch_spin)
        form.addRow("Learning Rate", self.lr_spin)
        root.addWidget(card)

        btns = QHBoxLayout()
        btn_r1 = QPushButton("Train Round 1 (Seed)")
        btn_r1.setObjectName("PrimaryButton")
        btn_r1.clicked.connect(self._train_round1)
        btn_r2 = QPushButton("Train Round 2 & Compare")
        btn_r2.setObjectName("SuccessButton")
        btn_r2.clicked.connect(self._train_round2)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_active_task)
        btns.addWidget(btn_r1)
        btns.addWidget(btn_r2)
        btns.addWidget(self.btn_cancel)
        btns.addStretch(1)
        root.addLayout(btns)

        self.progress = QProgressBar()
        self.status_lbl = QLabel("Idle.")
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Round", "Status", "mAP50", "mAP50-95 / Seg", "Best Checkpoint"])
        root.addWidget(self.progress)
        root.addWidget(self.status_lbl)
        root.addWidget(self.table, stretch=1)

    def refresh(self) -> None:
        self.base_model_combo.clear()
        pid = self.ctx.active_project_id
        proj_task = self.ctx.projects.get_project(pid).task_type if pid else TaskType.SEGMENTATION.value
        yolos = sorted(
            self.ctx.models.list_yolo_models(),
            key=lambda m: (0 if m.task_type == proj_task else 1, 0 if "11n" in m.name else 1, m.name),
        )
        for m in yolos:
            self.base_model_combo.addItem(f"{m.name} ({m.task_type})", m.id)
        self.table.setRowCount(0)
        if not pid:
            return
        for row_idx, r in enumerate(self.ctx.trainer.list_rounds(pid)):
            self.table.insertRow(row_idx)
            m = r["metrics"]
            seg_or_box = m.get("seg_mAP50-95", m.get("mAP50-95", "-"))
            for col, val in enumerate((
                str(r["round_number"]), r["status"], str(m.get("mAP50", "-")), str(seg_or_box), r["best_checkpoint"]
            )):
                self.table.setItem(row_idx, col, QTableWidgetItem(val))

    def _train_round1(self) -> None:
        if not self.ctx.active_project_id or not self.ctx.active_round1_prepared:
            QMessageBox.information(self, "Prepare Seed First", "Run Seed Preparation (Page 5) before Round 1 training.")
            return
        model_rec = self.ctx.models.get_model(self.base_model_combo.currentData())
        prep = self.ctx.active_round1_prepared
        cfg = TrainingConfig(
            model_weights=Path(model_rec.weights_path),
            task_type=model_rec.task_type,
            epochs=self.epochs_spin.value(),
            imgsz=self.imgsz_spin.value(),
            batch=self.batch_spin.value(),
            learning_rate=self.lr_spin.value(),
            device=self.ctx.config.default_device,
            workers=0,
        )
        self.launch_task(
            self.ctx,
            self.ctx.trainer.train_round,
            project_id=self.ctx.active_project_id,
            prepared=prep,
            train_cfg=cfg,
            progress_bar=self.progress,
            status_label=self.status_lbl,
            cancel_btn=self.btn_cancel,
            on_success=lambda res: (
                setattr(self.ctx, "active_round1_result", res),
                setattr(self.ctx, "active_best_checkpoint", res.best_checkpoint),
                self.status_lbl.setText(f"Round 1 complete: {res.best_checkpoint}"),
                self.ctx.signals.models_updated.emit(),
                self.refresh(),
            ),
        )

    def _train_round2(self) -> None:
        if not self.ctx.active_project_id or not self.ctx.active_round1_prepared or not self.ctx.active_round1_result:
            QMessageBox.information(self, "Round 1 Required", "Complete Round 1 training and Human Review first.")
            return
        ds_ids = [d.id for d in self.ctx.datasets.list_datasets(self.ctx.active_project_id)]
        r1_prep = self.ctx.active_round1_prepared
        r1_res = self.ctx.active_round1_result
        r1_task = self.ctx.projects.get_project(self.ctx.active_project_id).task_type
        self.launch_task(
            self.ctx,
            self.ctx.retrainer.run_round2,
            project_id=self.ctx.active_project_id,
            dataset_ids=ds_ids,
            round1_prepared=r1_prep,
            round1_result=r1_res,
            task_type=r1_task,
            epochs=self.epochs_spin.value(),
            imgsz=self.imgsz_spin.value(),
            batch=self.batch_spin.value(),
            learning_rate=self.lr_spin.value(),
            device=self.ctx.config.default_device,
            progress_bar=self.progress,
            status_label=self.status_lbl,
            cancel_btn=self.btn_cancel,
            on_success=lambda out: (
                setattr(self.ctx, "active_best_checkpoint", out.comparison.best_checkpoint),
                self.status_lbl.setText(out.comparison.reason),
                self.ctx.signals.models_updated.emit(),
                self.refresh(),
            ),
        )


class ActiveLearningPage(QWidget):
    """7. Active Learning: rank unreviewed target images by configurable multi-signal weights."""

    def __init__(self, ctx: V2ApplicationContext, open_review_cb, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.open_review_cb = open_review_cb

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        hdr = PageHeader(
            "Active Learning Queue Builder",
            "Rank target images by least confidence, margin, entropy, mask quality, disagreement, class imbalance, and diversity.",
        )
        root.addWidget(hdr)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(14, 12, 14, 12)
        self.dataset_combo = QComboBox()
        self.strategy_combo = QComboBox()
        self.strategy_combo.addItems(ActiveLearningEngine.STRATEGIES)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 500)
        self.batch_spin.setValue(25)

        btn_row = QHBoxLayout()
        btn_rank = QPushButton("Rank Target Images")
        btn_rank.setObjectName("PrimaryButton")
        btn_rank.clicked.connect(self._rank)
        btn_open = QPushButton("Open Queue in Review Studio")
        btn_open.setObjectName("SuccessButton")
        btn_open.clicked.connect(self.open_review_cb)
        btn_row.addWidget(btn_rank)
        btn_row.addWidget(btn_open)
        btn_row.addStretch(1)

        form.addRow("Target Dataset", self.dataset_combo)
        form.addRow("Sampling Strategy", self.strategy_combo)
        form.addRow("Batch Size", self.batch_spin)
        form.addRow("", btn_row)
        root.addWidget(card)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Image", "Priority Score", "Detections", "Selection Reasons"])
        root.addWidget(self.table, stretch=1)

    def refresh(self) -> None:
        self.dataset_combo.clear()
        if not self.ctx.active_project_id:
            return
        for d in self.ctx.datasets.list_datasets(self.ctx.active_project_id):
            if d.role == "target":
                self.dataset_combo.addItem(d.name, d.id)

    def _rank(self) -> None:
        if not self.ctx.active_project_id or not self.dataset_combo.currentData():
            return
        q = self.ctx.active_learning.select_batch(
            project_id=self.ctx.active_project_id,
            target_dataset_id=self.dataset_combo.currentData(),
            batch_size=self.batch_spin.value(),
            mode=self.strategy_combo.currentText(),
            weights=SamplingWeights(),
            model_version="active",
        )
        self.ctx.active_review_queue_ids = [s.image_id for s in q.ranked_samples]
        self.table.setRowCount(0)
        for row_idx, s in enumerate(q.ranked_samples):
            self.table.insertRow(row_idx)
            for col, val in enumerate((s.file_name, f"{s.priority_score:.4f}", str(s.annotation_count), "; ".join(s.reasons))):
                self.table.setItem(row_idx, col, QTableWidgetItem(val))
