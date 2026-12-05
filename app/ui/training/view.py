"""Training Dataset Preparation, YOLO Training, Experiment Comparison, and Active Learning UI."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import TaskType
from app.core.context import AppContext
from app.modules.training_engine.augmenter import AugmentationConfig
from app.ui.theme import COLORS
from app.ui.widgets.common import PageHeader
from app.workers.base_worker import CancellationToken, FunctionWorker


class TrainingPage(QWidget):
    """Training preparation, YOLO training/validation, experiment tracking, and active learning."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._training_token = None
        self._build_ui()
        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.ctx.signals.models_updated.connect(self.refresh)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = PageHeader(
            "Training, Validation & Active Learning",
            "Prepare human-approved datasets with augmentations, launch YOLO training, compare runs, and prioritize uncertain samples.",
        )
        root.addWidget(header)
        self.learning_button = QPushButton("Open Dataset Preparation and Active Learning")
        root.addWidget(self.learning_button)

        self.tabs = QTabWidget()

        # ── Tab 1: Prepare & Train ───────────────────────────────────────────────
        prep_tab = QWidget()
        prep_layout = QVBoxLayout(prep_tab)
        prep_layout.setContentsMargins(14, 14, 14, 14)

        form_card = QFrame()
        form_card.setObjectName("Card")
        form = QFormLayout(form_card)
        form.setContentsMargins(14, 14, 14, 14)
        form.setSpacing(8)

        self.dataset_combo = QComboBox()
        self.task_combo = QComboBox()
        self.task_combo.addItems([TaskType.DETECTION.value, TaskType.SEGMENTATION.value])
        self.run_name_edit = QLineEdit("exp_run_1")

        w_row = QHBoxLayout()
        self.base_weights_edit = QLineEdit()
        self.base_weights_edit.setPlaceholderText("Select base .pt weights (e.g., yolov8n.pt / yolo11n.pt)...")
        browse_w = QPushButton("Browse...")
        browse_w.clicked.connect(self._browse_base_weights)
        w_row.addWidget(self.base_weights_edit, stretch=1)
        w_row.addWidget(browse_w)

        hp_row = QHBoxLayout()
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(10)
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(64, 2048)
        self.imgsz_spin.setValue(640)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 64)
        self.batch_spin.setValue(4)
        hp_row.addWidget(QLabel("Epochs:"))
        hp_row.addWidget(self.epochs_spin)
        hp_row.addWidget(QLabel("ImgSz:"))
        hp_row.addWidget(self.imgsz_spin)
        hp_row.addWidget(QLabel("Batch:"))
        hp_row.addWidget(self.batch_spin)

        aug_row = QHBoxLayout()
        self.chk_hflip = QCheckBox("H-Flip")
        self.chk_hflip.setChecked(True)
        self.chk_vflip = QCheckBox("V-Flip")
        self.chk_bright = QCheckBox("Brightness/Contrast")
        self.chk_bright.setChecked(True)
        self.chk_blur = QCheckBox("Gaussian Blur")
        self.chk_rot90 = QCheckBox("Rotate 90°")
        for cb in (self.chk_hflip, self.chk_vflip, self.chk_bright, self.chk_blur, self.chk_rot90):
            aug_row.addWidget(cb)

        self.chk_ref_gt_only = QCheckBox("Train strictly on Verified Reference Ground Truth images only")
        notice = QLabel("Trust Guard: Only Approved, Corrected, Manual, and Verified Ground Truth annotations enter training datasets.")
        notice.setWordWrap(True)
        notice.setStyleSheet(f"color: {COLORS['emerald']}; font-size: 12px;")

        btn_row = QHBoxLayout()
        self.btn_prep_only = QPushButton("Prepare Training Dataset Only")
        self.btn_prep_only.clicked.connect(self._prepare_only)
        self.btn_train = QPushButton("Start YOLO Training")
        self.btn_train.setObjectName("PrimaryButton")
        self.btn_train.clicked.connect(self._start_training)
        self.btn_cancel_training = QPushButton("Cancel Training")
        self.btn_cancel_training.setEnabled(False)
        self.btn_cancel_training.clicked.connect(
            lambda: self._training_token.cancel() if self._training_token else None
        )
        self.btn_val = QPushButton("Validate Model")
        self.btn_val.setObjectName("SuccessButton")
        self.btn_val.clicked.connect(self._run_validation)
        btn_row.addWidget(self.btn_prep_only)
        btn_row.addWidget(self.btn_train)
        btn_row.addWidget(self.btn_cancel_training)
        btn_row.addWidget(self.btn_val)
        btn_row.addStretch(1)

        form.addRow("Source Dataset *", self.dataset_combo)
        form.addRow("Task Type", self.task_combo)
        form.addRow("Experiment Name", self.run_name_edit)
        form.addRow("Base Weights (.pt)", w_row)
        form.addRow("Hyperparameters", hp_row)
        form.addRow("Augmentations", aug_row)
        form.addRow("Source Scope", self.chk_ref_gt_only)
        form.addRow("Safety Policy", notice)
        form.addRow("", btn_row)

        self.train_log = QPlainTextEdit()
        self.train_log.setReadOnly(True)
        self.train_log.setStyleSheet('font-family: "Consolas", monospace; font-size: 12px;')

        prep_layout.addWidget(form_card)
        prep_layout.addWidget(self.train_log, stretch=1)

        # ── Tab 2: Experiment Comparison ─────────────────────────────────────────
        exp_tab = QWidget()
        exp_layout = QVBoxLayout(exp_tab)
        exp_layout.setContentsMargins(14, 14, 14, 14)

        self.exp_table = QTableWidget(0, 7)
        self.exp_table.setHorizontalHeaderLabels(
            ["Experiment", "Status", "Task", "mAP50", "mAP50-95", "Precision / Recall", "Artifact Path"]
        )
        self.exp_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.exp_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.exp_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.exp_table.verticalHeader().setVisible(False)
        exp_layout.addWidget(self.exp_table, stretch=1)

        exp_actions = QHBoxLayout()
        self.btn_register_trained = QPushButton("Register Selected Trained Model for Auto-Annotation")
        self.btn_register_trained.setObjectName("PrimaryButton")
        self.btn_register_trained.clicked.connect(self._register_selected_run_model)
        exp_actions.addStretch(1)
        exp_actions.addWidget(self.btn_register_trained)
        exp_layout.addLayout(exp_actions)

        # ── Tab 3: Active Learning & Pseudo-Labeling ─────────────────────────────
        al_tab = QWidget()
        al_layout = QVBoxLayout(al_tab)
        al_layout.setContentsMargins(14, 14, 14, 14)
        al_layout.setSpacing(10)

        al_bar = QHBoxLayout()
        btn_scan_uncertain = QPushButton("Rank Uncertain Samples (Active Learning)")
        btn_scan_uncertain.setObjectName("PrimaryButton")
        btn_scan_uncertain.clicked.connect(self._scan_uncertain)

        self.pseudo_model_combo = QComboBox()
        self.pseudo_conf_spin = QDoubleSpinBox()
        self.pseudo_conf_spin.setRange(0.50, 0.99)
        self.pseudo_conf_spin.setSingleStep(0.05)
        self.pseudo_conf_spin.setValue(0.80)
        self.btn_pseudo = QPushButton("Run Pseudo-Labeling Round")
        self.btn_pseudo.setObjectName("SuccessButton")
        self.btn_pseudo.clicked.connect(self._run_pseudo_round)

        al_bar.addWidget(btn_scan_uncertain)
        al_bar.addStretch(1)
        al_bar.addWidget(QLabel("Pseudo Model:"))
        al_bar.addWidget(self.pseudo_model_combo)
        al_bar.addWidget(QLabel("Conf >=:"))
        al_bar.addWidget(self.pseudo_conf_spin)
        al_bar.addWidget(self.btn_pseudo)
        al_layout.addLayout(al_bar)

        self.uncertain_table = QTableWidget(0, 5)
        self.uncertain_table.setHorizontalHeaderLabels(
            ["Image", "Status", "Uncertainty Score", "Min Conf", "Reason"]
        )
        self.uncertain_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.uncertain_table.verticalHeader().setVisible(False)
        self.uncertain_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        al_layout.addWidget(self.uncertain_table, stretch=1)

        self.tabs.addTab(prep_tab, "Prepare & Train")
        self.tabs.addTab(exp_tab, "Experiment Comparison")
        self.tabs.addTab(al_tab, "Active Learning & Pseudo-Labeling")
        root.addWidget(self.tabs, stretch=1)

    def refresh(self) -> None:
        pid = self.ctx.active_project_id
        self.dataset_combo.clear()
        self.pseudo_model_combo.clear()
        self.exp_table.setRowCount(0)

        for m in self.ctx.model_registry.list_models():
            if m.adapter_type in {"yolo_detection", "yolo_segmentation", "onnx", "custom_pytorch"}:
                self.pseudo_model_combo.addItem(f"{m.name} [{m.task_type}]", m.id)

        if not pid:
            return

        for ds in self.ctx.dataset_manager.list_datasets(pid):
            role_tag = getattr(ds, "role", "target").upper()
            self.dataset_combo.addItem(f"[{role_tag}] {ds.name} (v{ds.version})", ds.id)

        runs = self.ctx.training_engine.list_experiments(pid)
        self.exp_table.setRowCount(len(runs))
        for r, run in enumerate(runs):
            m = run.metrics or {}
            map50 = m.get("mAP50", m.get("metrics/mAP50(B)", "--"))
            map5095 = m.get("mAP50-95", m.get("metrics/mAP50-95(B)", "--"))
            prec = m.get("precision", m.get("metrics/precision(B)", "--"))
            rec = m.get("recall", m.get("metrics/recall(B)", "--"))
            self.exp_table.setItem(r, 0, QTableWidgetItem(run.name))
            self.exp_table.setItem(r, 1, QTableWidgetItem(run.status))
            self.exp_table.setItem(r, 2, QTableWidgetItem(run.task_type))
            self.exp_table.setItem(r, 3, QTableWidgetItem(str(map50)))
            self.exp_table.setItem(r, 4, QTableWidgetItem(str(map5095)))
            self.exp_table.setItem(r, 5, QTableWidgetItem(f"{prec} / {rec}"))
            art_item = QTableWidgetItem(run.artifact_path)
            art_item.setData(Qt.ItemDataRole.UserRole, run)
            self.exp_table.setItem(r, 6, art_item)

    def _register_selected_run_model(self, _checked: bool = False, show_dialog: bool = True) -> None:
        row = self.exp_table.currentRow()
        if row < 0:
            if show_dialog:
                QMessageBox.information(self, "Select Run", "Select a completed training run first.")
            return
        art_item = self.exp_table.item(row, 6)
        run = art_item.data(Qt.ItemDataRole.UserRole) if art_item else None
        if not run or not run.artifact_path or not Path(run.artifact_path).exists():
            if show_dialog:
                QMessageBox.warning(self, "Unavailable", "Selected run has no available trained .pt artifact on disk.")
            return
        try:
            rec = self.ctx.model_registry.register_model(
                name=f"{run.name}_trained",
                weights_path=Path(run.artifact_path),
                task_type=run.task_type,
                notes=f"Trained in experiment {run.name}",
            )
            self.ctx.signals.models_updated.emit()
            self.train_log.appendPlainText(f"Registered trained model '{rec.name}' for auto-annotation.")
            if show_dialog:
                QMessageBox.information(
                    self,
                    "Model Registered",
                    f"Registered '{rec.name}'. You can now select it on the Pipelines screen to auto-annotate remaining images.",
                )
        except Exception as exc:
            if show_dialog:
                QMessageBox.warning(self, "Registration Failed", str(exc))

    def _browse_base_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Base YOLO Weights", "", "PyTorch Weights (*.pt)")
        if path:
            self.base_weights_edit.setText(path)

    def _aug_cfg(self) -> AugmentationConfig:
        return AugmentationConfig(
            horizontal_flip=self.chk_hflip.isChecked(),
            vertical_flip=self.chk_vflip.isChecked(),
            brightness_contrast=self.chk_bright.isChecked(),
            gaussian_blur=self.chk_blur.isChecked(),
            rotate_90=self.chk_rot90.isChecked(),
        )

    def _prepare_only(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        if not pid or not ds_id:
            return
        try:
            yaml_path, info = self.ctx.training_engine.prepare_training_dataset(
                project_id=pid,
                dataset_id=str(ds_id),
                task_type=self.task_combo.currentText(),
                augment_cfg=self._aug_cfg(),
                only_verified_reference=self.chk_ref_gt_only.isChecked(),
            )
            self.train_log.setPlainText(f"Prepared training dataset:\n{json.dumps(info, indent=2)}")
            QMessageBox.information(self, "Dataset Ready", f"data.yaml created at:\n{yaml_path}")
        except Exception as exc:
            QMessageBox.warning(self, "Preparation Failed", str(exc))

    def _start_training(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        weights = self.base_weights_edit.text().strip()
        if not pid or not ds_id or not weights:
            QMessageBox.warning(self, "Missing Inputs", "Select project, dataset, and base .pt weights.")
            return
        self.btn_train.setEnabled(False)
        self.btn_cancel_training.setEnabled(True)
        self._training_token = CancellationToken()
        self.train_log.setPlainText("Starting YOLO training in background worker...")
        worker = FunctionWorker(
            self.ctx.training_engine.start_yolo_training,
            project_id=pid,
            dataset_id=str(ds_id),
            run_name=self.run_name_edit.text().strip(),
            base_model_path=Path(weights),
            task_type=self.task_combo.currentText(),
            epochs=int(self.epochs_spin.value()),
            imgsz=int(self.imgsz_spin.value()),
            batch=int(self.batch_spin.value()),
            device=self.ctx.config.default_device,
            augment_cfg=self._aug_cfg(),
            only_verified_reference=self.chk_ref_gt_only.isChecked(),
            pass_progress=True,
            token=self._training_token,
        )
        worker.signals.result.connect(self._on_run_finished)
        worker.signals.progress.connect(lambda _current, _total, message: self.train_log.appendPlainText(message))
        worker.signals.error.connect(lambda err: self.train_log.setPlainText(f"Training failed:\n{err}"))
        worker.signals.cancelled.connect(lambda: self.train_log.appendPlainText("Training cancelled."))
        worker.signals.finished.connect(self._training_finished)
        self.ctx.thread_pool.start(worker)

    def _training_finished(self):
        self._training_token = None
        self.btn_train.setEnabled(True)
        self.btn_cancel_training.setEnabled(False)
        self.refresh()

    def _run_validation(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        weights = self.base_weights_edit.text().strip()
        if not pid or not ds_id or not weights:
            QMessageBox.warning(self, "Missing Inputs", "Select project, dataset, and .pt weights to validate.")
            return
        self.btn_val.setEnabled(False)
        self.train_log.setPlainText("Running YOLO validation in background worker...")
        worker = FunctionWorker(
            self.ctx.training_engine.validate_model_on_dataset,
            project_id=pid,
            dataset_id=str(ds_id),
            weights_path=Path(weights),
            task_type=self.task_combo.currentText(),
            imgsz=int(self.imgsz_spin.value()),
            device=self.ctx.config.default_device,
        )
        worker.signals.result.connect(self._on_run_finished)
        worker.signals.error.connect(lambda err: self.train_log.setPlainText(f"Validation failed:\n{err}"))
        worker.signals.finished.connect(lambda: (self.btn_val.setEnabled(True), self.refresh()))
        self.ctx.thread_pool.start(worker)

    def _on_run_finished(self, run) -> None:
        self.train_log.setPlainText(
            f"Run '{run.name}' ({run.status})\nArtifact: {run.artifact_path}\nMetrics:\n{json.dumps(run.metrics, indent=2)}"
        )
        self.refresh()
        self.tabs.setCurrentIndex(1)

    def _scan_uncertain(self) -> None:
        ds_id = self.dataset_combo.currentData()
        if not ds_id:
            return
        samples = self.ctx.training_engine.select_uncertain_images(str(ds_id), top_k=50)
        self.uncertain_table.setRowCount(len(samples))
        for r, s in enumerate(samples):
            self.uncertain_table.setItem(r, 0, QTableWidgetItem(s.file_name))
            self.uncertain_table.setItem(r, 1, QTableWidgetItem(s.annotation_status))
            self.uncertain_table.setItem(r, 2, QTableWidgetItem(f"{s.uncertainty_score:.3f}"))
            self.uncertain_table.setItem(r, 3, QTableWidgetItem(f"{s.min_confidence:.3f}" if s.min_confidence is not None else "--"))
            self.uncertain_table.setItem(r, 4, QTableWidgetItem(s.reason))

    def _run_pseudo_round(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        mid = self.pseudo_model_combo.currentData()
        if not pid or not ds_id or not mid:
            QMessageBox.warning(self, "Missing Selection", "Select dataset and model for pseudo-labeling.")
            return
        self.btn_pseudo.setEnabled(False)
        worker = FunctionWorker(
            self.ctx.training_engine.run_pseudo_labeling_round,
            project_id=pid,
            dataset_id=str(ds_id),
            model_id=str(mid),
            task_type=self.task_combo.currentText(),
            high_confidence_threshold=float(self.pseudo_conf_spin.value()),
            pass_progress=True,
        )
        worker.signals.result.connect(
            lambda res: QMessageBox.information(
                self,
                "Pseudo-Labeling Complete",
                f"Created {res['pseudo_annotations_created']} candidate annotations for human review.",
            )
        )
        worker.signals.error.connect(lambda err: QMessageBox.critical(self, "Pseudo-Labeling Failed", err.splitlines()[0]))
        worker.signals.finished.connect(
            lambda: (self.btn_pseudo.setEnabled(True), self.ctx.signals.annotations_updated.emit(pid))
        )
        self.ctx.thread_pool.start(worker)
