"""Dashboard, Dataset Manager, Model Manager, and Settings pages for V2."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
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

from app import V2ApplicationContext
from core.types import DatasetRole, TaskType
from ui.theme import COLORS
from ui.widgets import AsyncTaskMixin, MetricCard, PageHeader


class DashboardPage(QWidget):
    """1. Dashboard: project switcher, class taxonomy, and end-to-end V2 status cards."""

    def __init__(self, ctx: V2ApplicationContext, navigate_cb, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.navigate_cb = navigate_cb

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        hdr = PageHeader(
            "Auto-Annotations V2 Dashboard",
            "Local-only YOLO + SAM + Active Learning platform (zero external/cloud LLM APIs).",
        )
        btn_new = QPushButton("+ New Project")
        btn_new.setObjectName("PrimaryButton")
        btn_new.clicked.connect(self._create_project)
        btn_cls = QPushButton("+ Add Class")
        btn_cls.clicked.connect(self._add_class)
        hdr.actions_layout.addWidget(btn_new)
        hdr.actions_layout.addWidget(btn_cls)
        root.addWidget(hdr)

        cards_row = QHBoxLayout()
        self.card_datasets = MetricCard("Datasets", "0", COLORS["cyan"])
        self.card_images = MetricCard("Images", "0", COLORS["accent"])
        self.card_models = MetricCard("YOLO / SAM Models", "0", COLORS["emerald"])
        self.card_rounds = MetricCard("Training Rounds", "0", COLORS["violet"])
        for c in (self.card_datasets, self.card_images, self.card_models, self.card_rounds):
            cards_row.addWidget(c)
        root.addLayout(cards_row)

        proj_card = QFrame()
        proj_card.setObjectName("Card")
        form = QFormLayout(proj_card)
        form.setContentsMargins(14, 12, 14, 12)
        self.project_combo = QComboBox()
        self.project_combo.currentIndexChanged.connect(self._on_project_selected)
        self.classes_lbl = QLabel("None")
        self.classes_lbl.setWordWrap(True)
        self.best_ckpt_lbl = QLabel("No trained checkpoint yet")
        self.best_ckpt_lbl.setWordWrap(True)
        form.addRow("Active Project", self.project_combo)
        form.addRow("Active Classes", self.classes_lbl)
        form.addRow("Best Checkpoint", self.best_ckpt_lbl)
        root.addWidget(proj_card)

        pipe_card = QFrame()
        pipe_card.setObjectName("Card")
        pl = QVBoxLayout(pipe_card)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.addWidget(QLabel("Quick Pipeline Navigation"))
        btn_grid = QGridLayout()
        steps = [
            ("2. Dataset Manager", "datasets"),
            ("3. Model Manager", "models"),
            ("4. Annotation Engine", "annotate"),
            ("5. Seed Preparation", "seed_prep"),
            ("6. Training (R1/R2)", "training"),
            ("7. Active Learning", "active_learning"),
            ("8. Review Studio", "review"),
            ("9. Final Auto-Annotate", "final_annotate"),
            ("10. Validation & Export", "reports"),
            ("11. Settings", "settings"),
        ]
        for idx, (label, key) in enumerate(steps):
            b = QPushButton(label)
            b.clicked.connect(lambda _c=False, k=key: self.navigate_cb(k))
            btn_grid.addWidget(b, idx // 5, idx % 5)
        pl.addLayout(btn_grid)
        root.addWidget(pipe_card)
        root.addStretch(1)

    def refresh(self) -> None:
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        for p in self.ctx.projects.list_projects():
            self.project_combo.addItem(f"{p.name} ({p.task_type})", p.id)
        if self.ctx.active_project_id:
            idx = self.project_combo.findData(self.ctx.active_project_id)
            if idx >= 0:
                self.project_combo.setCurrentIndex(idx)
        self.project_combo.blockSignals(False)

        self.card_models.set_value(str(len(self.ctx.models.list_models())))
        pid = self.ctx.active_project_id
        if not pid:
            self.card_datasets.set_value("0")
            self.card_images.set_value("0")
            self.card_rounds.set_value("0")
            self.classes_lbl.setText("Create a project to begin.")
            return

        datasets = self.ctx.datasets.list_datasets(pid)
        img_total = sum(d.image_count for d in datasets)
        rounds = self.ctx.trainer.list_rounds(pid)
        classes = self.ctx.projects.list_classes(pid)
        self.card_datasets.set_value(str(len(datasets)))
        self.card_images.set_value(str(img_total))
        self.card_rounds.set_value(str(len(rounds)))
        self.classes_lbl.setText(", ".join(f"{c.class_index}:{c.name}" for c in classes) or "(none)")
        self.best_ckpt_lbl.setText(self.ctx.active_best_checkpoint or "Base local checkpoints ready in Model Manager")

    def _on_project_selected(self) -> None:
        pid = self.project_combo.currentData()
        if pid and pid != self.ctx.active_project_id:
            self.ctx.set_active_project(pid)
            self.refresh()

    def _create_project(self) -> None:
        name, ok = QInputDialog.getText(self, "Create V2 Project", "Project Name:")
        if not ok or not name.strip():
            return
        task, ok2 = QInputDialog.getItem(self, "Task Type", "Primary Task:", [TaskType.SEGMENTATION.value, TaskType.DETECTION.value], 0, False)
        if not ok2:
            return
        try:
            proj = self.ctx.projects.create_project(name.strip(), task)
            self.ctx.set_active_project(proj.id)
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Project Error", str(exc))

    def _add_class(self) -> None:
        if not self.ctx.active_project_id:
            QMessageBox.information(self, "No Project", "Create or select a project first.")
            return
        name, ok = QInputDialog.getText(self, "Add Class", "Class Name:")
        if not ok or not name.strip():
            return
        try:
            self.ctx.projects.add_class(self.ctx.active_project_id, name.strip())
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Class Error", str(exc))


class DatasetManagerPage(QWidget, AsyncTaskMixin):
    """2. Dataset Manager: ZIP/folder/YOLO import, role separation, inspection, duplicate & leakage reports."""

    def __init__(self, ctx: V2ApplicationContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        hdr = PageHeader(
            "Dataset Intelligence Engine",
            "Import folders or ZIPs (Reference GT vs Target Pool), detect duplicates/corrupt images, and inspect leakage.",
        )
        root.addWidget(hdr)

        bar = QHBoxLayout()
        self.role_combo = QComboBox()
        self.role_combo.addItems([DatasetRole.REFERENCE.value, DatasetRole.TARGET.value])
        btn_folder = QPushButton("Import Folder...")
        btn_folder.setObjectName("PrimaryButton")
        btn_folder.clicked.connect(self._import_folder)
        btn_zip = QPushButton("Import ZIP...")
        btn_zip.clicked.connect(self._import_zip)
        btn_inspect = QPushButton("Inspect Selected + Save Report")
        btn_inspect.setObjectName("SuccessButton")
        btn_inspect.clicked.connect(self._inspect_selected)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_active_task)
        bar.addWidget(QLabel("Role:"))
        bar.addWidget(self.role_combo)
        bar.addWidget(btn_folder)
        bar.addWidget(btn_zip)
        bar.addWidget(btn_inspect)
        bar.addWidget(self.btn_cancel)
        bar.addStretch(1)
        root.addLayout(bar)

        self.progress = QProgressBar()
        self.status_lbl = QLabel("Ready.")
        root.addWidget(self.progress)
        root.addWidget(self.status_lbl)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Dataset", "Role", "Type", "Images", "Dataset ID"])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        root.addWidget(self.table, stretch=1)

        self.report_view = QPlainTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setPlaceholderText("Dataset inspection summary (duplicates, corrupt files, leakage, class counts)...")
        root.addWidget(self.report_view, stretch=1)

    def refresh(self) -> None:
        self.table.setRowCount(0)
        pid = self.ctx.active_project_id
        if not pid:
            return
        for row_idx, ds in enumerate(self.ctx.datasets.list_datasets(pid)):
            self.table.insertRow(row_idx)
            for col, val in enumerate((ds.name, ds.role, ds.source_type, str(ds.image_count), ds.id)):
                self.table.setItem(row_idx, col, QTableWidgetItem(val))

    def _import_folder(self) -> None:
        if not self.ctx.active_project_id:
            QMessageBox.information(self, "No Project", "Create a project on Dashboard first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Folder")
        if not folder:
            return
        role = self.role_combo.currentText()
        self.launch_task(
            self.ctx,
            self.ctx.datasets.import_folder,
            self.ctx.active_project_id,
            Path(folder),
            role=role,
            progress_bar=self.progress,
            status_label=self.status_lbl,
            cancel_btn=self.btn_cancel,
            on_success=lambda s: (
                self.status_lbl.setText(f"Imported {s.valid_images} valid, {s.corrupt_images} corrupt, {s.imported_annotations} labels."),
                self.ctx.set_active_project(self.ctx.active_project_id),
                self.refresh(),
            ),
        )

    def _import_zip(self) -> None:
        if not self.ctx.active_project_id:
            QMessageBox.information(self, "No Project", "Create a project on Dashboard first.")
            return
        archive, _ = QFileDialog.getOpenFileName(self, "Select Dataset ZIP", "", "ZIP Archives (*.zip)")
        if not archive:
            return
        role = self.role_combo.currentText()
        self.launch_task(
            self.ctx,
            self.ctx.datasets.import_zip,
            self.ctx.active_project_id,
            Path(archive),
            role=role,
            progress_bar=self.progress,
            status_label=self.status_lbl,
            cancel_btn=self.btn_cancel,
            on_success=lambda s: (
                self.status_lbl.setText(f"Imported ZIP: {s.valid_images} valid, {s.corrupt_images} corrupt."),
                self.ctx.set_active_project(self.ctx.active_project_id),
                self.refresh(),
            ),
        )

    def _inspect_selected(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            if self.table.rowCount() == 0:
                return
            row = 0
        ds_id = self.table.item(row, 4).text()

        def _work(progress_cb=None, token=None):
            rep = self.ctx.inspector.inspect_dataset(ds_id, reverify_files=True)
            files = self.ctx.inspector.write_reports(rep, self.ctx.config.reports_dir)
            return rep, files

        self.launch_task(
            self.ctx,
            _work,
            progress_bar=self.progress,
            status_label=self.status_lbl,
            cancel_btn=self.btn_cancel,
            on_success=lambda out: self.report_view.setPlainText(
                json.dumps(out[0].to_dict(), indent=2) + f"\n\nSaved report: {out[1]['json']}"
            ),
        )


class ModelManagerPage(QWidget):
    """3. Model Manager: local YOLO detection/segmentation & SAM2/MobileSAM checkpoints only."""

    def __init__(self, ctx: V2ApplicationContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        hdr = PageHeader(
            "Local YOLO & SAM Model Manager",
            "Discovers and validates local .pt checkpoints (YOLO detection/segmentation & SAM2/MobileSAM only).",
        )
        btn_scan = QPushButton("Scan Local Models")
        btn_scan.setObjectName("PrimaryButton")
        btn_scan.clicked.connect(self._scan)
        btn_add = QPushButton("Register Checkpoint (.pt)...")
        btn_add.clicked.connect(self._register)
        hdr.actions_layout.addWidget(btn_scan)
        hdr.actions_layout.addWidget(btn_add)
        root.addWidget(hdr)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Name", "Family", "Task", "Available", "Weights Path"])
        root.addWidget(self.table, stretch=1)

    def refresh(self) -> None:
        self.table.setRowCount(0)
        for idx, m in enumerate(self.ctx.models.list_models()):
            self.table.insertRow(idx)
            for col, val in enumerate((m.name, m.family, m.task_type, "Yes" if m.is_available else "No", m.weights_path)):
                self.table.setItem(idx, col, QTableWidgetItem(val))

    def _scan(self) -> None:
        self.ctx.models.discover_local_models(include_shared_models=True)
        self.ctx.signals.models_updated.emit()
        self.refresh()

    def _register(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLO or SAM Checkpoint", str(self.ctx.config.models_dir), "PyTorch Weights (*.pt)")
        if not path:
            return
        try:
            self.ctx.models.register_checkpoint(Path(path))
            self.ctx.signals.models_updated.emit()
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Model Registration Error", str(exc))


class SettingsPage(QWidget):
    """11. Settings: isolated V2 device, SAM gating, confidence tiers, and auto-approve policy."""

    def __init__(self, ctx: V2ApplicationContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        hdr = PageHeader("V2 Settings", f"Independent workspace: {ctx.config.workspace_root}")
        save_btn = QPushButton("Save V2 Settings")
        save_btn.setObjectName("SuccessButton")
        save_btn.clicked.connect(self._save)
        hdr.actions_layout.addWidget(save_btn)
        root.addWidget(hdr)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(14, 14, 14, 14)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda:0"])
        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(128, 2048)
        self.imgsz_spin.setSingleStep(32)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 64)
        self.high_conf_spin = QDoubleSpinBox()
        self.high_conf_spin.setRange(0.1, 0.99)
        self.high_conf_spin.setSingleStep(0.05)
        self.med_conf_spin = QDoubleSpinBox()
        self.med_conf_spin.setRange(0.05, 0.95)
        self.med_conf_spin.setSingleStep(0.05)
        self.sam_box_iou_spin = QDoubleSpinBox()
        self.sam_box_iou_spin.setRange(0.05, 0.95)
        self.sam_box_iou_spin.setSingleStep(0.05)
        self.auto_approve_chk = QCheckBox("Allow automatic approval of High-Confidence clean predictions")
        self.unload_chk = QCheckBox("Unload YOLO/SAM models from RAM after job completion")
        self.no_det_combo = QComboBox()
        self.no_det_combo.addItems(["queue_for_inspection", "manual_empty_confirm"])

        form.addRow("Default Compute Device", self.device_combo)
        form.addRow("Default YOLO Image Size", self.imgsz_spin)
        form.addRow("Default Batch Size", self.batch_spin)
        form.addRow("High Confidence Threshold", self.high_conf_spin)
        form.addRow("Medium Confidence Threshold", self.med_conf_spin)
        form.addRow("SAM Min Box IoU", self.sam_box_iou_spin)
        form.addRow("No-Detection Policy", self.no_det_combo)
        form.addRow("", self.auto_approve_chk)
        form.addRow("", self.unload_chk)
        root.addWidget(card)
        root.addStretch(1)

    def refresh(self) -> None:
        c = self.ctx.config
        self.device_combo.setCurrentText(c.default_device)
        self.imgsz_spin.setValue(c.default_imgsz)
        self.batch_spin.setValue(c.batch_size)
        self.high_conf_spin.setValue(c.high_confidence_threshold)
        self.med_conf_spin.setValue(c.medium_confidence_threshold)
        self.sam_box_iou_spin.setValue(c.sam_min_box_iou)
        self.no_det_combo.setCurrentText(c.no_detection_policy)
        self.auto_approve_chk.setChecked(c.auto_approve_high_confidence)
        self.unload_chk.setChecked(c.unload_after_job)

    def _save(self) -> None:
        c = self.ctx.config
        c.default_device = self.device_combo.currentText()
        c.default_imgsz = self.imgsz_spin.value()
        c.batch_size = self.batch_spin.value()
        c.high_confidence_threshold = self.high_conf_spin.value()
        c.medium_confidence_threshold = self.med_conf_spin.value()
        c.sam_min_box_iou = self.sam_box_iou_spin.value()
        c.no_detection_policy = self.no_det_combo.currentText()
        c.auto_approve_high_confidence = self.auto_approve_chk.isChecked()
        c.unload_after_job = self.unload_chk.isChecked()
        self.ctx.config_manager.save()
        QMessageBox.information(self, "Saved", "V2 configuration saved independently.")
