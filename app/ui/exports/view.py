"""Dataset Export Center UI: split datasets, validate, package ZIPs, and review export reports."""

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
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import ReviewStatus
from app.core.context import AppContext
from app.modules.export_engine.service import FORMAT_ADAPTERS
from app.ui.widgets.common import PageHeader
from app.workers.base_worker import FunctionWorker


class ExportsPage(QWidget):
    """Configure train/val/test splits, select export format, and generate training-ready bundles."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._build_ui()
        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = PageHeader(
            "Dataset Export Center",
            "Export validated datasets in YOLO Detection, YOLO Segmentation, COCO JSON, or Pascal VOC XML.",
        )
        self.export_btn = QPushButton("Export Dataset")
        self.export_btn.setObjectName("PrimaryButton")
        self.export_btn.clicked.connect(self._run_export)
        header.actions_layout.addWidget(self.export_btn)
        root.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Export Config Card
        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        cfg_layout = QVBoxLayout(cfg_card)
        cfg_layout.setContentsMargins(16, 14, 16, 14)

        form = QFormLayout()
        form.setSpacing(9)

        self.dataset_combo = QComboBox()
        self.format_combo = QComboBox()
        self.format_combo.addItems(list(FORMAT_ADAPTERS.keys()))

        split_row = QHBoxLayout()
        self.train_spin = QDoubleSpinBox()
        self.train_spin.setRange(0.0, 1.0)
        self.train_spin.setSingleStep(0.05)
        self.train_spin.setValue(0.70)
        self.val_spin = QDoubleSpinBox()
        self.val_spin.setRange(0.0, 1.0)
        self.val_spin.setSingleStep(0.05)
        self.val_spin.setValue(0.20)
        self.test_spin = QDoubleSpinBox()
        self.test_spin.setRange(0.0, 1.0)
        self.test_spin.setSingleStep(0.05)
        self.test_spin.setValue(0.10)
        apply_split_btn = QPushButton("Apply Split")
        apply_split_btn.clicked.connect(self._apply_split)
        split_row.addWidget(QLabel("Train:"))
        split_row.addWidget(self.train_spin)
        split_row.addWidget(QLabel("Val:"))
        split_row.addWidget(self.val_spin)
        split_row.addWidget(QLabel("Test:"))
        split_row.addWidget(self.test_spin)
        split_row.addWidget(apply_split_btn)

        out_row = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("(Auto-generated inside configured exports directory)")
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_out)
        out_row.addWidget(self.out_edit, stretch=1)
        out_row.addWidget(browse_btn)

        self.chk_include_gt = QCheckBox("Include Verified Ground Truth reference annotations")
        self.chk_include_gt.setChecked(True)
        self.chk_include_ai = QCheckBox("Include unreviewed AI predictions (unchecked = trusted human annotations only)")
        self.chk_zip = QCheckBox("Generate ZIP archive alongside exported folder")
        self.chk_box_poly = QCheckBox("Convert box-only items to 4-point polygons when exporting YOLO Segmentation")

        form.addRow("Dataset *", self.dataset_combo)
        form.addRow("Export Format *", self.format_combo)
        form.addRow("Train / Val / Test", split_row)
        form.addRow("Output Directory", out_row)
        form.addRow("Review Filter", self.chk_include_gt)
        form.addRow("", self.chk_include_ai)
        form.addRow("Packaging", self.chk_zip)
        form.addRow("Geometry Fallback", self.chk_box_poly)

        cfg_layout.addLayout(form)
        cfg_layout.addStretch(1)

        # Right: Export History & Report
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(14, 14, 14, 14)

        hist_lbl = QLabel("Export History")
        hist_lbl.setObjectName("SectionTitle")
        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(["Format", "Images", "Annotations", "Output Path"])
        self.history_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.currentCellChanged.connect(self._on_export_selected)

        rep_lbl = QLabel("Validation & Export Report")
        rep_lbl.setObjectName("SectionTitle")
        self.report_txt = QPlainTextEdit()
        self.report_txt.setReadOnly(True)
        self.report_txt.setStyleSheet('font-family: "Consolas", monospace; font-size: 12px;')

        right_layout.addWidget(hist_lbl)
        right_layout.addWidget(self.history_table, stretch=1)
        right_layout.addWidget(rep_lbl)
        right_layout.addWidget(self.report_txt, stretch=1)

        splitter.addWidget(cfg_card)
        splitter.addWidget(right_card)
        splitter.setSizes([500, 520])
        root.addWidget(splitter, stretch=1)

    def refresh(self) -> None:
        pid = self.ctx.active_project_id
        self.dataset_combo.clear()
        self.history_table.setRowCount(0)
        if not pid:
            return

        datasets = self.ctx.dataset_manager.list_datasets(pid)
        preferred_ds = self.ctx.active_target_dataset_id or self.ctx.active_dataset_id
        sel_idx = 0
        for i, ds in enumerate(datasets):
            role_tag = getattr(ds, "role", "target").upper()
            self.dataset_combo.addItem(f"[{role_tag}] {ds.name} (v{ds.version} • {ds.image_count} imgs)", ds.id)
            if ds.id == preferred_ds:
                sel_idx = i
        if datasets:
            self.dataset_combo.setCurrentIndex(sel_idx)

        exports = self.ctx.export_engine.list_exports(pid)
        self.history_table.setRowCount(len(exports))
        for r, ex in enumerate(exports):
            rep = ex.report or {}
            fmt_item = QTableWidgetItem(ex.format_name)
            fmt_item.setData(Qt.ItemDataRole.UserRole, ex)
            self.history_table.setItem(r, 0, fmt_item)
            self.history_table.setItem(r, 1, QTableWidgetItem(str(rep.get("exported_images", 0))))
            self.history_table.setItem(r, 2, QTableWidgetItem(str(rep.get("exported_annotations", 0))))
            self.history_table.setItem(r, 3, QTableWidgetItem(ex.output_path))

    def _browse_out(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose Export Directory")
        if folder:
            self.out_edit.setText(folder)

    def _apply_split(self) -> None:
        ds_id = self.dataset_combo.currentData()
        if not ds_id:
            return
        try:
            counts = self.ctx.export_engine.apply_dataset_split(
                str(ds_id),
                train_ratio=float(self.train_spin.value()),
                val_ratio=float(self.val_spin.value()),
                test_ratio=float(self.test_spin.value()),
            )
            self.ctx.signals.datasets_updated.emit(self.ctx.active_project_id or "")
            QMessageBox.information(self, "Split Applied", f"Dataset split updated: {counts}")
        except Exception as exc:
            QMessageBox.warning(self, "Split Failed", str(exc))

    def _run_export(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.dataset_combo.currentData()
        if not pid or not ds_id:
            QMessageBox.information(self, "Missing Selection", "Select an active project and dataset first.")
            return

        statuses = [
            ReviewStatus.APPROVED.value,
            ReviewStatus.CORRECTED.value,
            ReviewStatus.MANUAL.value,
        ]
        if self.chk_include_gt.isChecked():
            statuses.append(ReviewStatus.VERIFIED_GROUND_TRUTH.value)
        if self.chk_include_ai.isChecked():
            statuses.append(ReviewStatus.AI_GENERATED.value)

        out_text = self.out_edit.text().strip()
        out_dir = Path(out_text) if out_text else None
        fmt = self.format_combo.currentText()
        ratios = (float(self.train_spin.value()), float(self.val_spin.value()), float(self.test_spin.value()))

        self.export_btn.setEnabled(False)
        worker = FunctionWorker(
            self.ctx.export_engine.export_dataset,
            project_id=pid,
            dataset_id=str(ds_id),
            format_name=fmt,
            output_dir=out_dir,
            trusted_statuses=statuses,
            create_zip=self.chk_zip.isChecked(),
            strict_types=fmt in {"coco_detection", "coco_segmentation", "yolo_detection", "yolo_segmentation"},
            allow_box_to_poly_fallback=self.chk_box_poly.isChecked(),
            split_ratios=ratios,
        )
        worker.signals.result.connect(self._on_export_done)
        worker.signals.error.connect(lambda err: QMessageBox.critical(self, "Export Failed", err.splitlines()[0]))
        worker.signals.finished.connect(lambda: self.export_btn.setEnabled(True))
        self.ctx.thread_pool.start(worker)

    def _on_export_done(self, payload) -> None:
        record, report = payload
        self.refresh()
        self.report_txt.setPlainText(json.dumps(record.report, indent=2))
        msg = f"Exported {report.exported_images} images and {report.exported_annotations} annotations to:\n{record.output_path}"
        if record.archive_path:
            msg += f"\n\nZIP Archive:\n{record.archive_path}"
        QMessageBox.information(self, "Export Complete", msg)

    def _on_export_selected(self, row: int, _c: int, _pr: int, _pc: int) -> None:
        if row < 0:
            return
        item = self.history_table.item(row, 0)
        if not item:
            return
        ex = item.data(Qt.ItemDataRole.UserRole)
        if ex:
            self.report_txt.setPlainText(json.dumps(ex.report, indent=2))
