"""Two-Dataset Upload UI: Annotated Reference Dataset (Card 1) and Unannotated Target Dataset (Card 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import DatasetRole
from app.core.context import AppContext
from app.core.exceptions import AutoAnnotationsError
from app.ui.theme import COLORS
from app.ui.widgets.common import PageHeader
from app.workers.base_worker import CancellationToken, FunctionWorker


class UploadDatasetPage(QWidget):
    """Dedicated two-dataset upload and validation screen keeping Reference and Target roles independent."""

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
        self._last_import_role: str | None = None

        self._build_ui()
        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.ctx.signals.annotations_updated.connect(lambda _pid: self.refresh())
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        header = PageHeader(
            "Upload Dataset — Reference & Target",
            "Keep your Annotated Reference Dataset separate from your Unannotated Target Dataset.",
        )
        header.title_lbl.setWordWrap(True)
        header.title_lbl.setMinimumWidth(0)
        self.copy_chk = QCheckBox("Copy files to workspace storage")
        self.copy_chk.setToolTip("Copy imported files into managed workspace storage (originals remain untouched)")
        self.copy_chk.setChecked(True)
        header.actions_layout.addWidget(self.copy_chk)
        root.addWidget(header)

        # Progress bar row for background imports
        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.cancel_btn = QPushButton("Cancel Import")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_active_task)
        prog_row.addWidget(self.progress_bar, stretch=1)
        prog_row.addWidget(self.cancel_btn)
        root.addLayout(prog_row)

        # Two Independent Dataset Cards side by side (no scrollbars, responsive 50/50 split)
        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)

        # ── CARD 1: Annotated Dataset — Reference Images ─────────────────────────
        ref_card = QFrame()
        ref_card.setObjectName("DatasetRoleCard")
        ref_card.setMinimumWidth(0)
        ref_layout = QVBoxLayout(ref_card)
        ref_layout.setContentsMargins(14, 10, 14, 10)
        ref_layout.setSpacing(7)

        ref_head = QHBoxLayout()
        ref_title = QLabel("Annotated Dataset — Reference Images")
        ref_title.setObjectName("SectionTitle")
        ref_title.setWordWrap(True)
        ref_title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        ref_title.setMinimumWidth(0)
        ref_badge = QLabel("REFERENCE GT")
        ref_badge.setStyleSheet(
            f"background-color: #064E3B; color: {COLORS['emerald']}; "
            "padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 700;"
        )
        ref_head.addWidget(ref_title)
        ref_head.addStretch(1)
        ref_head.addWidget(ref_badge)
        ref_layout.addLayout(ref_head)

        ref_desc = QLabel(
            "Provide annotated examples (YOLO Det/Seg, boxes, polygons, COCO JSON) to guide AI prediction."
        )
        ref_desc.setWordWrap(True)
        ref_desc.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        ref_desc.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px; background: transparent;")
        ref_layout.addWidget(ref_desc)

        ref_sel_row = QHBoxLayout()
        ref_sel_row.addWidget(QLabel("Active Reference:"))
        self.ref_dataset_combo = QComboBox()
        self.ref_dataset_combo.setMinimumWidth(0)
        self.ref_dataset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.ref_dataset_combo.currentIndexChanged.connect(self._on_ref_combo_changed)
        ref_sel_row.addWidget(self.ref_dataset_combo, stretch=1)
        ref_layout.addLayout(ref_sel_row)

        ref_upload_row1 = QHBoxLayout()
        ref_upload_row1.setSpacing(6)
        self.btn_ref_yolo = QPushButton("YOLO Dataset...")
        self.btn_ref_yolo.setToolTip("Upload an existing YOLO Detection or Segmentation annotated dataset")
        self.btn_ref_yolo.setObjectName("SuccessButton")
        self.btn_ref_yolo.clicked.connect(self._import_reference_yolo)
        self.btn_ref_folder = QPushButton("Folder / JSON...")
        self.btn_ref_folder.setToolTip("Upload an annotated image folder with YOLO .txt, COCO JSON, or overlays")
        self.btn_ref_folder.clicked.connect(self._import_reference_folder)
        ref_upload_row1.addWidget(self.btn_ref_yolo, stretch=1)
        ref_upload_row1.addWidget(self.btn_ref_folder, stretch=1)
        self.ref_class_mapping = {}
        map_button = QPushButton("Class Map…")
        map_button.clicked.connect(self._edit_reference_class_mapping)
        ref_upload_row1.addWidget(map_button)
        ref_layout.addLayout(ref_upload_row1)

        ref_upload_row2 = QHBoxLayout()
        ref_upload_row2.setSpacing(6)
        self.btn_ref_zip = QPushButton("Annotated ZIP...")
        self.btn_ref_zip.setToolTip("Upload a ZIP archive containing annotated reference images & labels")
        self.btn_ref_zip.clicked.connect(self._import_reference_zip)
        self.btn_ref_studio = QPushButton("Reference Studio")
        self.btn_ref_studio.setToolTip("Open Reference Management to manually pick or inspect reference examples")
        self.btn_ref_studio.clicked.connect(lambda: self._go("reference"))
        ref_upload_row2.addWidget(self.btn_ref_zip, stretch=1)
        ref_upload_row2.addWidget(self.btn_ref_studio, stretch=1)
        ref_layout.addLayout(ref_upload_row2)

        ref_auto_row = QHBoxLayout()
        ref_auto_row.setSpacing(6)
        ref_auto_row.addWidget(QLabel("Refs:"))
        self.ref_count_spin = QSpinBox()
        self.ref_count_spin.setRange(1, 500)
        self.ref_count_spin.setValue(25)
        self.btn_auto_select_ref = QPushButton("Auto-Select N")
        self.btn_auto_select_ref.setToolTip("Automatically select N evenly spaced reference images")
        self.btn_auto_select_ref.clicked.connect(self._auto_select_references)
        self.btn_validate_ref = QPushButton("Validate GT")
        self.btn_validate_ref.setToolTip("Verify reference annotations and class compatibility")
        self.btn_validate_ref.clicked.connect(self._validate_reference_dataset)
        ref_auto_row.addWidget(self.ref_count_spin)
        ref_auto_row.addWidget(self.btn_auto_select_ref, stretch=1)
        ref_auto_row.addWidget(self.btn_validate_ref, stretch=1)
        ref_layout.addLayout(ref_auto_row)

        ref_meta = QFrame()
        ref_meta.setObjectName("Card")
        ref_form = QFormLayout(ref_meta)
        ref_form.setContentsMargins(10, 8, 10, 8)
        ref_form.setSpacing(4)
        self.ref_name_lbl = QLabel("—")
        self.ref_images_lbl = QLabel("0")
        self.ref_anns_lbl = QLabel("0")
        self.ref_classes_lbl = QLabel("0")
        self.ref_import_status_lbl = QLabel("Not imported")
        self.ref_validation_status_lbl = QLabel("Pending validation")
        self.ref_path_lbl = QLabel("—")
        self.ref_path_lbl.setWordWrap(True)
        for lbl in (
            self.ref_name_lbl,
            self.ref_images_lbl,
            self.ref_anns_lbl,
            self.ref_classes_lbl,
            self.ref_import_status_lbl,
            self.ref_validation_status_lbl,
            self.ref_path_lbl,
        ):
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            lbl.setStyleSheet("background: transparent;")
        ref_form.addRow("Dataset Name:", self.ref_name_lbl)
        ref_form.addRow("Image Count:", self.ref_images_lbl)
        ref_form.addRow("Annotation Count:", self.ref_anns_lbl)
        ref_form.addRow("Class Count:", self.ref_classes_lbl)
        ref_form.addRow("Import Status:", self.ref_import_status_lbl)
        ref_form.addRow("Validation Status:", self.ref_validation_status_lbl)
        ref_form.addRow("Dataset Path:", self.ref_path_lbl)
        ref_layout.addWidget(ref_meta)

        self.ref_report_txt = QTextEdit()
        self.ref_report_txt.setReadOnly(True)
        self.ref_report_txt.setMinimumHeight(46)
        self.ref_report_txt.setMaximumHeight(68)
        self.ref_report_txt.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ref_report_txt.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ref_report_txt.setPlaceholderText("Reference validation status summary...")
        ref_layout.addWidget(self.ref_report_txt)

        # ── CARD 2: Unannotated Dataset — Target Images ─────────────────────────
        tgt_card = QFrame()
        tgt_card.setObjectName("DatasetRoleCard")
        tgt_card.setMinimumWidth(0)
        tgt_layout = QVBoxLayout(tgt_card)
        tgt_layout.setContentsMargins(14, 10, 14, 10)
        tgt_layout.setSpacing(7)

        tgt_head = QHBoxLayout()
        tgt_title = QLabel("Unannotated Dataset — Target Images")
        tgt_title.setObjectName("SectionTitle")
        tgt_title.setWordWrap(True)
        tgt_title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tgt_title.setMinimumWidth(0)
        tgt_badge = QLabel("UNANNOTATED TARGET")
        tgt_badge.setStyleSheet(
            f"background-color: #0C4A6E; color: {COLORS['cyan']}; "
            "padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 700;"
        )
        tgt_head.addWidget(tgt_title)
        tgt_head.addStretch(1)
        tgt_head.addWidget(tgt_badge)
        tgt_layout.addLayout(tgt_head)

        tgt_desc = QLabel(
            "Provide unannotated images or MP4 videos for AI prediction. Originals remain untouched."
        )
        tgt_desc.setWordWrap(True)
        tgt_desc.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        tgt_desc.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px; background: transparent;")
        tgt_layout.addWidget(tgt_desc)

        tgt_sel_row = QHBoxLayout()
        tgt_sel_row.addWidget(QLabel("Active Target:"))
        self.target_dataset_combo = QComboBox()
        self.target_dataset_combo.setMinimumWidth(0)
        self.target_dataset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.target_dataset_combo.currentIndexChanged.connect(self._on_target_combo_changed)
        tgt_sel_row.addWidget(self.target_dataset_combo, stretch=1)
        tgt_layout.addLayout(tgt_sel_row)

        tgt_upload_row1 = QHBoxLayout()
        tgt_upload_row1.setSpacing(6)
        self.btn_tgt_folder = QPushButton("Image Folder...")
        self.btn_tgt_folder.setToolTip("Upload a folder of unannotated target images")
        self.btn_tgt_folder.setObjectName("PrimaryButton")
        self.btn_tgt_folder.clicked.connect(self._import_target_folder)
        self.btn_tgt_files = QPushButton("Select Images...")
        self.btn_tgt_files.setToolTip("Select individual image files to annotate")
        self.btn_tgt_files.clicked.connect(self._import_target_files)
        tgt_upload_row1.addWidget(self.btn_tgt_folder, stretch=1)
        tgt_upload_row1.addWidget(self.btn_tgt_files, stretch=1)
        tgt_layout.addLayout(tgt_upload_row1)

        tgt_upload_row2 = QHBoxLayout()
        tgt_upload_row2.setSpacing(6)
        self.btn_tgt_zip = QPushButton("Target ZIP...")
        self.btn_tgt_zip.setToolTip("Upload a ZIP archive of target images")
        self.btn_tgt_zip.clicked.connect(self._import_target_zip)
        self.btn_tgt_video = QPushButton("MP4 Video...")
        self.btn_tgt_video.setToolTip("Extract frames from an MP4 video into a Target Dataset")
        self.btn_tgt_video.clicked.connect(self._import_target_video)
        tgt_upload_row2.addWidget(self.btn_tgt_zip, stretch=1)
        tgt_upload_row2.addWidget(self.btn_tgt_video, stretch=1)
        tgt_layout.addLayout(tgt_upload_row2)

        tgt_inspect_row = QHBoxLayout()
        tgt_inspect_row.setSpacing(6)
        self.btn_tgt_existing = QPushButton("Existing Dataset...")
        self.btn_tgt_existing.setToolTip("Import an existing dataset folder as a Target Dataset")
        self.btn_tgt_existing.clicked.connect(self._import_target_yolo)
        self.btn_inspect_target = QPushButton("Inspect Quality")
        self.btn_inspect_target.setToolTip("Run duplicate & corrupt image inspection on the active Target Dataset")
        self.btn_inspect_target.clicked.connect(self._inspect_target_dataset)
        tgt_inspect_row.addWidget(self.btn_tgt_existing, stretch=1)
        tgt_inspect_row.addWidget(self.btn_inspect_target, stretch=1)
        tgt_layout.addLayout(tgt_inspect_row)

        tgt_meta = QFrame()
        tgt_meta.setObjectName("Card")
        tgt_form = QFormLayout(tgt_meta)
        tgt_form.setContentsMargins(10, 8, 10, 8)
        tgt_form.setSpacing(4)
        self.target_name_lbl = QLabel("—")
        self.target_images_lbl = QLabel("0")
        self.target_anns_lbl = QLabel("0")
        self.target_classes_lbl = QLabel("0")
        self.target_import_status_lbl = QLabel("Not imported")
        self.target_validation_status_lbl = QLabel("Pending inspection")
        self.target_path_lbl = QLabel("—")
        self.target_path_lbl.setWordWrap(True)
        for lbl in (
            self.target_name_lbl,
            self.target_images_lbl,
            self.target_anns_lbl,
            self.target_classes_lbl,
            self.target_import_status_lbl,
            self.target_validation_status_lbl,
            self.target_path_lbl,
        ):
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            lbl.setStyleSheet("background: transparent;")
        tgt_form.addRow("Dataset Name:", self.target_name_lbl)
        tgt_form.addRow("Image Count:", self.target_images_lbl)
        tgt_form.addRow("Annotation Count:", self.target_anns_lbl)
        tgt_form.addRow("Class Count:", self.target_classes_lbl)
        tgt_form.addRow("Import Status:", self.target_import_status_lbl)
        tgt_form.addRow("Validation Status:", self.target_validation_status_lbl)
        tgt_form.addRow("Dataset Path:", self.target_path_lbl)
        tgt_layout.addWidget(tgt_meta)

        self.target_report_txt = QTextEdit()
        self.target_report_txt.setReadOnly(True)
        self.target_report_txt.setMinimumHeight(46)
        self.target_report_txt.setMaximumHeight(68)
        self.target_report_txt.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.target_report_txt.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.target_report_txt.setPlaceholderText("Target quality inspection report (corrupt, duplicates, dimensions)...")
        tgt_layout.addWidget(self.target_report_txt)

        cards_row.addWidget(ref_card, stretch=1)
        cards_row.addWidget(tgt_card, stretch=1)
        root.addLayout(cards_row, stretch=1)

        # Bottom Combined Dataset Summary Banner + Proceed CTA
        summary_card = QFrame()
        summary_card.setObjectName("Card")
        sum_row = QHBoxLayout(summary_card)
        sum_row.setContentsMargins(14, 9, 14, 9)
        sum_row.setSpacing(12)

        self.combined_summary_lbl = QLabel("Combined Dataset Summary: Select or upload datasets above.")
        self.combined_summary_lbl.setWordWrap(True)
        self.combined_summary_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.combined_summary_lbl.setStyleSheet(f"color: {COLORS['text_primary']}; font-weight: 500; background: transparent;")

        self.proceed_btn = QPushButton("Proceed to Auto Annotate →")
        self.proceed_btn.setObjectName("PrimaryButton")
        self.proceed_btn.setMinimumHeight(34)
        self.proceed_btn.clicked.connect(lambda: self._go("auto_annotate"))

        sum_row.addWidget(self.combined_summary_lbl, stretch=1)
        sum_row.addWidget(self.proceed_btn)
        root.addWidget(summary_card)

    def _go(self, key: str) -> None:
        if self.navigate_cb is not None:
            self.navigate_cb(key)

    def _require_project(self) -> str | None:
        if not self.ctx.active_project_id:
            QMessageBox.information(self, "Select Project", "Create or activate a project on the Projects page first.")
            return None
        return self.ctx.active_project_id

    def refresh(self) -> None:
        pid = self.ctx.active_project_id
        self.ref_dataset_combo.blockSignals(True)
        self.target_dataset_combo.blockSignals(True)
        self.ref_dataset_combo.clear()
        self.target_dataset_combo.clear()

        if pid:
            ref_ds = self.ctx.dataset_manager.list_datasets(pid, role=DatasetRole.REFERENCE.value)
            tgt_ds = self.ctx.dataset_manager.list_datasets(pid, role=DatasetRole.TARGET.value)
            all_ds = self.ctx.dataset_manager.list_datasets(pid)

            for ds in ref_ds:
                self.ref_dataset_combo.addItem(f"{ds.name} ({ds.image_count} imgs)", ds.id)
            if not ref_ds and all_ds:
                # Allow reusing any existing dataset explicitly if none marked reference yet
                for ds in all_ds:
                    self.ref_dataset_combo.addItem(f"{ds.name} ({ds.image_count} imgs • {ds.role})", ds.id)

            for ds in tgt_ds:
                self.target_dataset_combo.addItem(f"{ds.name} ({ds.image_count} imgs)", ds.id)

            # Restore or pick active selections
            if self.ctx.active_reference_dataset_id:
                idx = self.ref_dataset_combo.findData(self.ctx.active_reference_dataset_id)
                if idx >= 0:
                    self.ref_dataset_combo.setCurrentIndex(idx)
            elif self.ref_dataset_combo.count() > 0:
                self.ref_dataset_combo.setCurrentIndex(0)
            self.ctx.active_reference_dataset_id = self.ref_dataset_combo.currentData()

            if self.ctx.active_target_dataset_id:
                idx = self.target_dataset_combo.findData(self.ctx.active_target_dataset_id)
                if idx >= 0:
                    self.target_dataset_combo.setCurrentIndex(idx)
            elif self.target_dataset_combo.count() > 0:
                self.target_dataset_combo.setCurrentIndex(0)
            self.ctx.active_target_dataset_id = self.target_dataset_combo.currentData()
            if self.ctx.active_target_dataset_id:
                self.ctx.active_dataset_id = self.ctx.active_target_dataset_id

        self.ref_dataset_combo.blockSignals(False)
        self.target_dataset_combo.blockSignals(False)
        self._refresh_cards_metadata()

    def _on_ref_combo_changed(self) -> None:
        self.ctx.active_reference_dataset_id = self.ref_dataset_combo.currentData()
        self._refresh_cards_metadata()

    def _on_target_combo_changed(self) -> None:
        ds_id = self.target_dataset_combo.currentData()
        self.ctx.active_target_dataset_id = ds_id
        if ds_id:
            self.ctx.active_dataset_id = ds_id
        self._refresh_cards_metadata()

    def _refresh_cards_metadata(self) -> None:
        ref_id = self.ctx.active_reference_dataset_id
        tgt_id = self.ctx.active_target_dataset_id

        ref_metrics: dict[str, Any] = {}
        if ref_id:
            ref_metrics = self.ctx.dataset_manager.dataset_role_metrics(ref_id)
        if ref_metrics:
            ds = ref_metrics["dataset"]
            ann_cnt = int(ref_metrics["annotation_count"])
            cls_cnt = int(ref_metrics["class_count"])
            self.ref_name_lbl.setText(f"{ds.name} (v{ds.version})")
            self.ref_images_lbl.setText(str(ref_metrics["image_count"]))
            self.ref_anns_lbl.setText(str(ann_cnt))
            self.ref_classes_lbl.setText(str(cls_cnt))
            self.ref_import_status_lbl.setText(f"Imported ({ds.source_type})")
            if ann_cnt > 0 and cls_cnt > 0:
                self.ref_validation_status_lbl.setText(f"Ready ({ann_cnt} GT labels, {cls_cnt} classes)")
                self.ref_validation_status_lbl.setStyleSheet(f"color: {COLORS['emerald']}; background: transparent; font-weight: 600;")
            else:
                self.ref_validation_status_lbl.setText("Needs annotated labels / verification")
                self.ref_validation_status_lbl.setStyleSheet(f"color: {COLORS['accent']}; background: transparent; font-weight: 600;")
            path_txt = ds.source_path or ds.managed_path or "—"
            self.ref_path_lbl.setText(path_txt)
            self.ref_path_lbl.setToolTip(path_txt)
        else:
            self.ref_name_lbl.setText("None selected")
            self.ref_images_lbl.setText("0")
            self.ref_anns_lbl.setText("0")
            self.ref_classes_lbl.setText("0")
            self.ref_import_status_lbl.setText("Not imported")
            self.ref_validation_status_lbl.setText("Optional (upload or reuse annotated dataset)")
            self.ref_validation_status_lbl.setStyleSheet(f"color: {COLORS['text_muted']}; background: transparent;")
            self.ref_path_lbl.setText("—")

        tgt_metrics: dict[str, Any] = {}
        if tgt_id:
            tgt_metrics = self.ctx.dataset_manager.dataset_role_metrics(tgt_id)
        if tgt_metrics:
            ds = tgt_metrics["dataset"]
            corrupt = int(ds.metadata.get("corrupt_images", 0))
            self.target_name_lbl.setText(f"{ds.name} (v{ds.version})")
            self.target_images_lbl.setText(str(tgt_metrics["image_count"]))
            self.target_anns_lbl.setText(str(tgt_metrics["annotation_count"]))
            self.target_classes_lbl.setText(str(tgt_metrics["class_count"]))
            self.target_import_status_lbl.setText(f"Imported ({ds.source_type})")
            if tgt_metrics["image_count"] > 0 and corrupt == 0:
                self.target_validation_status_lbl.setText(f"Valid ({tgt_metrics['image_count']} images ready)")
                self.target_validation_status_lbl.setStyleSheet(f"color: {COLORS['emerald']}; background: transparent; font-weight: 600;")
            elif corrupt > 0:
                self.target_validation_status_lbl.setText(f"Warning: {corrupt} corrupt image(s)")
                self.target_validation_status_lbl.setStyleSheet(f"color: {COLORS['accent']}; background: transparent; font-weight: 600;")
            else:
                self.target_validation_status_lbl.setText("Empty dataset")
                self.target_validation_status_lbl.setStyleSheet(f"color: {COLORS['rose']}; background: transparent;")
            t_path_txt = ds.source_path or ds.managed_path or "—"
            self.target_path_lbl.setText(t_path_txt)
            self.target_path_lbl.setToolTip(t_path_txt)
        else:
            self.target_name_lbl.setText("None selected")
            self.target_images_lbl.setText("0")
            self.target_anns_lbl.setText("0")
            self.target_classes_lbl.setText("0")
            self.target_import_status_lbl.setText("Not imported")
            self.target_validation_status_lbl.setText("Required before running Auto Annotate")
            self.target_validation_status_lbl.setStyleSheet(f"color: {COLORS['text_muted']}; background: transparent;")
            self.target_path_lbl.setText("—")

        # Combined Dataset Summary
        ref_summary = (
            f"Reference: '{ref_metrics['dataset'].name}' ({ref_metrics['image_count']} imgs, "
            f"{ref_metrics['annotation_count']} GT anns, {ref_metrics['class_count']} classes)"
            if ref_metrics
            else "Reference: None (direct YOLO / zero-shot mode available)"
        )
        tgt_summary = (
            f"Target: '{tgt_metrics['dataset'].name}' ({tgt_metrics['image_count']} imgs, "
            f"{tgt_metrics['annotation_count']} existing anns)"
            if tgt_metrics
            else "Target: None"
        )
        readiness = "Ready for Auto Annotation!" if tgt_metrics and tgt_metrics["image_count"] > 0 else "Upload a Target Dataset to begin."
        self.combined_summary_lbl.setText(f"{ref_summary}   |   {tgt_summary}   —   {readiness}")

    # ── Background Import Runner ─────────────────────────────────────────────────
    def _launch_background_import(self, dataset_role: str, fn: Any, *args: Any, **kwargs: Any) -> None:
        token = CancellationToken()
        self._active_token = token
        self._last_import_role = dataset_role
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.cancel_btn.setVisible(True)

        kwargs.setdefault("role", dataset_role)
        worker = FunctionWorker(fn, *args, token=token, pass_progress=True, **kwargs)
        worker.signals.progress.connect(self._on_worker_progress)
        worker.signals.result.connect(self._on_import_complete)
        worker.signals.error.connect(self._on_worker_error)
        worker.signals.cancelled.connect(self._on_worker_cancelled)
        worker.signals.finished.connect(self._on_worker_finished)
        self.ctx.thread_pool.start(worker)

    def _on_worker_progress(self, cur: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(cur)
        self.progress_bar.setFormat(msg)

    def _on_import_complete(self, summary: Any) -> None:
        if isinstance(summary, dict) and "dataset_id" in summary:
            self.ctx.active_reference_dataset_id = summary["dataset_id"]
            pid = self.ctx.active_project_id or ""
            self.ctx.signals.datasets_updated.emit(pid)
            self.ctx.signals.annotations_updated.emit(pid)
            self.ref_report_txt.setPlainText(
                f"Imported {summary.get('imported_images', 0)} reference image(s), "
                f"{summary.get('imported_annotations', 0)} ground-truth annotations, "
                f"classes={summary.get('classes', [])}"
            )
            return
        ds = getattr(summary, "dataset", None)
        if ds is not None:
            if getattr(ds, "role", DatasetRole.TARGET.value) == DatasetRole.REFERENCE.value:
                self.ctx.active_reference_dataset_id = ds.id
            else:
                self.ctx.active_target_dataset_id = ds.id
                self.ctx.active_dataset_id = ds.id
            self.ctx.signals.datasets_updated.emit(ds.project_id)
            QMessageBox.information(
                self,
                "Import Complete",
                f"Role: {ds.role.upper()}\nDataset: {ds.name}\n"
                f"Valid images: {summary.valid_images}\n"
                f"Corrupt images: {summary.corrupt_images}\n"
                f"Imported annotations: {summary.imported_annotations}",
            )

    def _on_worker_error(self, err: str) -> None:
        QMessageBox.critical(self, "Import Failed", err.splitlines()[0])

    def _on_worker_cancelled(self) -> None:
        QMessageBox.information(self, "Cancelled", "Dataset import was cancelled.")

    def _on_worker_finished(self) -> None:
        self._active_token = None
        self.progress_bar.setVisible(False)
        self.cancel_btn.setVisible(False)

    def _cancel_active_task(self) -> None:
        if self._active_token:
            self._active_token.cancel()

    # ── Card 1 (Reference Dataset) Actions ───────────────────────────────────────
    def _import_reference_yolo(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Annotated Reference YOLO Dataset Root")
        if not folder:
            return
        self._launch_background_import(
            DatasetRole.REFERENCE.value,
            self.ctx.dataset_manager.import_yolo_dataset,
            pid,
            Path(folder),
            copy_to_workspace=self.copy_chk.isChecked(),
            role=DatasetRole.REFERENCE.value,
            class_mapping=dict(self.ref_class_mapping),
        )

    def _edit_reference_class_mapping(self) -> None:
        raw, accepted = QInputDialog.getMultiLineText(
            self, "Reference Class Map", 'Map YOLO class IDs to project names, for example {"0": "part"}.',
            json.dumps(self.ref_class_mapping, indent=2),
        )
        if accepted:
            try:
                mapping = json.loads(raw or "{}")
                if not isinstance(mapping, dict) or any(
                    int(index) < 0 or not isinstance(name, str) or not name.strip()
                    for index, name in mapping.items()
                ):
                    raise ValueError("Provide a JSON object with non-negative IDs and class names.")
                self.ref_class_mapping = {int(index): name.strip() for index, name in mapping.items()}
            except (ValueError, TypeError) as exc:
                QMessageBox.warning(self, "Invalid Class Map", str(exc))

    def _import_reference_folder(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Annotated Reference Folder (YOLO/COCO/JSON)")
        if not folder:
            return
        token = CancellationToken()
        self._active_token = token
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat("Importing annotated reference dataset...")
        self.cancel_btn.setVisible(True)
        worker = FunctionWorker(
            self.ctx.reference_engine.import_annotated_references,
            project_id=pid,
            source_paths=[Path(folder)],
            mark_verified_gt=True,
            pass_progress=False,
        )
        worker.signals.result.connect(self._on_import_complete)
        worker.signals.error.connect(self._on_worker_error)
        worker.signals.finished.connect(self._on_worker_finished)
        self.ctx.thread_pool.start(worker)

    def _import_reference_zip(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        zip_file, _ = QFileDialog.getOpenFileName(self, "Select Annotated Reference ZIP", "", "ZIP Archives (*.zip)")
        if not zip_file:
            return
        self._launch_background_import(
            DatasetRole.REFERENCE.value,
            self.ctx.dataset_manager.import_zip,
            pid,
            Path(zip_file),
            role=DatasetRole.REFERENCE.value,
            class_mapping=dict(self.ref_class_mapping),
        )

    def _auto_select_references(self) -> None:
        ref_id = self.ctx.active_reference_dataset_id
        if not ref_id:
            QMessageBox.information(self, "No Reference Dataset", "Upload or select a Reference Dataset first.")
            return
        try:
            chosen = self.ctx.reference_engine.auto_select_reference_images(ref_id, self.ref_count_spin.value())
            self.ctx.signals.datasets_updated.emit(self.ctx.active_project_id or "")
            self.ref_report_txt.setPlainText(f"Auto-selected {len(chosen)} reference images in dataset.")
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Auto-Select Failed", str(exc))

    def _validate_reference_dataset(self) -> None:
        pid = self._require_project()
        ref_id = self.ctx.active_reference_dataset_id
        if not pid or not ref_id:
            return
        report = self.ctx.reference_engine.validate_reference_dataset(pid, ref_id, allow_empty_background=False)
        self.ref_report_txt.setPlainText("\n".join(report.to_summary_lines()))

    # ── Card 2 (Target Dataset) Actions ──────────────────────────────────────────
    def _import_target_folder(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Unannotated Target Image Folder")
        if not folder:
            return
        self._launch_background_import(
            DatasetRole.TARGET.value,
            self.ctx.dataset_manager.import_images,
            pid,
            [Path(folder)],
            copy_to_workspace=self.copy_chk.isChecked(),
            role=DatasetRole.TARGET.value,
        )

    def _import_target_files(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Target Images",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)",
        )
        if not files:
            return
        self._launch_background_import(
            DatasetRole.TARGET.value,
            self.ctx.dataset_manager.import_images,
            pid,
            [Path(f) for f in files],
            copy_to_workspace=self.copy_chk.isChecked(),
            role=DatasetRole.TARGET.value,
        )

    def _import_target_zip(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        zip_file, _ = QFileDialog.getOpenFileName(self, "Select Target ZIP Archive", "", "ZIP Archives (*.zip)")
        if not zip_file:
            return
        self._launch_background_import(
            DatasetRole.TARGET.value,
            self.ctx.dataset_manager.import_zip,
            pid,
            Path(zip_file),
            role=DatasetRole.TARGET.value,
            read_labels=False,
        )

    def _import_target_video(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        vid, _ = QFileDialog.getOpenFileName(self, "Select MP4 Video for Frame Extraction", "", "MP4 Video (*.mp4)")
        if not vid:
            return
        stride, ok = QInputDialog.getInt(self, "Frame Extraction Stride", "Extract every N-th frame:", 15, 1, 1000, 1)
        if not ok:
            return
        max_f, ok2 = QInputDialog.getInt(self, "Maximum Frames", "Maximum frames to extract:", 300, 1, 5000, 10)
        if not ok2:
            return
        self._launch_background_import(
            DatasetRole.TARGET.value,
            self.ctx.dataset_manager.import_video,
            pid,
            Path(vid),
            frame_stride=stride,
            max_frames=max_f,
            role=DatasetRole.TARGET.value,
        )

    def _import_target_yolo(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Existing Target Dataset Root")
        if not folder:
            return
        self._launch_background_import(
            DatasetRole.TARGET.value,
            self.ctx.dataset_manager.import_yolo_dataset,
            pid,
            Path(folder),
            copy_to_workspace=self.copy_chk.isChecked(),
            role=DatasetRole.TARGET.value,
        )

    def _inspect_target_dataset(self) -> None:
        tgt_id = self.ctx.active_target_dataset_id
        if not tgt_id:
            QMessageBox.information(self, "No Target Dataset", "Upload or select a Target Dataset first.")
            return
        report = self.ctx.dataset_inspector.inspect_dataset(tgt_id, reverify_files=True)
        lines = [
            f"Target Dataset: {report.dataset_name}",
            f"Total: {report.total_images} | Valid: {report.valid_images} | Corrupt: {report.corrupt_images}",
            f"Exact Duplicate Groups: {len(report.exact_duplicate_groups)} | Near Duplicates: {len(report.near_duplicate_groups)}",
            f"Dimensions: {report.dimension_summary}",
            f"Statuses: {report.status_counts}",
        ]
        self.target_report_txt.setPlainText("\n".join(lines))
