"""Manual Reference Annotation Studio: select reference images, annotate manually, verify GT, export, and branch workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut, QUndoStack
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import ReviewStatus, WorkflowMode
from app.core.context import AppContext
from app.core.exceptions import AutoAnnotationsError
from app.database.models import AnnotationRecord, ClassDefinition, ImageRecord
from app.modules.export_engine.service import FORMAT_ADAPTERS
from app.ui.annotation_editor.canvas import AnnotationCanvasView, CanvasMode
from app.ui.annotation_editor.commands import (
    CreateAnnotationCommand,
    DeleteAnnotationCommand,
    StateChangeAnnotationCommand,
)
from app.ui.theme import COLORS


REF_QUEUE_FILTERS: tuple[tuple[str, str], ...] = (
    ("reference", "Reference Images Only"),
    ("all", "All Dataset Images (Select Reference)"),
    ("verified_gt", "Verified Ground Truth Only"),
    ("needs_gt", "Reference Needing Verification"),
)


class ReferenceStudioPage(QWidget):
    """Manual Ground Truth Reference Annotation Studio preceding AI auto-annotation or training."""

    def __init__(
        self,
        ctx: AppContext,
        on_workflow_step_cb: Callable[[str], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.on_workflow_step_cb = on_workflow_step_cb
        self.undo_stack = QUndoStack(self)

        self._images: list[ImageRecord] = []
        self._current_image_id: str | None = None
        self._current_annotations: list[AnnotationRecord] = []
        self._selected_annotation_id: str | None = None
        self._classes: list[ClassDefinition] = []

        self._build_ui()
        self._bind_shortcuts()

        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.ctx.signals.projects_updated.connect(self._refresh_classes_and_progress)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # ── Top Progress & Workflow Selector Strip ───────────────────────────────
        top_card = QFrame()
        top_card.setObjectName("Card")
        top_layout = QVBoxLayout(top_card)
        top_layout.setContentsMargins(12, 8, 12, 8)
        top_layout.setSpacing(6)
        dataset_row = QHBoxLayout()
        workflow_row = QHBoxLayout()
        for row in (dataset_row, workflow_row):
            row.setSpacing(10)
            top_layout.addLayout(row)

        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(190)
        self.dataset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)

        self.btn_import_imgs = QPushButton("+ Import Images")
        self.btn_import_imgs.clicked.connect(self._quick_import_images)

        self.target_spin = QSpinBox()
        self.target_spin.setRange(1, 10000)
        self.target_spin.setValue(25)
        self.target_spin.valueChanged.connect(self._on_target_count_changed)

        self.btn_auto_select = QPushButton("Auto-Select N Refs")
        self.btn_auto_select.clicked.connect(self._auto_select_reference_images)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimumWidth(210)
        self.progress_bar.setFormat("0 / 25 Verified GT")

        self.workflow_combo = QComboBox()
        self.workflow_combo.addItem("Train / Fine-tune from Reference GT", WorkflowMode.TRAIN_FROM_REFERENCE.value)
        self.workflow_combo.addItem("Use Pretrained Model (No Training)", WorkflowMode.PRETRAINED_ONLY.value)
        self.workflow_combo.addItem("Use Existing Custom Model", WorkflowMode.CUSTOM_MODEL.value)
        self.workflow_combo.currentIndexChanged.connect(self._on_workflow_mode_changed)

        self.btn_proceed = QPushButton("Continue Workflow →")
        self.btn_proceed.setObjectName("PrimaryButton")
        self.btn_proceed.clicked.connect(self._proceed_next_workflow)

        dataset_row.addWidget(QLabel("Dataset:"))
        dataset_row.addWidget(self.dataset_combo, stretch=1)
        dataset_row.addWidget(self.btn_import_imgs)
        dataset_row.addWidget(QLabel("Ref Target:"))
        dataset_row.addWidget(self.target_spin)
        dataset_row.addWidget(self.btn_auto_select)
        workflow_row.addWidget(QLabel("Next Step:"))
        workflow_row.addWidget(self.workflow_combo)
        workflow_row.addWidget(self.btn_proceed)
        workflow_row.addWidget(self.progress_bar, stretch=1)
        root.addWidget(top_card)

        # ── Canvas Drawing Toolbar ───────────────────────────────────────────────
        toolbar = QFrame()
        toolbar.setObjectName("Card")
        toolbar.setStyleSheet("QPushButton { padding-left: 9px; padding-right: 9px; }")
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(10, 6, 10, 6)
        tb.setSpacing(6)

        self.btn_mode_select = QPushButton("Select / Edit")
        self.btn_mode_select.setCheckable(True)
        self.btn_mode_select.setChecked(True)
        self.btn_mode_select.clicked.connect(lambda: self._set_canvas_mode(CanvasMode.SELECT))

        self.btn_mode_bbox = QPushButton("+ Draw BBox")
        self.btn_mode_bbox.setCheckable(True)
        self.btn_mode_bbox.clicked.connect(lambda: self._set_canvas_mode(CanvasMode.DRAW_BBOX))

        self.btn_mode_poly = QPushButton("+ Draw Polygon")
        self.btn_mode_poly.setCheckable(True)
        self.btn_mode_poly.clicked.connect(lambda: self._set_canvas_mode(CanvasMode.DRAW_POLYGON))

        self.btn_undo = QPushButton("Undo")
        self.btn_undo.clicked.connect(self.undo_stack.undo)
        self.btn_redo = QPushButton("Redo")
        self.btn_redo.clicked.connect(self.undo_stack.redo)
        self.undo_stack.canUndoChanged.connect(self.btn_undo.setEnabled)
        self.undo_stack.canRedoChanged.connect(self.btn_redo.setEnabled)
        self.btn_undo.setEnabled(False)
        self.btn_redo.setEnabled(False)

        btn_zoom_out = QPushButton("-")
        btn_zoom_in = QPushButton("+")
        btn_fit = QPushButton("Fit")

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 90)
        self.opacity_slider.setValue(30)
        self.opacity_slider.setFixedWidth(85)

        self.chk_labels = QCheckBox("Labels")
        self.chk_labels.setChecked(True)

        tb.addWidget(self.btn_mode_select)
        tb.addWidget(self.btn_mode_bbox)
        tb.addWidget(self.btn_mode_poly)
        tb.addSpacing(8)
        tb.addWidget(self.btn_undo)
        tb.addWidget(self.btn_redo)
        tb.addSpacing(8)
        tb.addWidget(btn_zoom_out)
        tb.addWidget(btn_zoom_in)
        tb.addWidget(btn_fit)
        tb.addSpacing(8)
        tb.addWidget(QLabel("Opacity:"))
        tb.addWidget(self.opacity_slider)
        tb.addWidget(self.chk_labels)
        tb.addStretch(1)
        root.addWidget(toolbar)
        for button in (self.btn_mode_select, self.btn_mode_bbox, self.btn_mode_poly):
            button.setMinimumWidth(button.sizeHint().width())

        # ── 3-Pane Splitter ──────────────────────────────────────────────────────
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Reference Image Selection & Navigation
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(6)

        self.filter_combo = QComboBox()
        for key, label in REF_QUEUE_FILTERS:
            self.filter_combo.addItem(label, key)
        self.filter_combo.currentIndexChanged.connect(lambda _i: self._load_image_list())

        self.image_list = QListWidget()
        self.image_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.image_list.currentRowChanged.connect(self._on_list_row_changed)

        sel_row = QHBoxLayout()
        self.btn_mark_ref = QPushButton("+ Mark Reference")
        self.btn_mark_ref.clicked.connect(lambda: self._mark_selected_as_reference(True))
        self.btn_unmark_ref = QPushButton("Unmark")
        self.btn_unmark_ref.clicked.connect(lambda: self._mark_selected_as_reference(False))
        sel_row.addWidget(self.btn_mark_ref)
        sel_row.addWidget(self.btn_unmark_ref)

        nav_row = QHBoxLayout()
        self.btn_prev = QPushButton("< Prev")
        self.btn_prev.clicked.connect(lambda: self._step_image(-1))
        self.btn_next = QPushButton("Next >")
        self.btn_next.clicked.connect(lambda: self._step_image(1))
        nav_row.addWidget(self.btn_prev)
        nav_row.addWidget(self.btn_next)

        left_layout.addWidget(QLabel("Image View:"))
        left_layout.addWidget(self.filter_combo)
        left_layout.addWidget(self.image_list, stretch=1)
        left_layout.addLayout(sel_row)
        left_layout.addLayout(nav_row)

        # Center: Reused Interactive QGraphicsView Canvas
        center_card = QFrame()
        center_card.setObjectName("Card")
        center_layout = QVBoxLayout(center_card)
        center_layout.setContentsMargins(6, 6, 6, 6)
        center_layout.setSpacing(4)

        self.canvas = AnnotationCanvasView()
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.bbox_drawn.connect(self._on_bbox_drawn)
        self.canvas.polygon_drawn.connect(self._on_polygon_drawn)
        self.canvas.cursor_moved.connect(lambda x, y: self.coord_lbl.setText(f"Cursor: ({x}, {y})"))

        btn_zoom_in.clicked.connect(self.canvas.zoom_in)
        btn_zoom_out.clicked.connect(self.canvas.zoom_out)
        btn_fit.clicked.connect(self.canvas.fit_image)
        self.opacity_slider.valueChanged.connect(lambda v: self.canvas.set_mask_opacity(v / 100.0))
        self.chk_labels.toggled.connect(self._on_toggle_labels)

        info_strip = QHBoxLayout()
        self.image_info_lbl = QLabel("Select or mark reference images to begin")
        self.image_info_lbl.setWordWrap(True)
        self.image_info_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px;")
        self.coord_lbl = QLabel("Cursor: (0, 0)")
        self.coord_lbl.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 12px;")
        self.coord_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        info_strip.addWidget(self.image_info_lbl, stretch=1)
        info_strip.addWidget(self.coord_lbl)

        center_layout.addWidget(self.canvas, stretch=1)
        center_layout.addLayout(info_strip)

        # Right: Classes, Ground Truth Verification, Validation, Reference Export
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(7)

        cls_lbl = QLabel("Object Classes")
        cls_lbl.setObjectName("SectionTitle")
        add_cls_row = QHBoxLayout()
        self.new_class_edit = QLineEdit()
        self.new_class_edit.setPlaceholderText("Quick add class...")
        btn_add_cls = QPushButton("+ Add")
        btn_add_cls.clicked.connect(self._quick_add_class)
        add_cls_row.addWidget(self.new_class_edit, stretch=1)
        add_cls_row.addWidget(btn_add_cls)

        self.class_combo = QComboBox()
        cls_mgr_row = QHBoxLayout()
        self.btn_assign_cls = QPushButton("Assign Class")
        self.btn_assign_cls.clicked.connect(self._assign_class_to_selected)
        self.btn_rename_cls = QPushButton("Rename")
        self.btn_rename_cls.clicked.connect(self._rename_current_class)
        self.btn_del_cls = QPushButton("Remove")
        self.btn_del_cls.clicked.connect(self._delete_current_class)
        cls_mgr_row.addWidget(self.btn_assign_cls, stretch=1)
        cls_mgr_row.addWidget(self.btn_rename_cls)
        cls_mgr_row.addWidget(self.btn_del_cls)

        obj_lbl = QLabel("Manual Objects on Image")
        obj_lbl.setObjectName("SectionTitle")
        self.objects_list = QListWidget()
        self.objects_list.currentRowChanged.connect(self._on_object_row_changed)

        self.btn_del_obj = QPushButton("Delete Selected (Del)")
        self.btn_del_obj.setObjectName("DangerButton")
        self.btn_del_obj.clicked.connect(self.delete_selected)

        self.chk_allow_empty = QCheckBox("Allow empty background image")
        gt_row = QHBoxLayout()
        self.btn_verify_gt = QPushButton("Verify Ground Truth (V)")
        self.btn_verify_gt.setObjectName("SuccessButton")
        self.btn_verify_gt.clicked.connect(self.mark_current_verified)
        self.btn_unverify_gt = QPushButton("Unlock")
        self.btn_unverify_gt.clicked.connect(self.unverify_current)
        gt_row.addWidget(self.btn_verify_gt, stretch=1)
        gt_row.addWidget(self.btn_unverify_gt)

        self.btn_validate_ref = QPushButton("Validate All Reference GT")
        self.btn_validate_ref.clicked.connect(self.run_validation)

        exp_row = QHBoxLayout()
        self.ref_format_combo = QComboBox()
        self.ref_format_combo.addItems(list(FORMAT_ADAPTERS.keys()))
        self.btn_export_ref = QPushButton("Export Reference...")
        self.btn_export_ref.clicked.connect(self._export_reference_dataset)
        exp_row.addWidget(self.ref_format_combo, stretch=1)
        exp_row.addWidget(self.btn_export_ref)

        self.validation_txt = QPlainTextEdit()
        self.validation_txt.setReadOnly(True)
        self.validation_txt.setMaximumHeight(120)
        self.validation_txt.setStyleSheet('font-family: "Consolas", monospace; font-size: 11px;')

        right_layout.addWidget(cls_lbl)
        right_layout.addLayout(add_cls_row)
        right_layout.addWidget(self.class_combo)
        right_layout.addLayout(cls_mgr_row)
        right_layout.addWidget(obj_lbl)
        right_layout.addWidget(self.objects_list, stretch=1)
        right_layout.addWidget(self.btn_del_obj)
        right_layout.addWidget(self.chk_allow_empty)
        right_layout.addLayout(gt_row)
        right_layout.addWidget(self.btn_validate_ref)
        right_layout.addLayout(exp_row)
        right_layout.addWidget(self.validation_txt)

        splitter.addWidget(left_card)
        splitter.addWidget(center_card)
        splitter.addWidget(right_card)
        splitter.setSizes([260, 740, 310])
        root.addWidget(splitter, stretch=1)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo_stack.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self.undo_stack.redo)
        QShortcut(QKeySequence("V"), self, activated=self.mark_current_verified)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, activated=self.delete_selected)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self._step_image(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self._step_image(1))
        for digit in range(1, 10):
            QShortcut(QKeySequence(str(digit)), self, activated=lambda d=digit: self._select_class_by_hotkey(d - 1))

    def _set_canvas_mode(self, mode: CanvasMode) -> None:
        self.btn_mode_select.setChecked(mode == CanvasMode.SELECT)
        self.btn_mode_bbox.setChecked(mode == CanvasMode.DRAW_BBOX)
        self.btn_mode_poly.setChecked(mode == CanvasMode.DRAW_POLYGON)
        self.canvas.set_mode(mode)

    def _on_toggle_labels(self) -> None:
        self.canvas.show_labels = self.chk_labels.isChecked()
        self._render_annotations()

    def refresh(self) -> None:
        pid = self.ctx.active_project_id
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()

        if pid:
            settings = self.ctx.reference_engine.get_reference_settings(pid)
            self.target_spin.blockSignals(True)
            self.target_spin.setValue(int(settings.get("target_reference_count", 25)))
            self.target_spin.blockSignals(False)

            self.workflow_combo.blockSignals(True)
            w_idx = self.workflow_combo.findData(str(settings.get("workflow_mode", WorkflowMode.TRAIN_FROM_REFERENCE.value)))
            if w_idx >= 0:
                self.workflow_combo.setCurrentIndex(w_idx)
            self.workflow_combo.blockSignals(False)

            datasets = self.ctx.dataset_manager.list_datasets(pid)
            sel_idx = 0
            for i, ds in enumerate(datasets):
                self.dataset_combo.addItem(f"{ds.name} (v{ds.version})", ds.id)
                if ds.id == self.ctx.active_dataset_id:
                    sel_idx = i
            if datasets:
                self.dataset_combo.setCurrentIndex(sel_idx)
                self.ctx.active_dataset_id = self.dataset_combo.currentData()

        self.dataset_combo.blockSignals(False)
        self._refresh_classes_and_progress()
        self._load_image_list()

    def _refresh_classes_and_progress(self) -> None:
        pid = self.ctx.active_project_id
        self.class_combo.clear()
        self._classes = []
        if pid:
            self._classes = self.ctx.class_manager.list_classes(pid, active_only=True)
            for c in self._classes:
                self.class_combo.addItem(f"[{c.class_index}] {c.name}", c)

        ds_id = self.ctx.active_dataset_id
        if pid and ds_id:
            prog = self.ctx.reference_engine.get_progress(pid, ds_id)
            self.progress_bar.setRange(0, max(1, prog.target_count))
            self.progress_bar.setValue(min(prog.target_count, prog.verified_count))
            self.progress_bar.setFormat(
                f"Verified GT: {prog.verified_count}/{prog.target_count} "
                f"(Selected: {prog.selected_count}, Remaining AI: {prog.remaining_non_reference_count})"
            )
        else:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("No dataset selected")

    def _on_dataset_changed(self) -> None:
        self.ctx.active_dataset_id = self.dataset_combo.currentData()
        self._refresh_classes_and_progress()
        self._load_image_list()

    def _on_target_count_changed(self, value: int) -> None:
        if self.ctx.active_project_id:
            self.ctx.reference_engine.update_reference_settings(
                self.ctx.active_project_id,
                target_reference_count=value,
            )
            self._refresh_classes_and_progress()

    def _on_workflow_mode_changed(self) -> None:
        if self.ctx.active_project_id:
            self.ctx.reference_engine.update_reference_settings(
                self.ctx.active_project_id,
                workflow_mode=str(self.workflow_combo.currentData()),
            )

    def _quick_import_images(self) -> None:
        pid = self.ctx.active_project_id
        if not pid:
            QMessageBox.information(self, "No Project", "Create or activate a project first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Folder of Images to Import")
        if not folder:
            return
        summary = self.ctx.dataset_manager.import_images(pid, [Path(folder)])
        self.ctx.active_dataset_id = summary.dataset.id
        self.ctx.signals.datasets_updated.emit(pid)

    def _auto_select_reference_images(self) -> None:
        ds_id = self.ctx.active_dataset_id
        if not ds_id:
            QMessageBox.information(self, "No Dataset", "Import or select a dataset first.")
            return
        count = int(self.target_spin.value())
        selected = self.ctx.reference_engine.auto_select_reference_images(ds_id, count=count)
        self._refresh_classes_and_progress()
        self._load_image_list()
        QMessageBox.information(
            self,
            "Reference Images Selected",
            f"{len(selected)} reference images are now marked for manual ground-truth annotation.",
        )

    def _mark_selected_as_reference(self, flag: bool) -> None:
        sel_items = self.image_list.selectedItems()
        ids = [str(it.data(Qt.ItemDataRole.UserRole)) for it in sel_items if it.data(Qt.ItemDataRole.UserRole)]
        if not ids and self._current_image_id:
            ids = [self._current_image_id]
        if not ids:
            return
        self.ctx.reference_engine.set_reference_images(ids, is_reference=flag)
        self._refresh_classes_and_progress()
        self._load_image_list()

    def _load_image_list(self) -> None:
        ds_id = self.ctx.active_dataset_id
        self.image_list.blockSignals(True)
        self.image_list.clear()
        self._images = []

        if ds_id:
            flt = str(self.filter_combo.currentData() or "reference")
            all_imgs = [im for im in self.ctx.dataset_manager.list_images(ds_id) if not im.is_corrupt]
            if flt == "reference":
                self._images = [im for im in all_imgs if im.is_reference]
            elif flt == "verified_gt":
                self._images = [im for im in all_imgs if im.is_verified_ground_truth]
            elif flt == "needs_gt":
                self._images = [im for im in all_imgs if im.is_reference and not im.is_verified_ground_truth]
            else:
                self._images = all_imgs

            sel_row = 0
            for i, im in enumerate(self._images):
                tag = "[GT ✓]" if im.is_verified_ground_truth else ("[REF]" if im.is_reference else "[POOL]")
                item = QListWidgetItem(f"{tag} {im.file_name}")
                item.setData(Qt.ItemDataRole.UserRole, im.id)
                self.image_list.addItem(item)
                if im.id == self._current_image_id:
                    sel_row = i

            if self._images:
                self.image_list.setCurrentRow(sel_row)
                self._current_image_id = self._images[sel_row].id
            else:
                self._current_image_id = None
        else:
            self._current_image_id = None

        self.image_list.blockSignals(False)
        self._load_current_image()

    def _on_list_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._images):
            self._current_image_id = self._images[row].id
            self.undo_stack.clear()
            self._load_current_image()

    def _step_image(self, delta: int) -> None:
        if not self._images:
            return
        cur = self.image_list.currentRow()
        nxt = max(0, min(len(self._images) - 1, cur + delta))
        if nxt != cur:
            self.image_list.setCurrentRow(nxt)

    def _load_current_image(self) -> None:
        if not self._current_image_id:
            self.canvas.set_image(None)
            self.image_info_lbl.setText("No reference images selected. Switch view to 'All Dataset Images' or click 'Auto-Select N Refs'.")
            self.objects_list.clear()
            return

        im = self.ctx.dataset_manager.image_repo.get(self._current_image_id)
        if not im:
            return
        self.canvas.set_image(Path(im.file_path))
        gt_badge = "VERIFIED GROUND TRUTH" if im.is_verified_ground_truth else ("REFERENCE" if im.is_reference else "DATASET POOL")
        self.image_info_lbl.setText(f"{im.file_name} ({im.width}x{im.height}) • {gt_badge}")
        self._selected_annotation_id = None
        self._render_annotations()

    def _render_annotations(self) -> None:
        if not self._current_image_id:
            return
        # Keep manual / verified ground truth separate from AI pseudo-labels
        all_anns = self.ctx.review_engine.get_image_annotations(self._current_image_id, include_rejected=False)
        self._current_annotations = [a for a in all_anns if a.source != "ai"]
        color_map = {c.name: c.color_hex for c in self._classes}
        self.canvas.set_annotations(
            self._current_annotations,
            color_by_class=color_map,
            on_geometry_committed=self._on_canvas_geometry_committed,
            selected_id=self._selected_annotation_id,
        )

        self.objects_list.blockSignals(True)
        self.objects_list.clear()
        sel_row = -1
        for i, ann in enumerate(self._current_annotations):
            geom = "poly" if ann.polygon else "box"
            gt_tag = "GT" if ann.review_status == ReviewStatus.VERIFIED_GROUND_TRUTH.value else "MAN"
            it = QListWidgetItem(f"[{gt_tag}] {ann.class_name} ({geom})")
            it.setData(Qt.ItemDataRole.UserRole, ann.id)
            self.objects_list.addItem(it)
            if ann.id == self._selected_annotation_id:
                sel_row = i
        if sel_row >= 0:
            self.objects_list.setCurrentRow(sel_row)
        self.objects_list.blockSignals(False)

    def _sync_after_command(self, select_id: str | None) -> None:
        self._selected_annotation_id = select_id
        self._render_annotations()
        self._refresh_classes_and_progress()
        if self._current_image_id:
            im = self.ctx.dataset_manager.image_repo.get(self._current_image_id)
            if im:
                gt_badge = "VERIFIED GROUND TRUTH" if im.is_verified_ground_truth else ("REFERENCE" if im.is_reference else "DATASET POOL")
                self.image_info_lbl.setText(f"{im.file_name} ({im.width}x{im.height}) • {gt_badge}")
                row = self.image_list.currentRow()
                if 0 <= row < self.image_list.count():
                    tag = "[GT ✓]" if im.is_verified_ground_truth else ("[REF]" if im.is_reference else "[POOL]")
                    self.image_list.item(row).setText(f"{tag} {im.file_name}")
        if self.ctx.active_project_id:
            self.ctx.signals.projects_updated.emit()

    def _on_canvas_selection_changed(self, ann_id: str) -> None:
        self._selected_annotation_id = ann_id or None
        self.objects_list.blockSignals(True)
        for i in range(self.objects_list.count()):
            if self.objects_list.item(i).data(Qt.ItemDataRole.UserRole) == self._selected_annotation_id:
                self.objects_list.setCurrentRow(i)
                break
        else:
            self.objects_list.clearSelection()
        self.objects_list.blockSignals(False)

    def _on_object_row_changed(self, row: int) -> None:
        if 0 <= row < self.objects_list.count():
            ann_id = str(self.objects_list.item(row).data(Qt.ItemDataRole.UserRole))
            self._selected_annotation_id = ann_id
            self.canvas.select_annotation(ann_id)

    def _quick_add_class(self) -> None:
        pid = self.ctx.active_project_id
        cname = self.new_class_edit.text().strip()
        if not pid or not cname:
            return
        try:
            cls_def = self.ctx.class_manager.add_class(pid, cname)
            self.new_class_edit.clear()
            self._refresh_classes_and_progress()
            idx = self.class_combo.findText(f"[{cls_def.class_index}] {cls_def.name}")
            if idx >= 0:
                self.class_combo.setCurrentIndex(idx)
            self.ctx.signals.projects_updated.emit()
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Add Class Failed", str(exc))

    def _rename_current_class(self) -> None:
        cls_def: ClassDefinition | None = self.class_combo.currentData()
        if cls_def is None:
            return
        new_name, ok = QInputDialog.getText(self, "Rename Class", "New class name:", text=cls_def.name)
        if not ok or not new_name.strip():
            return
        try:
            updated = self.ctx.class_manager.rename_class(cls_def.id, new_name.strip())
            # Update existing active annotations on current project referencing this class_id
            with self.ctx.db.transaction() as conn:
                conn.execute(
                    "UPDATE annotations SET class_name = ? WHERE class_id = ?;",
                    (updated.name, updated.id),
                )
            self._refresh_classes_and_progress()
            self._render_annotations()
            self.ctx.signals.projects_updated.emit()
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Rename Failed", str(exc))

    def _delete_current_class(self) -> None:
        cls_def: ClassDefinition | None = self.class_combo.currentData()
        if cls_def is None:
            return
        ans = QMessageBox.question(
            self,
            "Remove Class",
            f"Remove class '{cls_def.name}' from this project?",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.ctx.class_manager.delete_class(cls_def.id)
        self._refresh_classes_and_progress()
        self.ctx.signals.projects_updated.emit()

    def _select_class_by_hotkey(self, idx: int) -> None:
        if 0 <= idx < self.class_combo.count():
            self.class_combo.setCurrentIndex(idx)

    def _active_class_info(self) -> tuple[str | None, int, str] | None:
        cls_def: ClassDefinition | None = self.class_combo.currentData()
        if cls_def is not None:
            return cls_def.id, cls_def.class_index, cls_def.name
        QMessageBox.information(
            self,
            "No Class Defined",
            "Add at least one object class in the right panel before drawing reference annotations.",
        )
        return None

    def _ensure_current_marked_reference(self) -> None:
        if not self._current_image_id:
            return
        im = self.ctx.dataset_manager.image_repo.get(self._current_image_id)
        if im and not im.is_reference:
            self.ctx.reference_engine.set_reference_images([im.id], is_reference=True)

    def _on_bbox_drawn(self, bbox: list[float]) -> None:
        if not self._current_image_id or not self.ctx.active_project_id:
            return
        cls_info = self._active_class_info()
        if not cls_info:
            return
        self._ensure_current_marked_reference()
        cid, cidx, cname = cls_info
        cmd = CreateAnnotationCommand(
            self.ctx.review_engine,
            image_id=self._current_image_id,
            project_id=self.ctx.active_project_id,
            class_id=cid,
            class_index=cidx,
            class_name=cname,
            bbox=bbox,
            polygon=None,
            on_sync=self._sync_after_command,
            is_ground_truth=True,
        )
        self.undo_stack.push(cmd)

    def _on_polygon_drawn(self, polygon: list[list[list[float]]]) -> None:
        if not self._current_image_id or not self.ctx.active_project_id:
            return
        cls_info = self._active_class_info()
        if not cls_info:
            return
        self._ensure_current_marked_reference()
        cid, cidx, cname = cls_info
        cmd = CreateAnnotationCommand(
            self.ctx.review_engine,
            image_id=self._current_image_id,
            project_id=self.ctx.active_project_id,
            class_id=cid,
            class_index=cidx,
            class_name=cname,
            bbox=None,
            polygon=polygon,
            on_sync=self._sync_after_command,
            is_ground_truth=True,
        )
        self.undo_stack.push(cmd)

    def _on_canvas_geometry_committed(
        self,
        record: AnnotationRecord,
        new_bbox: list[float] | None,
        new_polygon: list[list[list[float]]] | None,
        description: str,
    ) -> None:
        patch = {
            "bbox": new_bbox,
            "polygon": new_polygon,
            "is_ground_truth": True,
        }
        if record.review_status == ReviewStatus.VERIFIED_GROUND_TRUTH.value:
            patch["review_status"] = ReviewStatus.MANUAL.value
        if new_polygon and record.task_type == "detection":
            patch["task_type"] = "segmentation"
        cmd = StateChangeAnnotationCommand.from_record(
            self.ctx.review_engine,
            record,
            patch,
            description,
            self._sync_after_command,
        )
        self.undo_stack.push(cmd)

    def _selected_record(self) -> AnnotationRecord | None:
        if not self._selected_annotation_id:
            return None
        for ann in self._current_annotations:
            if ann.id == self._selected_annotation_id:
                return ann
        return None

    def _assign_class_to_selected(self) -> None:
        rec = self._selected_record()
        cls_def: ClassDefinition | None = self.class_combo.currentData()
        if rec is None or cls_def is None:
            return
        patch = {
            "class_id": cls_def.id,
            "class_index": cls_def.class_index,
            "class_name": cls_def.name,
        }
        if rec.review_status == ReviewStatus.VERIFIED_GROUND_TRUTH.value:
            patch["review_status"] = ReviewStatus.MANUAL.value
        cmd = StateChangeAnnotationCommand.from_record(
            self.ctx.review_engine,
            rec,
            patch,
            f"Assign class {cls_def.name}",
            self._sync_after_command,
        )
        self.undo_stack.push(cmd)

    def delete_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        cmd = DeleteAnnotationCommand(self.ctx.review_engine, rec.id, self._sync_after_command)
        self.undo_stack.push(cmd)

    def mark_current_verified(self) -> None:
        if not self.ctx.active_project_id or not self._current_image_id:
            return
        try:
            self.ctx.reference_engine.mark_verified_ground_truth(
                project_id=self.ctx.active_project_id,
                image_id=self._current_image_id,
                allow_empty_background=self.chk_allow_empty.isChecked(),
            )
            self._refresh_classes_and_progress()
            self._load_image_list()
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Ground Truth Validation Failed", str(exc))

    def unverify_current(self) -> None:
        if not self._current_image_id:
            return
        self.ctx.reference_engine.unverify_ground_truth(self._current_image_id)
        self._refresh_classes_and_progress()
        self._load_image_list()

    def run_validation(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.ctx.active_dataset_id
        if not pid or not ds_id:
            return
        report = self.ctx.reference_engine.validate_reference_dataset(
            pid,
            ds_id,
            allow_empty_background=self.chk_allow_empty.isChecked(),
        )
        self.validation_txt.setPlainText("\n".join(report.to_summary_lines()))

    def _export_reference_dataset(self) -> None:
        pid = self.ctx.active_project_id
        ds_id = self.ctx.active_dataset_id
        if not pid or not ds_id:
            return
        fmt = self.ref_format_combo.currentText()
        out_dir = QFileDialog.getExistingDirectory(self, "Choose Reference Export Folder (Cancel for default exports folder)")
        try:
            rec, rep = self.ctx.reference_engine.export_reference_annotations(
                project_id=pid,
                dataset_id=ds_id,
                format_name=fmt,
                output_dir=Path(out_dir) if out_dir else None,
                verified_only=True,
            )
            QMessageBox.information(
                self,
                "Reference Export Complete",
                f"Exported {rep.exported_images} verified reference images and {rep.exported_annotations} annotations to:\n{rec.output_path}",
            )
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Export Failed", str(exc))

    def _proceed_next_workflow(self) -> None:
        mode = str(self.workflow_combo.currentData())
        if self.on_workflow_step_cb is None:
            return
        if mode == WorkflowMode.TRAIN_FROM_REFERENCE.value:
            self.on_workflow_step_cb("training")
        elif mode == WorkflowMode.CUSTOM_MODEL.value:
            self.on_workflow_step_cb("models")
        else:
            self.on_workflow_step_cb("pipelines")
