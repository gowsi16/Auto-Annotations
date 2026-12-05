"""Human Review & Interactive Annotation Studio UI."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut, QUndoStack
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import ReviewStatus
from app.core.context import AppContext
from app.database.models import AnnotationRecord, ClassDefinition, ImageRecord
from app.modules.review_engine.service import snapshot_annotation
from app.ui.annotation_editor.canvas import AnnotationCanvasView, CanvasMode
from app.ui.annotation_editor.commands import (
    CreateAnnotationCommand,
    DeleteAnnotationCommand,
    StateChangeAnnotationCommand,
)
from app.ui.theme import COLORS
from app.ui.widgets.auto_annotate_dialog import launch_auto_annotate_unannotated


QUEUE_FILTERS: tuple[tuple[str, str], ...] = (
    ("all", "All Images"),
    ("unreviewed", "Needs Review"),
    ("pending_review", "AI Pending Review"),
    ("ai_generated", "Has AI Predictions"),
    ("approved", "Approved / Verified"),
    ("verified_ground_truth", "Verified Ground Truth"),
    ("corrected", "Corrected"),
    ("rejected", "Rejected"),
    ("unannotated", "Unannotated"),
    ("empty", "No Detections (Empty)"),
    ("failed", "Failed / Corrupt"),
)


class AnnotationStudioPage(QWidget):
    """Full-featured interactive annotation canvas and human review queue."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.undo_stack = QUndoStack(self)

        self._queue_images: list[ImageRecord] = []
        self._current_image_id: str | None = None
        self._current_annotations: list[AnnotationRecord] = []
        self._selected_annotation_id: str | None = None
        self._classes: list[ClassDefinition] = []

        self._build_ui()
        self._bind_shortcuts()

        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.ctx.signals.annotations_updated.connect(lambda _pid: self._reload_current_image_and_queue())
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Top Studio Toolbar
        toolbar = QFrame()
        toolbar.setObjectName("Card")
        toolbar.setStyleSheet("QPushButton { padding: 5px 8px; }")
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(8, 6, 8, 6)
        tb.setSpacing(5)

        self.btn_mode_select = QPushButton("Select")
        self.btn_mode_select.setCheckable(True)
        self.btn_mode_select.setChecked(True)
        self.btn_mode_select.clicked.connect(lambda: self._set_canvas_mode(CanvasMode.SELECT))

        self.btn_mode_bbox = QPushButton("+ BBox")
        self.btn_mode_bbox.setCheckable(True)
        self.btn_mode_bbox.clicked.connect(lambda: self._set_canvas_mode(CanvasMode.DRAW_BBOX))

        self.btn_mode_poly = QPushButton("+ Polygon")
        self.btn_mode_poly.setCheckable(True)
        self.btn_mode_poly.clicked.connect(lambda: self._set_canvas_mode(CanvasMode.DRAW_POLYGON))

        self.btn_mode_sam = QPushButton("SAM Point")
        self.btn_mode_sam.setCheckable(True)
        self.btn_mode_sam.clicked.connect(lambda: self._set_canvas_mode(CanvasMode.SAM_POINT))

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

        self.chk_labels = QCheckBox("Labels")
        self.chk_labels.setChecked(True)
        self.chk_conf = QCheckBox("Conf")
        self.chk_conf.setChecked(True)
        self.chk_rejected = QCheckBox("Rejected")
        self.chk_rejected.setChecked(True)

        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 90)
        self.opacity_slider.setValue(28)
        self.opacity_slider.setFixedWidth(85)

        self.btn_auto_annotate_toolbar = QPushButton("Auto Annotate")
        self.btn_auto_annotate_toolbar.setObjectName("PrimaryButton")
        self.btn_auto_annotate_toolbar.clicked.connect(self._auto_annotate_unannotated)

        tb.addWidget(self.btn_mode_select)
        tb.addWidget(self.btn_mode_bbox)
        tb.addWidget(self.btn_mode_poly)
        tb.addWidget(self.btn_mode_sam)
        tb.addSpacing(8)
        tb.addWidget(self.btn_auto_annotate_toolbar)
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
        tb.addWidget(self.chk_conf)
        tb.addWidget(self.chk_rejected)
        tb.addStretch(1)
        root.addWidget(toolbar)
        for button in (self.btn_mode_select, self.btn_mode_bbox, self.btn_mode_poly, self.btn_mode_sam, self.btn_auto_annotate_toolbar):
            button.setMinimumWidth(button.sizeHint().width())

        # 3-Pane Splitter: Queue | Canvas | Inspector & Review Actions
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Pane: Dataset & Review Queue
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)

        self.dataset_combo = QComboBox()
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)

        self.filter_combo = QComboBox()
        for key, label in QUEUE_FILTERS:
            self.filter_combo.addItem(label, key)
        self.filter_combo.currentIndexChanged.connect(lambda _idx: self._load_review_queue())

        self.queue_list = QListWidget()
        self.queue_list.currentRowChanged.connect(self._on_queue_row_changed)

        nav_row = QHBoxLayout()
        self.btn_prev_img = QPushButton("< Prev")
        self.btn_prev_img.clicked.connect(lambda: self._step_image(-1))
        self.btn_next_img = QPushButton("Next >")
        self.btn_next_img.clicked.connect(lambda: self._step_image(1))
        nav_row.addWidget(self.btn_prev_img)
        nav_row.addWidget(self.btn_next_img)

        self.btn_auto_annotate_queue = QPushButton("Auto Annotate Unannotated...")
        self.btn_auto_annotate_queue.setObjectName("PrimaryButton")
        self.btn_auto_annotate_queue.clicked.connect(self._auto_annotate_unannotated)

        left_layout.addWidget(QLabel("Dataset:"))
        left_layout.addWidget(self.dataset_combo)
        left_layout.addWidget(QLabel("Status Filter:"))
        left_layout.addWidget(self.filter_combo)
        left_layout.addWidget(self.queue_list, stretch=1)
        left_layout.addLayout(nav_row)
        left_layout.addWidget(self.btn_auto_annotate_queue)
        self.clear_ranked_button = QPushButton("Show Full Dataset")
        self.clear_ranked_button.hide()
        self.clear_ranked_button.clicked.connect(self._clear_ranked_queue)
        left_layout.addWidget(self.clear_ranked_button)

        # Center Pane: Canvas + Coordinate Strip
        center_card = QFrame()
        center_card.setObjectName("Card")
        center_layout = QVBoxLayout(center_card)
        center_layout.setContentsMargins(6, 6, 6, 6)
        center_layout.setSpacing(4)

        self.canvas = AnnotationCanvasView()
        self.canvas.selection_changed.connect(self._on_canvas_selection_changed)
        self.canvas.bbox_drawn.connect(self._on_bbox_drawn)
        self.canvas.polygon_drawn.connect(self._on_polygon_drawn)
        self.canvas.sam_point_clicked.connect(self._on_sam_point_clicked)
        self.canvas.cursor_moved.connect(lambda x, y: self.coord_lbl.setText(f"Cursor: ({x}, {y})"))

        btn_zoom_in.clicked.connect(self.canvas.zoom_in)
        btn_zoom_out.clicked.connect(self.canvas.zoom_out)
        btn_fit.clicked.connect(self.canvas.fit_image)
        self.opacity_slider.valueChanged.connect(lambda v: self.canvas.set_mask_opacity(v / 100.0))
        self.chk_labels.toggled.connect(self._on_visual_toggle)
        self.chk_conf.toggled.connect(self._on_visual_toggle)
        self.chk_rejected.toggled.connect(lambda _c: self._render_current_annotations())

        info_strip = QHBoxLayout()
        self.image_info_lbl = QLabel("No image loaded")
        self.image_info_lbl.setWordWrap(True)
        self.image_info_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px;")
        self.coord_lbl = QLabel("Cursor: (0, 0)")
        self.coord_lbl.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 12px;")
        info_strip.addWidget(self.image_info_lbl, stretch=1)
        info_strip.addWidget(self.coord_lbl)

        center_layout.addWidget(self.canvas, stretch=1)
        center_layout.addLayout(info_strip)

        # Right Pane: Class Assignment, Objects, Review Actions, History
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(8)

        cls_lbl = QLabel("Active / Assign Class")
        cls_lbl.setObjectName("SectionTitle")
        self.class_combo = QComboBox()
        self.assign_class_btn = QPushButton("Assign Class to Selected")
        self.assign_class_btn.clicked.connect(self._assign_class_to_selected)

        obj_lbl = QLabel("Objects in Image")
        obj_lbl.setObjectName("SectionTitle")
        self.objects_list = QListWidget()
        self.objects_list.currentRowChanged.connect(self._on_objects_list_row_changed)

        rev_row1 = QHBoxLayout()
        self.btn_accept = QPushButton("Accept (A)")
        self.btn_accept.setObjectName("SuccessButton")
        self.btn_accept.clicked.connect(self.accept_selected)
        self.btn_reject = QPushButton("Reject (R)")
        self.btn_reject.setObjectName("DangerButton")
        self.btn_reject.clicked.connect(self.reject_selected)
        rev_row1.addWidget(self.btn_accept)
        rev_row1.addWidget(self.btn_reject)

        rev_row2 = QHBoxLayout()
        self.btn_accept_all = QPushButton("Accept All Pending")
        self.btn_accept_all.clicked.connect(self.accept_all_pending_on_image)
        self.btn_delete = QPushButton("Delete (Del)")
        self.btn_delete.clicked.connect(self.delete_selected)
        rev_row2.addWidget(self.btn_accept_all)
        rev_row2.addWidget(self.btn_delete)

        self.btn_sam_refine = QPushButton("SAM Refine Selected Box")
        self.btn_sam_refine.setObjectName("PrimaryButton")
        self.btn_sam_refine.clicked.connect(self._sam_refine_selected)

        hist_lbl = QLabel("Review History (Auto-Saved)")
        hist_lbl.setObjectName("SectionTitle")
        self.history_table = QTableWidget(0, 3)
        self.history_table.setHorizontalHeaderLabels(["Action", "Status", "Time"])
        self.history_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        right_layout.addWidget(cls_lbl)
        right_layout.addWidget(self.class_combo)
        right_layout.addWidget(self.assign_class_btn)
        right_layout.addWidget(obj_lbl)
        right_layout.addWidget(self.objects_list, stretch=1)
        right_layout.addLayout(rev_row1)
        right_layout.addLayout(rev_row2)
        empty_button = QPushButton("Confirm No Objects")
        empty_button.clicked.connect(self._approve_empty)
        right_layout.addWidget(empty_button)
        self.show_original = QCheckBox("Show Image Without Overlays")
        self.show_original.toggled.connect(self._render_current_annotations)
        right_layout.addWidget(self.show_original)
        right_layout.addWidget(self.btn_sam_refine)
        right_layout.addWidget(hist_lbl)
        right_layout.addWidget(self.history_table, stretch=1)

        splitter.addWidget(left_card)
        splitter.addWidget(center_card)
        splitter.addWidget(right_card)
        splitter.setSizes([250, 760, 290])
        root.addWidget(splitter, stretch=1)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo_stack.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self.undo_stack.redo)
        QShortcut(QKeySequence("A"), self, activated=self.accept_selected)
        QShortcut(QKeySequence("R"), self, activated=self.reject_selected)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, activated=self.delete_selected)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self._step_image(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self._step_image(1))

    def _set_canvas_mode(self, mode: CanvasMode) -> None:
        self.btn_mode_select.setChecked(mode == CanvasMode.SELECT)
        self.btn_mode_bbox.setChecked(mode == CanvasMode.DRAW_BBOX)
        self.btn_mode_poly.setChecked(mode == CanvasMode.DRAW_POLYGON)
        self.btn_mode_sam.setChecked(mode == CanvasMode.SAM_POINT)
        self.canvas.set_mode(mode)

    def _auto_annotate_unannotated(self) -> None:
        cur_im = self.ctx.dataset_manager.image_repo.get(self._current_image_id) if self._current_image_id else None
        ds_id = self.dataset_combo.currentData()
        launch_auto_annotate_unannotated(
            parent=self,
            ctx=self.ctx,
            project_id=self.ctx.active_project_id,
            dataset_id=str(ds_id) if ds_id else self.ctx.active_dataset_id,
            current_image=cur_im,
            on_complete_cb=lambda _res: self._load_review_queue(),
        )

    def _on_visual_toggle(self) -> None:
        self.canvas.show_labels = self.chk_labels.isChecked()
        self.canvas.show_confidence = self.chk_conf.isChecked()
        self._render_current_annotations()

    def refresh(self) -> None:
        pid = self.ctx.active_project_id
        self.class_combo.clear()
        self._classes = []
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()

        if pid:
            self._classes = self.ctx.class_manager.list_classes(pid, active_only=True)
            for c in self._classes:
                self.class_combo.addItem(f"[{c.class_index}] {c.name}", c)

            datasets = self.ctx.dataset_manager.list_datasets(pid)
            sel_idx = 0
            preferred_ds = self.ctx.active_dataset_id or self.ctx.active_target_dataset_id
            for i, ds in enumerate(datasets):
                role_tag = getattr(ds, "role", "target").upper()
                self.dataset_combo.addItem(f"[{role_tag}] {ds.name} (v{ds.version})", ds.id)
                if ds.id == preferred_ds:
                    sel_idx = i
            if datasets:
                self.dataset_combo.setCurrentIndex(sel_idx)
                self.ctx.active_dataset_id = self.dataset_combo.currentData()

        self.dataset_combo.blockSignals(False)
        self._load_review_queue()

    def _on_dataset_changed(self) -> None:
        self.ctx.active_dataset_id = self.dataset_combo.currentData()
        self._load_review_queue()

    def set_ranked_queue(self, dataset_id, image_ids):
        self._ranked_queue = (dataset_id, {image_id: index for index, image_id in enumerate(image_ids)})
        self.clear_ranked_button.show()
        self.filter_combo.setCurrentIndex(self.filter_combo.findData("all"))
        self._load_review_queue()

    def _clear_ranked_queue(self):
        self._ranked_queue = None
        self.clear_ranked_button.hide()
        self._load_review_queue()

    def _approve_empty(self):
        if self._current_image_id:
            try:
                self.ctx.review_engine.approve_empty_image(self._current_image_id)
                self._reload_current_image_and_queue()
                self.ctx.signals.annotations_updated.emit(self.ctx.active_project_id or "")
            except Exception as exc:
                QMessageBox.warning(self, "Confirm No Objects", str(exc))

    def _load_review_queue(self) -> None:
        ds_id = self.ctx.active_dataset_id
        self.queue_list.blockSignals(True)
        self.queue_list.clear()
        self._queue_images = []

        if ds_id:
            flt = str(self.filter_combo.currentData() or "all")
            self._queue_images = self.ctx.review_engine.get_review_queue(ds_id, status_filter=flt)
            ranked = getattr(self, "_ranked_queue", None)
            if ranked and ranked[0] == ds_id:
                order = ranked[1]
                self._queue_images = sorted((im for im in self._queue_images if im.id in order),
                                            key=lambda im: order[im.id])
            counts = self.ctx.review_engine.annotation_counts_by_image(ds_id)
            sel_row = 0
            for i, im in enumerate(self._queue_images):
                cnt = counts.get(im.id, 0)
                item = QListWidgetItem(f"{im.file_name} [{im.annotation_status}] ({cnt})")
                item.setData(Qt.ItemDataRole.UserRole, im.id)
                self.queue_list.addItem(item)
                if im.id == self._current_image_id:
                    sel_row = i
            if self._queue_images:
                self.queue_list.setCurrentRow(sel_row)
                self._current_image_id = self._queue_images[sel_row].id
            else:
                self._current_image_id = None
        else:
            self._current_image_id = None

        self.queue_list.blockSignals(False)
        self._load_current_image()

    def _on_queue_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._queue_images):
            self._current_image_id = self._queue_images[row].id
            self.undo_stack.clear()
            self._load_current_image()

    def _step_image(self, delta: int) -> None:
        if not self._queue_images:
            return
        cur = self.queue_list.currentRow()
        nxt = max(0, min(len(self._queue_images) - 1, cur + delta))
        if nxt != cur:
            self.queue_list.setCurrentRow(nxt)

    def _load_current_image(self) -> None:
        if not self._current_image_id:
            self.canvas.set_image(None)
            self.image_info_lbl.setText("No image selected")
            self.objects_list.clear()
            self.history_table.setRowCount(0)
            return

        im = self.ctx.dataset_manager.image_repo.get(self._current_image_id)
        if im is None:
            return
        loaded = self.canvas.set_image(Path(im.file_path) if not im.is_corrupt else None)
        if loaded:
            role_note = "REFERENCE GT" if im.is_verified_ground_truth or im.is_reference else "TARGET"
            self.image_info_lbl.setText(f"[{role_note}] {im.file_name} ({im.width}x{im.height}) • Status: {im.annotation_status}")
        else:
            self.image_info_lbl.setText(f"{im.file_name} — Unable to display ({im.error_message or 'missing file'})")

        self._selected_annotation_id = None
        self._render_current_annotations()
        self._refresh_history()

    def _reload_current_image_and_queue(self) -> None:
        self._load_review_queue()

    def _render_current_annotations(self) -> None:
        if not self._current_image_id:
            return
        include_rej = self.chk_rejected.isChecked()
        self._current_annotations = self.ctx.review_engine.get_image_annotations(
            self._current_image_id,
            include_rejected=include_rej,
        )
        color_map = {c.name: c.color_hex for c in self._classes}
        self.canvas.set_annotations(
            [] if self.show_original.isChecked() else self._current_annotations,
            color_by_class=color_map,
            on_geometry_committed=self._on_canvas_geometry_committed,
            selected_id=self._selected_annotation_id,
        )

        self.objects_list.blockSignals(True)
        self.objects_list.clear()
        sel_row = -1
        for i, ann in enumerate(self._current_annotations):
            meta = ann.metadata or {}
            if ann.confidence is not None:
                if meta.get("confidence_kind") == "model_estimated":
                    unc = str(meta.get("uncertainty_level", "medium"))
                    conf_str = f" {ann.confidence:.2f} [model-est, unc={unc}]"
                else:
                    conf_str = f" {ann.confidence:.2f}"
            else:
                conf_str = ""
            geom = "poly" if ann.polygon else "box"
            prov = f"/{ann.provider_type}" if ann.provider_type and ann.provider_type != "manual" else ""
            if ann.is_ground_truth or ann.review_status == ReviewStatus.VERIFIED_GROUND_TRUTH.value:
                badge = "REF GT"
            elif ann.review_status == ReviewStatus.CORRECTED.value:
                badge = "HUMAN-CORRECTED"
            elif ann.review_status == ReviewStatus.APPROVED.value:
                badge = "VERIFIED"
            elif ann.review_status == ReviewStatus.REJECTED.value:
                badge = "REJECTED"
            elif ann.source == "ai" or ann.review_status == ReviewStatus.PENDING_REVIEW.value:
                badge = "AI PREDICTION"
            else:
                badge = ann.review_status.upper()
            item = QListWidgetItem(f"[{badge}{prov}] {ann.class_name}{conf_str} ({geom})")
            desc = str(meta.get("description") or "").strip()
            reason = str(meta.get("uncertainty_reason") or "").strip()
            tip_parts = [f"Source: {ann.model_source} ({ann.provider_type})"]
            if desc:
                tip_parts.append(f"Description: {desc}")
            if reason:
                tip_parts.append(f"Uncertainty note: {reason}")
            item.setToolTip("\n".join(tip_parts))
            item.setData(Qt.ItemDataRole.UserRole, ann.id)
            self.objects_list.addItem(item)
            if ann.id == self._selected_annotation_id:
                sel_row = i
        if sel_row >= 0:
            self.objects_list.setCurrentRow(sel_row)
        self.objects_list.blockSignals(False)

    def _refresh_history(self) -> None:
        if not self._current_image_id:
            self.history_table.setRowCount(0)
            return
        actions = self.ctx.review_engine.get_image_history(self._current_image_id, limit=50)
        self.history_table.setRowCount(len(actions))
        for r, act in enumerate(actions):
            self.history_table.setItem(r, 0, QTableWidgetItem(act.action_type))
            new_st = str(act.new_state.get("review_status", ""))
            self.history_table.setItem(r, 1, QTableWidgetItem(new_st))
            self.history_table.setItem(r, 2, QTableWidgetItem(act.created_at[11:19]))

    def _sync_after_command(self, select_id: str | None) -> None:
        self._selected_annotation_id = select_id
        self._render_current_annotations()
        self._refresh_history()
        self._update_active_queue_row_text()
        if self.ctx.active_project_id:
            self.ctx.signals.projects_updated.emit()

    def _update_active_queue_row_text(self) -> None:
        if not self._current_image_id:
            return
        im = self.ctx.dataset_manager.image_repo.get(self._current_image_id)
        if not im:
            return
        self.image_info_lbl.setText(f"{im.file_name} ({im.width}x{im.height}) • Status: {im.annotation_status}")
        row = self.queue_list.currentRow()
        if 0 <= row < self.queue_list.count():
            active_cnt = len([a for a in self._current_annotations if a.review_status != ReviewStatus.REJECTED.value])
            self.queue_list.item(row).setText(f"{im.file_name} [{im.annotation_status}] ({active_cnt})")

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

    def _on_objects_list_row_changed(self, row: int) -> None:
        if 0 <= row < self.objects_list.count():
            ann_id = str(self.objects_list.item(row).data(Qt.ItemDataRole.UserRole))
            self._selected_annotation_id = ann_id
            self.canvas.select_annotation(ann_id)

    def _active_class_info(self) -> tuple[str | None, int, str] | None:
        if not self.ctx.active_project_id:
            return None
        cls_def: ClassDefinition | None = self.class_combo.currentData()
        if cls_def is not None:
            return cls_def.id, cls_def.class_index, cls_def.name
        # Auto-create default class only if project has none yet
        created = self.ctx.class_manager.add_class(self.ctx.active_project_id, "object", class_index=0)
        self.refresh()
        return created.id, created.class_index, created.name

    def _on_bbox_drawn(self, bbox: list[float]) -> None:
        if not self._current_image_id or not self.ctx.active_project_id:
            return
        cls_info = self._active_class_info()
        if not cls_info:
            return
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
        )
        self.undo_stack.push(cmd)

    def _on_polygon_drawn(self, polygon: list[list[list[float]]]) -> None:
        if not self._current_image_id or not self.ctx.active_project_id:
            return
        cls_info = self._active_class_info()
        if not cls_info:
            return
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
            "review_status": (
                ReviewStatus.CORRECTED.value
                if record.review_status != ReviewStatus.MANUAL.value
                else ReviewStatus.MANUAL.value
            ),
        }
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

    def accept_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        cmd = StateChangeAnnotationCommand.from_record(
            self.ctx.review_engine,
            rec,
            {"review_status": ReviewStatus.APPROVED.value},
            "Approve annotation",
            self._sync_after_command,
        )
        self.undo_stack.push(cmd)

    def reject_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        cmd = StateChangeAnnotationCommand.from_record(
            self.ctx.review_engine,
            rec,
            {"review_status": ReviewStatus.REJECTED.value},
            "Reject annotation",
            self._sync_after_command,
        )
        self.undo_stack.push(cmd)

    def accept_all_pending_on_image(self) -> None:
        if not self._current_image_id:
            return
        count = self.ctx.review_engine.approve_all_pending_for_image(self._current_image_id)
        if count > 0:
            self.undo_stack.clear()
            self._sync_after_command(self._selected_annotation_id)

    def delete_selected(self) -> None:
        rec = self._selected_record()
        if rec is None:
            return
        cmd = DeleteAnnotationCommand(
            self.ctx.review_engine,
            rec.id,
            self._sync_after_command,
        )
        self.undo_stack.push(cmd)

    def _assign_class_to_selected(self) -> None:
        rec = self._selected_record()
        cls_def: ClassDefinition | None = self.class_combo.currentData()
        if rec is None or cls_def is None:
            return
        new_status = (
            ReviewStatus.CORRECTED.value
            if rec.review_status != ReviewStatus.MANUAL.value
            else ReviewStatus.MANUAL.value
        )
        cmd = StateChangeAnnotationCommand.from_record(
            self.ctx.review_engine,
            rec,
            {
                "class_id": cls_def.id,
                "class_index": cls_def.class_index,
                "class_name": cls_def.name,
                "review_status": new_status,
            },
            f"Change class to {cls_def.name}",
            self._sync_after_command,
        )
        self.undo_stack.push(cmd)

    def _on_sam_point_clicked(self, x: float, y: float) -> None:
        """Interactive SAM2/MobileSAM point prompt refinement hook (enabled in Phase 4)."""
        refiner = getattr(self.ctx, "refinement_engine", None)
        if refiner is None or not self._current_image_id or not self.ctx.active_project_id:
            QMessageBox.information(
                self,
                "SAM Point Prompt",
                "Register a SAM2 or MobileSAM model on the Models page to segment interactively.",
            )
            return
        self._run_interactive_sam(point=(x, y))

    def _sam_refine_selected(self) -> None:
        refiner = getattr(self.ctx, "refinement_engine", None)
        rec = self._selected_record()
        if refiner is None or rec is None or not rec.bbox:
            QMessageBox.information(
                self,
                "SAM Refinement",
                "Select an annotation with a bounding box and ensure a SAM2/MobileSAM model is registered.",
            )
            return
        self._run_interactive_sam(record=rec)

    def _run_interactive_sam(self, record: AnnotationRecord | None = None, point: tuple[float, float] | None = None) -> None:
        # Fully connected in Phase 4 when RefinementEngine is wired
        refiner = getattr(self.ctx, "refinement_engine", None)
        if refiner is None or not self._current_image_id:
            return
        im = self.ctx.dataset_manager.image_repo.get(self._current_image_id)
        if not im:
            return
        try:
            if record is not None and record.bbox:
                refined = refiner.refine_annotation_record(im, record)
                if refined is not None:
                    poly, mask_path = refined
                    cmd = StateChangeAnnotationCommand.from_record(
                        self.ctx.review_engine,
                        record,
                        {
                            "polygon": poly,
                            "mask_path": mask_path,
                            "task_type": "segmentation",
                            "review_status": ReviewStatus.CORRECTED.value,
                        },
                        "SAM refine mask",
                        self._sync_after_command,
                    )
                    self.undo_stack.push(cmd)
            elif point is not None and self.ctx.active_project_id:
                cls_info = self._active_class_info()
                if not cls_info:
                    return
                cid, cidx, cname = cls_info
                res = refiner.segment_from_point(im, point)
                if res is not None:
                    bbox, poly, mask_path = res
                    ann = self.ctx.review_engine.create_manual_annotation(
                        image_id=im.id,
                        project_id=self.ctx.active_project_id,
                        class_id=cid,
                        class_index=cidx,
                        class_name=cname,
                        bbox=bbox,
                        polygon=poly,
                        task_type="segmentation",
                    )
                    ann.mask_path = mask_path
                    self.ctx.review_engine.ann_repo.update(ann)
                    self._sync_after_command(ann.id)
        except Exception as exc:
            QMessageBox.warning(self, "SAM Refinement Error", str(exc))
