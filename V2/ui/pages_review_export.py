"""Review Studio, Final Auto-Annotation, Validation/Reports pages, and MainWindow for V2."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from annotation.intelligence import AnnotationPipelineConfig
from app import V2ApplicationContext
from core.geometry import binary_mask_to_polygons
from core.image_io import load_image_bgr
from ui.review_canvas import CanvasTool, ReviewCanvasView
from ui.widgets import AsyncTaskMixin, PageHeader


class ReviewStudioPage(QWidget):
    """8. Human Review Studio: zoom/pan, mask overlay, polygon editing, SAM click assist, approve/reject, history."""

    def __init__(self, ctx: V2ApplicationContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._current_image_id: str | None = None
        self._selected_ann_id: str | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        hdr = PageHeader("Human Review Studio", "Verify, edit polygons/classes, approve or reject before training.")
        root.addWidget(hdr)

        top_bar = QHBoxLayout()
        self.dataset_combo = QComboBox()
        self.dataset_combo.currentIndexChanged.connect(lambda _i: self._load_image_list())
        self.class_combo = QComboBox()
        self.chk_masks = QCheckBox("Mask Overlay")
        self.chk_masks.setChecked(True)
        self.chk_masks.toggled.connect(self._toggle_masks)
        btn_sel = QPushButton("Select / Edit")
        btn_sel.clicked.connect(lambda: self.canvas.set_tool(CanvasTool.SELECT))
        btn_poly = QPushButton("Draw Polygon (L-Click, R-Finish)")
        btn_poly.clicked.connect(lambda: self.canvas.set_tool(CanvasTool.DRAW_POLYGON))
        btn_box = QPushButton("Draw Box")
        btn_box.clicked.connect(lambda: self.canvas.set_tool(CanvasTool.DRAW_BBOX))
        btn_sam = QPushButton("SAM Point Assist")
        btn_sam.clicked.connect(lambda: self.canvas.set_tool(CanvasTool.SAM_POINT))
        for w in (QLabel("Dataset:"), self.dataset_combo, QLabel("Class:"), self.class_combo, self.chk_masks, btn_sel, btn_poly, btn_box, btn_sam):
            top_bar.addWidget(w)
        top_bar.addStretch(1)
        root.addLayout(top_bar)

        split = QSplitter()
        left = QFrame()
        left.setObjectName("Card")
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("Images"))
        self.img_list = QListWidget()
        self.img_list.currentItemChanged.connect(lambda cur, _prev: self._on_image_chosen(cur))
        ll.addWidget(self.img_list)

        self.canvas = ReviewCanvasView()
        self.canvas.annotation_selected.connect(self._on_ann_selected)
        self.canvas.polygon_edited.connect(self._on_poly_edited)
        self.canvas.polygon_drawn.connect(self._on_poly_drawn)
        self.canvas.bbox_drawn.connect(self._on_bbox_drawn)
        self.canvas.sam_point_clicked.connect(self._on_sam_point)

        right = QFrame()
        right.setObjectName("Card")
        rl = QVBoxLayout(right)
        rl.addWidget(QLabel("Annotations on Image"))
        self.ann_list = QListWidget()
        self.ann_list.currentItemChanged.connect(lambda cur, _prev: self._on_ann_list_clicked(cur))
        rl.addWidget(self.ann_list, stretch=1)

        act = QVBoxLayout()
        btn_approve = QPushButton("Approve Selected")
        btn_approve.setObjectName("SuccessButton")
        btn_approve.clicked.connect(self._approve_selected)
        btn_reclass = QPushButton("Apply Selected Class")
        btn_reclass.clicked.connect(self._reclassify_selected)
        btn_reject = QPushButton("Reject Selected")
        btn_reject.setObjectName("DangerButton")
        btn_reject.clicked.connect(self._reject_selected)
        btn_del = QPushButton("Delete Selected")
        btn_del.clicked.connect(self._delete_selected)
        btn_approve_all = QPushButton("Approve All Pending on Image")
        btn_approve_all.setObjectName("PrimaryButton")
        btn_approve_all.clicked.connect(self._approve_all)
        btn_empty = QPushButton("Confirm Image Empty (Negative)")
        btn_empty.clicked.connect(self._confirm_empty)
        for b in (btn_approve, btn_reclass, btn_reject, btn_del, btn_approve_all, btn_empty):
            act.addWidget(b)
        rl.addLayout(act)

        rl.addWidget(QLabel("Annotation History"))
        self.hist_txt = QPlainTextEdit()
        self.hist_txt.setReadOnly(True)
        self.hist_txt.setMaximumHeight(130)
        rl.addWidget(self.hist_txt)

        split.addWidget(left)
        split.addWidget(self.canvas)
        split.addWidget(right)
        split.setSizes([210, 680, 270])
        root.addWidget(split, stretch=1)

    def refresh(self) -> None:
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        self.class_combo.clear()
        pid = self.ctx.active_project_id
        if pid:
            for d in self.ctx.datasets.list_datasets(pid):
                self.dataset_combo.addItem(f"{d.name} ({d.role})", d.id)
            for c in self.ctx.projects.list_classes(pid):
                self.class_combo.addItem(c.name, c.name)
        self.dataset_combo.blockSignals(False)
        self._load_image_list()

    def _load_image_list(self) -> None:
        self.img_list.clear()
        ds_id = self.dataset_combo.currentData()
        if not ds_id:
            return
        imgs = self.ctx.datasets.list_images(ds_id, include_corrupt=False)
        queue_rank = {iid: idx for idx, iid in enumerate(self.ctx.active_review_queue_ids)}
        imgs.sort(key=lambda im: (queue_rank.get(im.id, 999999), im.file_name))
        for im in imgs:
            tag = "[AL]" if im.id in queue_rank else ""
            item = QListWidgetItem(f"{tag} {im.file_name} ({im.annotation_status})")
            item.setData(256, im.id)
            self.img_list.addItem(item)
        if self.img_list.count() > 0:
            self.img_list.setCurrentRow(0)

    def _on_image_chosen(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        self._current_image_id = item.data(256)
        self._selected_ann_id = None
        if not self._current_image_id:
            return
        im = self.ctx.datasets.get_image(self._current_image_id)
        self.canvas.load_image(Path(im.file_path))
        self._reload_annotations()

    def _reload_annotations(self) -> None:
        if not self._current_image_id or not self.ctx.active_project_id:
            return
        anns = self.ctx.review.get_image_annotations(self._current_image_id)
        colors = {c.name: c.color_hex for c in self.ctx.projects.list_classes(self.ctx.active_project_id)}
        self.canvas.render_annotations(anns, colors, selected_id=self._selected_ann_id)
        self.ann_list.blockSignals(True)
        self.ann_list.clear()
        for a in anns:
            it = QListWidgetItem(f"{a.class_name} ({a.confidence:.2f}) [{a.review_status}]")
            it.setData(256, a.id)
            self.ann_list.addItem(it)
            if a.id == self._selected_ann_id:
                self.ann_list.setCurrentItem(it)
        self.ann_list.blockSignals(False)

        hist = self.ctx.review.get_annotation_history(self._current_image_id)
        self.hist_txt.setPlainText("\n".join(f"{h['created_at'][:19]} | {h['action_type']} | {h['actor']}" for h in hist[:10]))

    def _toggle_masks(self, checked: bool) -> None:
        self.canvas.set_show_masks(checked)
        self._reload_annotations()

    def _on_ann_selected(self, ann_id: str) -> None:
        self._selected_ann_id = ann_id
        self._reload_annotations()

    def _on_ann_list_clicked(self, item: QListWidgetItem | None) -> None:
        if item is not None:
            self._selected_ann_id = item.data(256)
            self._reload_annotations()

    def _on_poly_edited(self, ann_id: str, poly: list) -> None:
        try:
            self.ctx.review.correct_annotation(ann_id, polygon=poly)
            self._reload_annotations()
        except Exception as exc:
            QMessageBox.warning(self, "Polygon Edit Error", str(exc))

    def _on_poly_drawn(self, poly: list) -> None:
        if not self._current_image_id:
            return
        cls_name = self.class_combo.currentText() or "object"
        try:
            created = self.ctx.review.add_manual_annotation(image_id=self._current_image_id, class_name=cls_name, polygon=poly)
            self._selected_ann_id = created.id
            self._reload_annotations()
        except Exception as exc:
            QMessageBox.warning(self, "Polygon Error", str(exc))

    def _on_bbox_drawn(self, box: list) -> None:
        if not self._current_image_id:
            return
        cls_name = self.class_combo.currentText() or "object"
        sams = self.ctx.models.list_sam_models()
        poly = None
        if sams:
            im = self.ctx.datasets.get_image(self._current_image_id)
            bgr = load_image_bgr(Path(im.file_path))
            if bgr is not None:
                try:
                    raw = self.ctx.sam_engine.predict_raw(Path(sams[0].weights_path), bgr, bboxes=[box])
                    if raw:
                        poly = binary_mask_to_polygons(raw[0][0])
                except Exception:
                    poly = None
        if poly is None and self.ctx.active_project_id:
            proj = self.ctx.projects.get_project(self.ctx.active_project_id)
            if proj.task_type == "segmentation" and len(box) == 4:
                x1, y1, x2, y2 = box
                poly = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
        created = self.ctx.review.add_manual_annotation(image_id=self._current_image_id, class_name=cls_name, bbox=box, polygon=poly)
        self._selected_ann_id = created.id
        self._reload_annotations()

    def _on_sam_point(self, x: float, y: float) -> None:
        if not self._current_image_id:
            return
        sams = self.ctx.models.list_sam_models()
        if not sams:
            QMessageBox.information(self, "No SAM Model", "Register a local SAM2/MobileSAM checkpoint first.")
            return
        im = self.ctx.datasets.get_image(self._current_image_id)
        bgr = load_image_bgr(Path(im.file_path))
        if bgr is None:
            return
        raw = self.ctx.sam_engine.predict_raw(Path(sams[0].weights_path), bgr, points=[[x, y]], labels=[1])
        if raw:
            poly = binary_mask_to_polygons(raw[0][0])
            if poly:
                cls_name = self.class_combo.currentText() or "object"
                created = self.ctx.review.add_manual_annotation(image_id=self._current_image_id, class_name=cls_name, polygon=poly)
                self._selected_ann_id = created.id
                self._reload_annotations()

    def _approve_selected(self) -> None:
        if self._selected_ann_id:
            self.ctx.review.approve_annotation(self._selected_ann_id)
            self._reload_annotations()

    def _reclassify_selected(self) -> None:
        if self._selected_ann_id and self.class_combo.currentText():
            self.ctx.review.correct_annotation(self._selected_ann_id, class_name=self.class_combo.currentText())
            self._reload_annotations()

    def _reject_selected(self) -> None:
        if self._selected_ann_id:
            self.ctx.review.reject_annotation(self._selected_ann_id)
            self._reload_annotations()

    def _delete_selected(self) -> None:
        if self._selected_ann_id:
            self.ctx.review.delete_annotation(self._selected_ann_id)
            self._selected_ann_id = None
            self._reload_annotations()

    def _approve_all(self) -> None:
        if self._current_image_id:
            self.ctx.review.approve_all_pending_on_image(self._current_image_id)
            self._reload_annotations()

    def _confirm_empty(self) -> None:
        if self._current_image_id:
            self.ctx.review.mark_image_empty_confirmed(self._current_image_id)
            self._reload_annotations()


class FinalAnnotatePage(QWidget, AsyncTaskMixin):
    """9. Final Auto-Annotation: process remaining target images with checkpointed resume."""

    def __init__(self, ctx: V2ApplicationContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        hdr = PageHeader(
            "Final Auto-Annotation",
            "Run the selected best YOLO checkpoint + SAM across remaining eligible images with pause/resume recovery.",
        )
        root.addWidget(hdr)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(14, 12, 14, 12)
        self.dataset_combo = QComboBox()
        self.yolo_combo = QComboBox()
        self.sam_combo = QComboBox()
        self.job_combo = QComboBox()
        form.addRow("Target Dataset", self.dataset_combo)
        form.addRow("Best / Selected YOLO", self.yolo_combo)
        form.addRow("SAM Model", self.sam_combo)
        form.addRow("Existing Job (Resume)", self.job_combo)
        root.addWidget(card)

        btns = QHBoxLayout()
        btn_start = QPushButton("Start Final Auto-Annotation")
        btn_start.setObjectName("PrimaryButton")
        btn_start.clicked.connect(self._start)
        btn_resume = QPushButton("Resume Selected Job")
        btn_resume.setObjectName("SuccessButton")
        btn_resume.clicked.connect(self._resume)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_active_task)
        btns.addWidget(btn_start)
        btns.addWidget(btn_resume)
        btns.addWidget(self.btn_cancel)
        btns.addStretch(1)
        root.addLayout(btns)

        self.progress = QProgressBar()
        self.status_lbl = QLabel("Idle.")
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        root.addWidget(self.progress)
        root.addWidget(self.status_lbl)
        root.addWidget(self.output, stretch=1)

    def refresh(self) -> None:
        self.dataset_combo.clear()
        self.job_combo.clear()
        pid = self.ctx.active_project_id
        if pid:
            for d in self.ctx.datasets.list_datasets(pid):
                if d.role == "target":
                    self.dataset_combo.addItem(d.name, d.id)
            for j in self.ctx.final_annotator.list_jobs(pid):
                self.job_combo.addItem(f"{j['id'][:8]} · {j['status']} ({j['completed_items']}/{j['total_items']})", j["id"])
        self.yolo_combo.clear()
        proj_task = self.ctx.projects.get_project(pid).task_type if pid else "segmentation"
        best_ckpt = self.ctx.active_best_checkpoint or ""
        yolos = sorted(
            self.ctx.models.list_yolo_models(),
            key=lambda m: (
                0 if m.weights_path == best_ckpt else 1,
                0 if "round" in m.version.lower() else 1,
                0 if m.task_type == proj_task else 1,
                m.name,
            ),
        )
        for m in yolos:
            self.yolo_combo.addItem(f"{m.name} ({m.task_type})", m.id)
        self.sam_combo.clear()
        self.sam_combo.addItem("(None)", None)
        for m in self.ctx.models.list_sam_models():
            self.sam_combo.addItem(m.name, m.id)

    def _start(self) -> None:
        if not self.ctx.active_project_id or not self.dataset_combo.currentData() or not self.yolo_combo.currentData():
            return
        y_rec = self.ctx.models.get_model(self.yolo_combo.currentData())
        s_id = self.sam_combo.currentData()
        s_path = Path(self.ctx.models.get_model(s_id).weights_path) if s_id else None
        self.launch_task(
            self.ctx,
            self.ctx.final_annotator.create_or_run,
            project_id=self.ctx.active_project_id,
            dataset_id=self.dataset_combo.currentData(),
            yolo_weights=Path(y_rec.weights_path),
            sam_weights=s_path,
            pipeline_cfg=AnnotationPipelineConfig(task_type=y_rec.task_type, device=self.ctx.config.default_device),
            progress_bar=self.progress,
            status_label=self.status_lbl,
            cancel_btn=self.btn_cancel,
            on_success=lambda s: (self.output.setPlainText(json.dumps(s.to_dict(), indent=2)), self.refresh()),
        )

    def _resume(self) -> None:
        jid = self.job_combo.currentData()
        if not jid:
            return
        self.launch_task(
            self.ctx,
            self.ctx.final_annotator.resume_job,
            jid,
            progress_bar=self.progress,
            status_label=self.status_lbl,
            cancel_btn=self.btn_cancel,
            on_success=lambda s: (self.output.setPlainText(json.dumps(s.to_dict(), indent=2)), self.refresh()),
        )


class ValidationReportsPage(QWidget):
    """10. Validation and Reports: export approved ground truth to exports/final_dataset and validate."""

    def __init__(self, ctx: V2ApplicationContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        hdr = PageHeader(
            "Validation, Export & Reports",
            "Export approved/corrected annotations into exports/final_dataset/ and validate labels, masks, and leakage.",
        )
        root.addWidget(hdr)

        bar = QHBoxLayout()
        btn_export = QPushButton("Export Final Dataset & Validate")
        btn_export.setObjectName("PrimaryButton")
        btn_export.clicked.connect(self._export_and_validate)
        bar.addWidget(btn_export)
        bar.addStretch(1)
        root.addLayout(bar)

        self.report_txt = QPlainTextEdit()
        self.report_txt.setReadOnly(True)
        root.addWidget(self.report_txt, stretch=1)

    def refresh(self) -> None:
        pass

    def _export_and_validate(self) -> None:
        pid = self.ctx.active_project_id
        if not pid:
            return
        proj = self.ctx.projects.get_project(pid)
        ds_ids = [d.id for d in self.ctx.datasets.list_datasets(pid)]
        out_dir = self.ctx.config.exports_dir / "final_dataset"
        try:
            exp_sum = self.ctx.exporter.export_final_dataset(
                project_id=pid,
                dataset_ids=ds_ids,
                output_dir=out_dir,
                task_type=proj.task_type,
                include_approved_only=True,
            )
            val_res = self.ctx.validator.validate_yolo_export(out_dir, task_type=proj.task_type)
            self.report_txt.setPlainText(
                json.dumps({"export": exp_sum.to_dict(), "validation": val_res.to_dict()}, indent=2)
            )
        except Exception as exc:
            QMessageBox.warning(self, "Export / Validation Error", str(exc))
