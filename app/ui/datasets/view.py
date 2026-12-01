"""Dataset Browser & Quality Inspector UI: import images, ZIPs, YOLO datasets, and videos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import ImageStatus
from app.core.context import AppContext
from app.database.models import ImageRecord
from app.ui.theme import COLORS
from app.ui.widgets.auto_annotate_dialog import launch_auto_annotate_unannotated
from app.ui.widgets.common import PageHeader
from app.workers.base_worker import CancellationToken, FunctionWorker


class DatasetsPage(QWidget):
    """Dataset import, preview, pagination, class breakdown, and quality inspection."""

    PAGE_SIZE = 100

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._current_page = 0
        self._active_token: CancellationToken | None = None
        self._build_ui()
        self.ctx.signals.active_project_changed.connect(lambda _pid: self.refresh())
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.ctx.signals.annotations_updated.connect(lambda _pid: self._load_images_page(reset_page=False))
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = PageHeader(
            "Datasets & Quality Inspector",
            "Import images, ZIP archives, existing YOLO datasets, or extract MP4 video frames without altering originals.",
        )
        self.copy_chk = QCheckBox("Copy files into managed workspace")
        self.copy_chk.setChecked(False)

        img_btn = QPushButton("+ Import Images/Folder")
        img_btn.setObjectName("PrimaryButton")
        img_btn.clicked.connect(self._import_images_folder)

        yolo_btn = QPushButton("+ Import YOLO Dataset")
        yolo_btn.clicked.connect(self._import_yolo)

        zip_btn = QPushButton("+ Import ZIP")
        zip_btn.clicked.connect(self._import_zip)

        vid_btn = QPushButton("+ Extract MP4 Video")
        vid_btn.clicked.connect(self._import_video)

        header.actions_layout.addWidget(self.copy_chk)
        header.actions_layout.addWidget(img_btn)
        header.actions_layout.addWidget(yolo_btn)
        header.actions_layout.addWidget(zip_btn)
        header.actions_layout.addWidget(vid_btn)
        root.addWidget(header)

        # Toolbar: dataset selector, split filter, inspect button, progress bar
        bar = QFrame()
        bar.setObjectName("Card")
        bar_row = QHBoxLayout(bar)
        bar_row.setContentsMargins(12, 8, 12, 8)

        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(260)
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)

        self.split_filter = QComboBox()
        self.split_filter.addItems(["all", "unassigned", "train", "val", "test"])
        self.split_filter.currentTextChanged.connect(lambda _t: self._load_images_page(reset_page=True))

        self.status_filter = QComboBox()
        self.status_filter.addItems(["all"] + [s.value for s in ImageStatus])
        self.status_filter.currentTextChanged.connect(lambda _t: self._load_images_page(reset_page=True))

        self.inspect_btn = QPushButton("Run Quality Inspection")
        self.inspect_btn.setObjectName("SuccessButton")
        self.inspect_btn.clicked.connect(self._run_inspection)

        self.auto_annotate_btn = QPushButton("Auto Annotate Unannotated...")
        self.auto_annotate_btn.setObjectName("PrimaryButton")
        self.auto_annotate_btn.clicked.connect(self._auto_annotate_unannotated)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMinimumWidth(180)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_active_task)

        bar_row.addWidget(QLabel("Dataset Version:"))
        bar_row.addWidget(self.dataset_combo)
        bar_row.addWidget(QLabel("Split:"))
        bar_row.addWidget(self.split_filter)
        bar_row.addWidget(QLabel("Status:"))
        bar_row.addWidget(self.status_filter)
        bar_row.addWidget(self.inspect_btn)
        bar_row.addWidget(self.auto_annotate_btn)
        bar_row.addStretch(1)
        bar_row.addWidget(self.progress_bar)
        bar_row.addWidget(self.cancel_btn)
        root.addWidget(bar)

        # Main Splitter: Left Image Table + Preview, Right Inspection Report
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(12, 12, 12, 12)

        self.images_table = QTableWidget(0, 6)
        self.images_table.setHorizontalHeaderLabels(["File Name", "Dimensions", "Split", "Status", "Valid", "Path"])
        self.images_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.images_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.images_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.images_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.images_table.verticalHeader().setVisible(False)
        self.images_table.currentCellChanged.connect(self._on_image_row_selected)

        pager_row = QHBoxLayout()
        self.prev_page_btn = QPushButton("< Prev")
        self.prev_page_btn.clicked.connect(lambda: self._change_page(-1))
        self.page_lbl = QLabel("Page 1")
        self.next_page_btn = QPushButton("Next >")
        self.next_page_btn.clicked.connect(lambda: self._change_page(1))
        pager_row.addWidget(self.prev_page_btn)
        pager_row.addWidget(self.page_lbl)
        pager_row.addWidget(self.next_page_btn)
        pager_row.addStretch(1)

        left_layout.addWidget(self.images_table, stretch=1)
        left_layout.addLayout(pager_row)

        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(10)

        prev_title = QLabel("Selected Image Preview")
        prev_title.setObjectName("SectionTitle")
        self.preview_lbl = QLabel("Select an image to preview")
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setMinimumHeight(200)
        self.preview_lbl.setStyleSheet(
            f"background-color: {COLORS['bg_canvas']}; border: 1px solid {COLORS['border']}; border-radius: 6px;"
        )

        insp_title = QLabel("Inspection & Class Distribution Report")
        insp_title.setObjectName("SectionTitle")
        self.report_view = QTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setPlaceholderText("Click 'Run Quality Inspection' to inspect duplicates, corrupt images, dimensions, class distribution, and labels.")

        right_layout.addWidget(prev_title)
        right_layout.addWidget(self.preview_lbl)
        right_layout.addWidget(insp_title)
        right_layout.addWidget(self.report_view, stretch=1)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([650, 380])
        root.addWidget(splitter, stretch=1)

    def refresh(self) -> None:
        pid = self.ctx.active_project_id
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        if pid:
            datasets = self.ctx.dataset_manager.list_datasets(pid)
            selected_idx = 0
            for i, ds in enumerate(datasets):
                self.dataset_combo.addItem(f"{ds.name} (v{ds.version} • {ds.image_count} imgs)", ds.id)
                if ds.id == self.ctx.active_dataset_id:
                    selected_idx = i
            if datasets:
                self.dataset_combo.setCurrentIndex(selected_idx)
                self.ctx.active_dataset_id = self.dataset_combo.currentData()
        self.dataset_combo.blockSignals(False)
        self._load_images_page(reset_page=True)

    def _on_dataset_changed(self) -> None:
        self.ctx.active_dataset_id = self.dataset_combo.currentData()
        self._load_images_page(reset_page=True)

    def _change_page(self, delta: int) -> None:
        self._current_page = max(0, self._current_page + delta)
        self._load_images_page(reset_page=False)

    def _load_images_page(self, reset_page: bool = False) -> None:
        if reset_page:
            self._current_page = 0
        ds_id = self.ctx.active_dataset_id
        if not ds_id:
            self.images_table.setRowCount(0)
            self.page_lbl.setText("No dataset selected")
            return

        split_val = self.split_filter.currentText()
        split = None if split_val == "all" else split_val
        status_val = self.status_filter.currentText()
        status = None if status_val == "all" else status_val
        offset = self._current_page * self.PAGE_SIZE
        images = self.ctx.dataset_manager.list_images(
            ds_id,
            status=status,
            split=split,
            limit=self.PAGE_SIZE,
            offset=offset,
        )

        self.images_table.setRowCount(len(images))
        for r, im in enumerate(images):
            name_item = QTableWidgetItem(im.file_name)
            name_item.setData(Qt.ItemDataRole.UserRole, im)
            self.images_table.setItem(r, 0, name_item)
            self.images_table.setItem(r, 1, QTableWidgetItem(f"{im.width}x{im.height}"))
            self.images_table.setItem(r, 2, QTableWidgetItem(im.split))
            self.images_table.setItem(r, 3, QTableWidgetItem(im.annotation_status))
            self.images_table.setItem(r, 4, QTableWidgetItem("Corrupt" if im.is_corrupt else "OK"))
            self.images_table.setItem(r, 5, QTableWidgetItem(im.file_path))

        self.page_lbl.setText(f"Page {self._current_page + 1} ({len(images)} shown)")
        self.prev_page_btn.setEnabled(self._current_page > 0)
        self.next_page_btn.setEnabled(len(images) == self.PAGE_SIZE)

    def _on_image_row_selected(self, row: int, _col: int, _prev_r: int, _prev_c: int) -> None:
        if row < 0:
            return
        item = self.images_table.item(row, 0)
        if not item:
            return
        im: ImageRecord | None = item.data(Qt.ItemDataRole.UserRole)
        if im is None or im.is_corrupt:
            self.preview_lbl.setText(im.error_message if im else "Unavailable")
            self.preview_lbl.setPixmap(QPixmap())
            return

        thumb = self.ctx.dataset_manager.ensure_thumbnail(im)
        target = thumb if thumb and thumb.exists() else Path(im.file_path)
        pm = QPixmap(str(target))
        if pm.isNull():
            self.preview_lbl.setText("Failed to render preview")
            return
        scaled = pm.scaled(QSize(340, 220), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.preview_lbl.setPixmap(scaled)

    def _selected_image_record(self) -> ImageRecord | None:
        row = self.images_table.currentRow()
        if row < 0:
            return None
        item = self.images_table.item(row, 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _auto_annotate_unannotated(self) -> None:
        launch_auto_annotate_unannotated(
            parent=self,
            ctx=self.ctx,
            project_id=self.ctx.active_project_id,
            dataset_id=self.ctx.active_dataset_id,
            current_image=self._selected_image_record(),
            on_complete_cb=lambda _res: self._load_images_page(reset_page=False),
        )

    def _require_project(self) -> str | None:
        if not self.ctx.active_project_id:
            QMessageBox.information(self, "Select Project", "Create or activate a project on the Projects page first.")
            return None
        return self.ctx.active_project_id

    def _launch_background_import(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        token = CancellationToken()
        self._active_token = token
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        self.cancel_btn.setVisible(True)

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
        if hasattr(summary, "dataset"):
            self.ctx.active_dataset_id = summary.dataset.id
            self.ctx.signals.datasets_updated.emit(summary.dataset.project_id)
            QMessageBox.information(
                self,
                "Import Complete",
                f"Dataset: {summary.dataset.name}\n"
                f"Valid images: {summary.valid_images}\n"
                f"Corrupt images: {summary.corrupt_images}\n"
                f"Imported annotations: {summary.imported_annotations}",
            )

    def _on_worker_error(self, err: str) -> None:
        QMessageBox.critical(self, "Import Failed", err.splitlines()[0])

    def _on_worker_cancelled(self) -> None:
        QMessageBox.information(self, "Cancelled", "Dataset operation was cancelled.")

    def _on_worker_finished(self) -> None:
        self._active_token = None
        self.progress_bar.setVisible(False)
        self.cancel_btn.setVisible(False)

    def _cancel_active_task(self) -> None:
        if self._active_token:
            self._active_token.cancel()

    def _import_images_folder(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if not folder:
            return
        self._launch_background_import(
            self.ctx.dataset_manager.import_images,
            pid,
            [Path(folder)],
            copy_to_workspace=self.copy_chk.isChecked(),
        )

    def _import_yolo(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Existing YOLO Dataset Root Folder")
        if not folder:
            return
        self._launch_background_import(
            self.ctx.dataset_manager.import_yolo_dataset,
            pid,
            Path(folder),
            copy_to_workspace=self.copy_chk.isChecked(),
        )

    def _import_zip(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        zip_file, _ = QFileDialog.getOpenFileName(self, "Select Dataset ZIP Archive", "", "ZIP Archives (*.zip)")
        if not zip_file:
            return
        self._launch_background_import(
            self.ctx.dataset_manager.import_zip,
            pid,
            Path(zip_file),
        )

    def _import_video(self) -> None:
        pid = self._require_project()
        if not pid:
            return
        video_file, _ = QFileDialog.getOpenFileName(self, "Select MP4 Video", "", "MP4 Video (*.mp4)")
        if not video_file:
            return
        stride, ok = QInputDialog.getInt(self, "Frame Extraction Stride", "Extract every N-th frame:", 15, 1, 1000, 1)
        if not ok:
            return
        max_f, ok2 = QInputDialog.getInt(self, "Maximum Frames", "Maximum frames to extract:", 300, 1, 5000, 10)
        if not ok2:
            return
        self._launch_background_import(
            self.ctx.dataset_manager.import_video,
            pid,
            Path(video_file),
            frame_stride=stride,
            max_frames=max_f,
        )

    def _run_inspection(self) -> None:
        ds_id = self.ctx.active_dataset_id
        if not ds_id:
            QMessageBox.information(self, "No Dataset", "Import or select a dataset first.")
            return
        report = self.ctx.dataset_inspector.inspect_dataset(ds_id, reverify_files=True)
        lines = [
            f"Dataset: {report.dataset_name}",
            f"Total Images: {report.total_images} (Valid: {report.valid_images}, Corrupt: {report.corrupt_images})",
            f"Total Annotations: {report.total_annotations}",
            f"Dimensions: {report.dimension_summary}",
            f"Splits: {report.split_counts}",
            f"Statuses: {report.status_counts}",
            f"Class Distribution: {report.class_distribution}",
            f"Exact Duplicate Groups: {len(report.exact_duplicate_groups)}",
            f"Near Duplicate Groups: {len(report.near_duplicate_groups)}",
            f"Missing Label Files: {len(report.missing_label_images)}",
            f"Empty Label Files: {len(report.empty_label_images)}",
            f"Invalid Label Issues: {len(report.invalid_label_issues)}",
        ]
        if report.corrupt_files:
            lines.append("\nCorrupt Files:")
            for cf in report.corrupt_files[:20]:
                lines.append(f"  - {cf['file_name']}: {cf['error']}")
        if report.exact_duplicate_groups:
            lines.append("\nExact Duplicates:")
            for grp in report.exact_duplicate_groups[:10]:
                lines.append(f"  - {', '.join(grp)}")
        if report.invalid_label_issues:
            lines.append("\nInvalid Labels:")
            for iss in report.invalid_label_issues[:15]:
                lines.append(f"  - {iss['file_name']}: {iss['errors']}")
        self.report_view.setPlainText("\n".join(lines))
