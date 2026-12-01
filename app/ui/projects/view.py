"""Project Manager UI: create projects, manage per-project classes, and save/reload configs."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.annotation_types import TaskType
from app.core.context import AppContext
from app.core.exceptions import AutoAnnotationsError
from app.modules.project_manager.service import ProjectConfig
from app.ui.widgets.common import PageHeader


class NewProjectDialog(QDialog):
    """Modal dialog for creating a new project with independent task and classes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Create New Annotation Project")
        self.setMinimumWidth(460)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(10)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g., PCB Solder Inspection v1")

        self.task_combo = QComboBox()
        self.task_combo.addItems([TaskType.DETECTION.value, TaskType.SEGMENTATION.value])

        self.desc_edit = QLineEdit()
        self.desc_edit.setPlaceholderText("Optional project description")

        self.classes_edit = QLineEdit()
        self.classes_edit.setPlaceholderText("Comma-separated classes (optional), e.g., defect, pad, component")

        self.dataset_edit = QLineEdit()
        self.dataset_edit.setPlaceholderText("Optional external dataset path")
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_dataset)
        ds_row = QHBoxLayout()
        ds_row.addWidget(self.dataset_edit, stretch=1)
        ds_row.addWidget(browse_btn)

        form.addRow("Project Name *", self.name_edit)
        form.addRow("Annotation Task *", self.task_combo)
        form.addRow("Description", self.desc_edit)
        form.addRow("Initial Classes", self.classes_edit)
        form.addRow("Dataset Folder", ds_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout.addLayout(form)
        layout.addWidget(buttons)

    def _browse_dataset(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Directory")
        if folder:
            self.dataset_edit.setText(folder)

    def values(self) -> tuple[str, str, str, str, list[str]]:
        classes = [c.strip() for c in self.classes_edit.text().split(",") if c.strip()]
        return (
            self.name_edit.text().strip(),
            self.task_combo.currentText(),
            self.desc_edit.text().strip(),
            self.dataset_edit.text().strip(),
            classes,
        )


class ProjectsPage(QWidget):
    """Manage projects, project-specific classes, and project JSON configurations."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._selected_project_id: str | None = ctx.active_project_id
        self._build_ui()
        self.ctx.signals.projects_updated.connect(self.refresh)
        self.ctx.signals.active_project_changed.connect(self._on_active_changed)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = PageHeader(
            "Projects & Class Taxonomy",
            "Each project maintains independent tasks, classes, thresholds, and export configurations.",
        )
        new_btn = QPushButton("+ New Project")
        new_btn.setObjectName("PrimaryButton")
        new_btn.clicked.connect(self._create_project)
        save_cfg_btn = QPushButton("Export Config JSON")
        save_cfg_btn.clicked.connect(self._export_config)
        load_cfg_btn = QPushButton("Reload Config JSON")
        load_cfg_btn.clicked.connect(self._import_config)
        header.actions_layout.addWidget(new_btn)
        header.actions_layout.addWidget(save_cfg_btn)
        header.actions_layout.addWidget(load_cfg_btn)
        root.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Project List
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_lbl = QLabel("Projects")
        left_lbl.setObjectName("SectionTitle")
        self.project_list = QListWidget()
        self.project_list.currentItemChanged.connect(self._on_project_selected)

        left_btns = QHBoxLayout()
        self.activate_btn = QPushButton("Set Active")
        self.activate_btn.setObjectName("SuccessButton")
        self.activate_btn.clicked.connect(self._set_active)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("DangerButton")
        self.delete_btn.clicked.connect(self._delete_project)
        left_btns.addWidget(self.activate_btn)
        left_btns.addWidget(self.delete_btn)

        left_layout.addWidget(left_lbl)
        left_layout.addWidget(self.project_list, stretch=1)
        left_layout.addLayout(left_btns)

        # Right: Configuration + Classes
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(16, 14, 16, 14)
        right_layout.setSpacing(12)

        cfg_title = QLabel("Project Configuration")
        cfg_title.setObjectName("SectionTitle")
        right_layout.addWidget(cfg_title)

        form = QFormLayout()
        form.setSpacing(8)
        self.proj_name_edit = QLineEdit()
        self.proj_desc_edit = QLineEdit()
        self.proj_task_combo = QComboBox()
        self.proj_task_combo.addItems([t.value for t in TaskType])
        form.addRow("Project Name", self.proj_name_edit)
        form.addRow("Description", self.proj_desc_edit)
        form.addRow("Task Type", self.proj_task_combo)
        right_layout.addLayout(form)

        # Collapsible Advanced Project Settings
        self.adv_toggle_btn = QPushButton("Advanced Project Settings ▸")
        self.adv_toggle_btn.setCheckable(True)
        self.adv_toggle_btn.setChecked(False)
        self.adv_toggle_btn.clicked.connect(self._toggle_advanced_settings)
        right_layout.addWidget(self.adv_toggle_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        self.adv_panel = QFrame()
        self.adv_panel.setVisible(False)
        adv_form = QFormLayout(self.adv_panel)
        adv_form.setContentsMargins(0, 4, 0, 4)
        adv_form.setSpacing(8)
        self.proj_dataset_edit = QLineEdit()

        thresh_row = QHBoxLayout()
        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.nms_spin = QDoubleSpinBox()
        self.nms_spin.setRange(0.05, 0.99)
        self.nms_spin.setSingleStep(0.05)
        self.dup_spin = QDoubleSpinBox()
        self.dup_spin.setRange(0.10, 0.99)
        self.dup_spin.setSingleStep(0.05)
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 128)
        thresh_row.addWidget(QLabel("Conf:"))
        thresh_row.addWidget(self.conf_spin)
        thresh_row.addWidget(QLabel("NMS IoU:"))
        thresh_row.addWidget(self.nms_spin)
        thresh_row.addWidget(QLabel("Dup IoU:"))
        thresh_row.addWidget(self.dup_spin)
        thresh_row.addWidget(QLabel("Batch:"))
        thresh_row.addWidget(self.batch_spin)

        self.auto_save_chk = QCheckBox("Auto-save human review changes")
        self.show_conf_chk = QCheckBox("Display confidence scores in Annotation Studio")

        adv_form.addRow("Dataset Root", self.proj_dataset_edit)
        adv_form.addRow("Thresholds", thresh_row)
        adv_form.addRow("Review Config", self.auto_save_chk)
        adv_form.addRow("", self.show_conf_chk)
        right_layout.addWidget(self.adv_panel)

        save_proj_btn = QPushButton("Save Project Configuration")
        save_proj_btn.setObjectName("PrimaryButton")
        save_proj_btn.clicked.connect(self._save_project_config)
        right_layout.addWidget(save_proj_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        # Classes section
        cls_hdr = QHBoxLayout()
        cls_title = QLabel("Project Classes (Zero Hardcoded Labels)")
        cls_title.setObjectName("SectionTitle")
        self.new_class_edit = QLineEdit()
        self.new_class_edit.setPlaceholderText("New class name...")
        add_cls_btn = QPushButton("+ Add Class")
        add_cls_btn.clicked.connect(self._add_class)
        cls_hdr.addWidget(cls_title)
        cls_hdr.addStretch(1)
        cls_hdr.addWidget(self.new_class_edit)
        cls_hdr.addWidget(add_cls_btn)
        right_layout.addLayout(cls_hdr)

        self.classes_table = QTableWidget(0, 5)
        self.classes_table.setHorizontalHeaderLabels(["Index", "Class Name", "Color", "Annotations", "Actions"])
        self.classes_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.classes_table.verticalHeader().setVisible(False)
        self.classes_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        right_layout.addWidget(self.classes_table, stretch=1)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([280, 720])
        root.addWidget(splitter, stretch=1)

    def _toggle_advanced_settings(self) -> None:
        expanded = self.adv_toggle_btn.isChecked()
        self.adv_panel.setVisible(expanded)
        self.adv_toggle_btn.setText("Advanced Project Settings ▾" if expanded else "Advanced Project Settings ▸")

    def refresh(self) -> None:
        projects = self.ctx.project_manager.list_projects()
        self.project_list.blockSignals(True)
        self.project_list.clear()
        selected_row = 0 if projects else -1
        for i, p in enumerate(projects):
            marker = " [ACTIVE]" if p.id == self.ctx.active_project_id else ""
            item = QListWidgetItem(f"{p.name} ({p.task_type}){marker}")
            item.setData(Qt.ItemDataRole.UserRole, p.id)
            self.project_list.addItem(item)
            if p.id == (self._selected_project_id or self.ctx.active_project_id):
                selected_row = i
        if selected_row >= 0:
            self.project_list.setCurrentRow(selected_row)
            self._selected_project_id = self.project_list.currentItem().data(Qt.ItemDataRole.UserRole)
        else:
            self._selected_project_id = None
        self.project_list.blockSignals(False)
        self._load_selected_details()

    def _on_active_changed(self, project_id: str) -> None:
        if project_id:
            self._selected_project_id = project_id
        self.refresh()

    def _on_project_selected(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        self._selected_project_id = current.data(Qt.ItemDataRole.UserRole) if current else None
        self._load_selected_details()

    def _load_selected_details(self) -> None:
        pid = self._selected_project_id
        if not pid:
            self.proj_name_edit.clear()
            self.proj_desc_edit.clear()
            self.proj_dataset_edit.clear()
            self.classes_table.setRowCount(0)
            return

        try:
            proj = self.ctx.project_manager.get_project(pid)
            cfg = self.ctx.project_manager.get_project_config(pid)
        except AutoAnnotationsError:
            return

        self.proj_name_edit.setText(proj.name)
        self.proj_desc_edit.setText(proj.description)
        idx = self.proj_task_combo.findText(proj.task_type)
        if idx >= 0:
            self.proj_task_combo.setCurrentIndex(idx)
        self.proj_dataset_edit.setText(proj.dataset_root)

        self.conf_spin.setValue(float(cfg.confidence_thresholds.get("default", 0.25)))
        self.nms_spin.setValue(float(cfg.post_processing.get("nms_iou_threshold", 0.45)))
        self.dup_spin.setValue(float(cfg.post_processing.get("duplicate_iou_threshold", 0.85)))
        self.batch_spin.setValue(int(cfg.model_config.get("batch_size", 8)))
        self.auto_save_chk.setChecked(bool(cfg.review_settings.get("auto_save", True)))
        self.show_conf_chk.setChecked(bool(cfg.review_settings.get("show_confidence", True)))

        classes = self.ctx.class_manager.list_classes(pid)
        counts = self.ctx.class_manager.class_usage_counts(pid)
        self.classes_table.setRowCount(len(classes))
        for r, cls_def in enumerate(classes):
            self.classes_table.setItem(r, 0, QTableWidgetItem(str(cls_def.class_index)))
            self.classes_table.setItem(r, 1, QTableWidgetItem(cls_def.name))

            color_btn = QPushButton(cls_def.color_hex)
            color_btn.setStyleSheet(f"background-color: {cls_def.color_hex}; color: #0B0F14; font-weight: 600;")
            color_btn.clicked.connect(lambda _chk=False, cid=cls_def.id, cur=cls_def.color_hex: self._pick_color(cid, cur))
            self.classes_table.setCellWidget(r, 2, color_btn)

            self.classes_table.setItem(r, 3, QTableWidgetItem(str(counts.get(cls_def.name, 0))))

            action_wrap = QWidget()
            act_row = QHBoxLayout(action_wrap)
            act_row.setContentsMargins(4, 2, 4, 2)
            del_btn = QPushButton("Remove")
            del_btn.setObjectName("DangerButton")
            del_btn.clicked.connect(lambda _chk=False, cid=cls_def.id: self._delete_class(cid))
            act_row.addWidget(del_btn)
            self.classes_table.setCellWidget(r, 4, action_wrap)

    def _create_project(self) -> None:
        dlg = NewProjectDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, task, desc, ds_root, classes = dlg.values()
        try:
            proj = self.ctx.project_manager.create_project(
                name=name,
                task_type=task,
                description=desc,
                dataset_root=ds_root,
                class_names=classes,
            )
            self._selected_project_id = proj.id
            self.ctx.set_active_project(proj.id)
            self.ctx.signals.projects_updated.emit()
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Project Creation Failed", str(exc))

    def _set_active(self) -> None:
        if self._selected_project_id:
            self.ctx.set_active_project(self._selected_project_id)
            self.ctx.signals.projects_updated.emit()

    def _delete_project(self) -> None:
        if not self._selected_project_id:
            return
        ans = QMessageBox.question(
            self,
            "Delete Project",
            "Delete selected project metadata, classes, and annotation records from SQLite?\n"
            "(Original external image files on disk are NEVER deleted.)",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        pid = self._selected_project_id
        self.ctx.project_manager.delete_project(pid)
        if self.ctx.active_project_id == pid:
            remaining = self.ctx.project_manager.list_projects()
            self.ctx.set_active_project(remaining[0].id if remaining else None)
        self._selected_project_id = self.ctx.active_project_id
        self.ctx.signals.projects_updated.emit()

    def _save_project_config(self) -> None:
        if not self._selected_project_id:
            return
        try:
            cfg = self.ctx.project_manager.get_project_config(self._selected_project_id)
            cfg.task_type = self.proj_task_combo.currentText()
            cfg.dataset_path = self.proj_dataset_edit.text().strip()
            cfg.confidence_thresholds["default"] = float(self.conf_spin.value())
            cfg.post_processing["nms_iou_threshold"] = float(self.nms_spin.value())
            cfg.post_processing["duplicate_iou_threshold"] = float(self.dup_spin.value())
            cfg.model_config["batch_size"] = int(self.batch_spin.value())
            cfg.review_settings["auto_save"] = self.auto_save_chk.isChecked()
            cfg.review_settings["show_confidence"] = self.show_conf_chk.isChecked()

            self.ctx.project_manager.update_project_config(
                self._selected_project_id,
                cfg,
                name=self.proj_name_edit.text().strip(),
                description=self.proj_desc_edit.text().strip(),
            )
            self.ctx.signals.projects_updated.emit()
            QMessageBox.information(self, "Saved", "Project configuration saved.")
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Save Failed", str(exc))

    def _add_class(self) -> None:
        if not self._selected_project_id:
            QMessageBox.information(self, "No Project", "Create or select a project first.")
            return
        cname = self.new_class_edit.text().strip()
        if not cname:
            return
        try:
            self.ctx.class_manager.add_class(self._selected_project_id, cname)
            self.new_class_edit.clear()
            self._load_selected_details()
            self.ctx.signals.projects_updated.emit()
        except AutoAnnotationsError as exc:
            QMessageBox.warning(self, "Add Class Failed", str(exc))

    def _pick_color(self, class_id: str, current_hex: str) -> None:
        color = QColorDialog.getColor(QColor(current_hex), self, "Pick Class Color")
        if color.isValid():
            self.ctx.class_manager.update_color(class_id, color.name())
            self._load_selected_details()

    def _delete_class(self, class_id: str) -> None:
        self.ctx.class_manager.delete_class(class_id)
        self._load_selected_details()

    def _export_config(self) -> None:
        if not self._selected_project_id:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Project Config JSON", "project_config.json", "JSON (*.json)")
        if path:
            self.ctx.project_manager.save_config_to_file(self._selected_project_id, Path(path))
            QMessageBox.information(self, "Exported", f"Configuration saved to:\n{path}")

    def _import_config(self) -> None:
        if not self._selected_project_id:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Load Project Config JSON", "", "JSON (*.json)")
        if path:
            try:
                self.ctx.project_manager.load_config_from_file(self._selected_project_id, Path(path))
                self.refresh()
                self.ctx.signals.projects_updated.emit()
                QMessageBox.information(self, "Reloaded", "Project configuration reloaded.")
            except AutoAnnotationsError as exc:
                QMessageBox.warning(self, "Load Failed", str(exc))
