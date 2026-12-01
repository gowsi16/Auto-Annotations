"""Real-time Dashboard displaying projects, datasets, review queues, models, and hardware status."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.context import AppContext
from app.database.repositories import ImageRepository, JobRepository, ModelRepository, ProjectRepository
from app.ui.theme import COLORS
from app.ui.widgets.common import MetricCard, PageHeader


class DashboardPage(QWidget):
    """Overview of workspace metrics, recent jobs, recent projects, and system resources."""

    def __init__(self, ctx: AppContext, navigate_cb: Callable[[str], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.navigate_cb = navigate_cb

        self.project_repo = ProjectRepository(ctx.db)
        self.image_repo = ImageRepository(ctx.db)
        self.model_repo = ModelRepository(ctx.db)
        self.job_repo = JobRepository(ctx.db)

        self._build_ui()
        self.ctx.signals.projects_updated.connect(self.refresh)
        self.ctx.signals.datasets_updated.connect(lambda _pid: self.refresh())
        self.ctx.signals.models_updated.connect(self.refresh)
        self.ctx.signals.jobs_updated.connect(self.refresh)
        self.ctx.signals.annotations_updated.connect(lambda _pid: self.refresh())
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(16)

        header = PageHeader(
            "Workspace Dashboard",
            "Overview of projects, datasets, human review queues, AI models, and system memory.",
        )
        new_proj_btn = QPushButton("+ New Project")
        new_proj_btn.setObjectName("PrimaryButton")
        new_proj_btn.clicked.connect(lambda: self.navigate_cb("projects"))
        import_btn = QPushButton("Import Dataset")
        import_btn.clicked.connect(lambda: self.navigate_cb("datasets"))
        ref_btn = QPushButton("Manual Reference")
        ref_btn.clicked.connect(lambda: self.navigate_cb("reference"))
        studio_btn = QPushButton("Open Studio")
        studio_btn.clicked.connect(lambda: self.navigate_cb("studio"))
        header.actions_layout.addWidget(new_proj_btn)
        header.actions_layout.addWidget(import_btn)
        header.actions_layout.addWidget(ref_btn)
        header.actions_layout.addWidget(studio_btn)
        root.addWidget(header)

        # KPI Grid (5 required metrics)
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(12)
        self.card_projects = MetricCard("Total Projects", "0", "Configured annotation projects", COLORS["accent"])
        self.card_images = MetricCard("Total Images", "0", "Indexed across datasets", COLORS["cyan"])
        self.card_annotated = MetricCard("Annotated Images", "0", "With active annotations", COLORS["emerald"])
        self.card_pending = MetricCard("Pending Reviews", "0", "AI predictions awaiting review", COLORS["violet"])
        self.card_models = MetricCard("Registered Models", "0", "Detection / Seg / SAM", COLORS["cyan"])

        kpi_grid.addWidget(self.card_projects, 0, 0)
        kpi_grid.addWidget(self.card_images, 0, 1)
        kpi_grid.addWidget(self.card_annotated, 0, 2)
        kpi_grid.addWidget(self.card_pending, 0, 3)
        kpi_grid.addWidget(self.card_models, 0, 4)
        root.addLayout(kpi_grid)

        # Hardware Banner
        hw_frame = QFrame()
        hw_frame.setObjectName("Card")
        hw_row = QHBoxLayout(hw_frame)
        hw_row.setContentsMargins(14, 10, 14, 10)
        self.hw_label = QLabel("System Telemetry: loading...")
        self.hw_label.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent;")
        self.storage_label = QLabel("")
        self.storage_label.setStyleSheet(f"color: {COLORS['text_muted']}; background: transparent;")
        hw_row.addWidget(self.hw_label, stretch=1)
        hw_row.addWidget(self.storage_label)
        root.addWidget(hw_frame)

        # Recent Projects & Recent Jobs Split
        tables_row = QHBoxLayout()
        tables_row.setSpacing(14)

        proj_card = QFrame()
        proj_card.setObjectName("Card")
        proj_layout = QVBoxLayout(proj_card)
        proj_layout.setContentsMargins(14, 12, 14, 12)
        proj_title = QLabel("Recent Projects (Double-click to activate)")
        proj_title.setObjectName("SectionTitle")
        self.projects_table = QTableWidget(0, 4)
        self.projects_table.setHorizontalHeaderLabels(["Project", "Task", "Images", "Updated"])
        self.projects_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.projects_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.projects_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.projects_table.verticalHeader().setVisible(False)
        self.projects_table.cellDoubleClicked.connect(self._on_project_double_clicked)
        proj_layout.addWidget(proj_title)
        proj_layout.addWidget(self.projects_table)

        jobs_card = QFrame()
        jobs_card.setObjectName("Card")
        jobs_layout = QVBoxLayout(jobs_card)
        jobs_layout.setContentsMargins(14, 12, 14, 12)
        jobs_title = QLabel("Recent Auto-Annotation Jobs")
        jobs_title.setObjectName("SectionTitle")
        self.jobs_table = QTableWidget(0, 4)
        self.jobs_table.setHorizontalHeaderLabels(["Job ID", "Status", "Progress", "Created"])
        self.jobs_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.jobs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.jobs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.jobs_table.verticalHeader().setVisible(False)
        jobs_layout.addWidget(jobs_title)
        jobs_layout.addWidget(self.jobs_table)

        tables_row.addWidget(proj_card, stretch=1)
        tables_row.addWidget(jobs_card, stretch=1)
        root.addLayout(tables_row, stretch=1)

    def refresh(self) -> None:
        self.card_projects.set_value(str(self.project_repo.count()))
        self.card_images.set_value(str(self.image_repo.count_all()))
        self.card_annotated.set_value(str(self.image_repo.count_annotated()))
        self.card_pending.set_value(str(self.image_repo.count_pending_review()))
        self.card_models.set_value(str(self.model_repo.count()))

        hw = self.ctx.hardware_manager.probe(check_accelerators=False)
        free_gb = self.ctx.hardware_manager.free_disk_gb(self.ctx.config.storage_root)
        self.hw_label.setText(
            f"Host: {hw.os_name} | CPU Cores: {hw.cpu_cores_logical} | "
            f"RAM: {hw.available_ram_mb} MB free / {hw.total_ram_mb} MB total | "
            f"App RSS: {hw.process_rss_mb} MB"
        )
        self.storage_label.setText(f"Storage: {self.ctx.config.storage_root} ({free_gb} GB free)")

        projects = self.project_repo.list_all()[:15]
        self.projects_table.setRowCount(len(projects))
        for row_idx, proj in enumerate(projects):
            summary = self.ctx.project_manager.project_summary(proj.id)
            name_item = QTableWidgetItem(proj.name)
            name_item.setData(Qt.ItemDataRole.UserRole, proj.id)
            self.projects_table.setItem(row_idx, 0, name_item)
            self.projects_table.setItem(row_idx, 1, QTableWidgetItem(proj.task_type))
            self.projects_table.setItem(row_idx, 2, QTableWidgetItem(str(summary["total_images"])))
            self.projects_table.setItem(row_idx, 3, QTableWidgetItem(proj.updated_at[:19].replace("T", " ")))

        jobs = self.job_repo.list_recent(limit=15)
        self.jobs_table.setRowCount(len(jobs))
        for row_idx, job in enumerate(jobs):
            self.jobs_table.setItem(row_idx, 0, QTableWidgetItem(job.id[:8]))
            self.jobs_table.setItem(row_idx, 1, QTableWidgetItem(job.status))
            self.jobs_table.setItem(row_idx, 2, QTableWidgetItem(f"{job.processed_images}/{job.total_images}"))
            self.jobs_table.setItem(row_idx, 3, QTableWidgetItem(job.created_at[:19].replace("T", " ")))

    def _on_project_double_clicked(self, row: int, _col: int) -> None:
        item = self.projects_table.item(row, 0)
        if item:
            pid = item.data(Qt.ItemDataRole.UserRole)
            if pid:
                self.ctx.set_active_project(str(pid))
                self.navigate_cb("datasets")
