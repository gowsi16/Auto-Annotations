"""Main PySide6 application window with 10-section sidebar navigation."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from app import APP_NAME, APP_TITLE, APP_VERSION
from app.core.context import AppContext
from app.core.logging_config import get_logger
from app.ui.annotation_editor.view import AnnotationStudioPage
from app.ui.dashboard.view import DashboardPage
from app.ui.datasets.view import DatasetsPage
from app.ui.exports.view import ExportsPage
from app.ui.jobs.view import JobsPage
from app.ui.models.view import ModelsPage
from app.ui.pipelines.view import PipelinesPage
from app.ui.projects.view import ProjectsPage
from app.ui.reference_prediction.view import ReferencePredictionPage
from app.ui.reference_studio.view import ReferenceStudioPage
from app.ui.settings.view import SettingsPage
from app.ui.theme import COLORS, make_svg_icon
from app.ui.training.view import TrainingPage

logger = get_logger("ui.main_window")


NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("dashboard", "Dashboard", "dashboard"),
    ("projects", "Projects", "projects"),
    ("datasets", "Datasets", "datasets"),
    ("reference", "Reference Studio", "reference"),
    ("ref_predict", "Reference-Based AI Prediction", "ref_predict"),
    ("studio", "Annotation Studio", "studio"),
    ("models", "Models", "models"),
    ("pipelines", "Pipelines", "pipelines"),
    ("jobs", "Jobs", "jobs"),
    ("training", "Training", "training"),
    ("exports", "Exports", "exports"),
    ("settings", "Settings", "settings"),
)


class MainWindow(QMainWindow):
    """Primary desktop window hosting navigation, top project switcher, and stacked modules."""

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle(f"{APP_TITLE} v{APP_VERSION}")
        self.resize(1360, 840)
        self.setMinimumSize(1040, 680)

        self._nav_buttons: dict[str, QPushButton] = {}
        self._pages: dict[str, QWidget] = {}
        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)

        self._build_ui()
        self._connect_signals()
        self._refresh_project_selector()
        self.navigate_to("dashboard")

        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(4000)
        self._telemetry_timer.timeout.connect(self._update_status_telemetry)
        self._telemetry_timer.start()
        self._update_status_telemetry()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        shell_layout = QHBoxLayout(central)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)

        # Left Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(248)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(0, 14, 0, 12)
        sb_layout.setSpacing(4)

        brand_wrap = QWidget()
        brand_layout = QVBoxLayout(brand_wrap)
        brand_layout.setContentsMargins(16, 4, 16, 14)
        brand_layout.setSpacing(2)
        brand_lbl = QLabel(APP_NAME)
        brand_lbl.setStyleSheet(
            f"color: {COLORS['accent']}; font-size: 15px; font-weight: 800; letter-spacing: 0.8px; background: transparent;"
        )
        ver_lbl = QLabel(f"Universal CV Platform v{APP_VERSION}")
        ver_lbl.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; background: transparent;")
        brand_layout.addWidget(brand_lbl)
        brand_layout.addWidget(ver_lbl)
        sb_layout.addWidget(brand_wrap)

        for key, label, icon_key in NAV_ITEMS:
            btn = QPushButton(f"  {label}")
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setIcon(make_svg_icon(icon_key, COLORS["text_secondary"], 17))
            btn.setIconSize(QSize(17, 17))
            btn.clicked.connect(lambda _chk=False, k=key: self.navigate_to(k))
            self._nav_buttons[key] = btn
            self._nav_group.addButton(btn)
            if key == "settings":
                sb_layout.addStretch(1)
            sb_layout.addWidget(btn)

        # Right Main Content Column
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(50)
        top_row = QHBoxLayout(top_bar)
        top_row.setContentsMargins(18, 6, 18, 6)

        top_row.addWidget(QLabel("Active Project:"))
        self.active_project_combo = QComboBox()
        self.active_project_combo.setMinimumWidth(260)
        self.active_project_combo.currentIndexChanged.connect(self._on_top_project_selected)
        top_row.addWidget(self.active_project_combo)
        top_row.addStretch(1)

        self.data_root_badge = QLabel(f"Data Root: {self.ctx.config.storage_root}")
        self.data_root_badge.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; background: transparent;")
        top_row.addWidget(self.data_root_badge)

        self.stack = QStackedWidget()
        self._register_pages()

        right_col.addWidget(top_bar)
        right_col.addWidget(self.stack, stretch=1)

        shell_layout.addWidget(sidebar)
        shell_layout.addLayout(right_col, stretch=1)

        # Status Bar
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self.ram_status_lbl = QLabel("RAM: -- MB")
        self.db_status_lbl = QLabel("SQLite: Connected")
        status_bar.addPermanentWidget(self.db_status_lbl)
        status_bar.addPermanentWidget(self.ram_status_lbl)

    def _register_pages(self) -> None:
        jobs_page = JobsPage(self.ctx)
        self._pages = {
            "dashboard": DashboardPage(self.ctx, self.navigate_to),
            "projects": ProjectsPage(self.ctx),
            "datasets": DatasetsPage(self.ctx),
            "reference": ReferenceStudioPage(self.ctx, on_workflow_step_cb=self._handle_reference_workflow_next),
            "ref_predict": ReferencePredictionPage(self.ctx, on_open_studio_cb=lambda: self.navigate_to("studio")),
            "studio": AnnotationStudioPage(self.ctx),
            "models": ModelsPage(self.ctx),
            "pipelines": PipelinesPage(self.ctx, on_launch_job_cb=self._launch_and_open_job),
            "jobs": jobs_page,
            "training": TrainingPage(self.ctx),
            "exports": ExportsPage(self.ctx),
            "settings": SettingsPage(self.ctx),
        }
        for key, _label, _icon in NAV_ITEMS:
            page = self._pages[key]
            if key != "settings":
                content = QWidget()
                content.setLayout(page.layout())
                scroll = QScrollArea()
                scroll.setFrameShape(QFrame.Shape.NoFrame)
                scroll.setWidgetResizable(True)
                scroll.setWidget(content)
                viewport_layout = QVBoxLayout(page)
                viewport_layout.setContentsMargins(0, 0, 0, 0)
                viewport_layout.addWidget(scroll)
            self.stack.addWidget(page)

    def _launch_and_open_job(self, job_id: str) -> None:
        self.navigate_to("jobs")
        jobs_page: JobsPage = self._pages["jobs"]  # type: ignore[assignment]
        jobs_page.start_job(job_id)

    def _handle_reference_workflow_next(self, target_page: str) -> None:
        if target_page == "training":
            training_page: TrainingPage = self._pages["training"]  # type: ignore[assignment]
            training_page.chk_ref_gt_only.setChecked(True)
        self.navigate_to(target_page)

    def _connect_signals(self) -> None:
        self.ctx.signals.projects_updated.connect(self._refresh_project_selector)
        self.ctx.signals.active_project_changed.connect(lambda _pid: self._refresh_project_selector())
        self.ctx.signals.settings_updated.connect(
            lambda: self.data_root_badge.setText(f"Data Root: {self.ctx.config.storage_root}")
        )

    def navigate_to(self, page_key: str) -> None:
        widget = self._pages.get(page_key)
        btn = self._nav_buttons.get(page_key)
        if widget is None:
            return
        self.stack.setCurrentWidget(widget)
        if btn is not None:
            btn.setChecked(True)
        if hasattr(widget, "refresh"):
            widget.refresh()

    def _refresh_project_selector(self) -> None:
        projects = self.ctx.project_manager.list_projects()
        self.active_project_combo.blockSignals(True)
        self.active_project_combo.clear()
        if not projects:
            self.active_project_combo.addItem("(No projects — create one in Projects)", None)
        else:
            sel_idx = 0
            for i, proj in enumerate(projects):
                self.active_project_combo.addItem(f"{proj.name} [{proj.task_type}]", proj.id)
                if proj.id == self.ctx.active_project_id:
                    sel_idx = i
            self.active_project_combo.setCurrentIndex(sel_idx)
        self.active_project_combo.blockSignals(False)

    def _on_top_project_selected(self) -> None:
        pid = self.active_project_combo.currentData()
        self.ctx.set_active_project(str(pid) if pid else None)

    def _update_status_telemetry(self) -> None:
        rss_mb = self.ctx.hardware_manager.current_process_ram_mb()
        self.ram_status_lbl.setText(f"App RAM: {rss_mb:.1f} MB")

    def closeEvent(self, event: QCloseEvent) -> None:
        logger.info("Shutting down MainWindow...")
        self._telemetry_timer.stop()
        self.ctx.shutdown()
        super().closeEvent(event)
