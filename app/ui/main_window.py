"""Main PySide6 application window with 7+1 v2.0 sidebar navigation and Advanced Settings sub-hub."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QGridLayout,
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
from app.ui.auto_annotate.view import AutoAnnotatePage
from app.ui.dashboard.view import DashboardPage
from app.ui.datasets.view import DatasetsPage
from app.ui.exports.view import ExportsPage
from app.ui.jobs.view import JobsPage
from app.ui.models.view import ModelsPage
from app.ui.pipelines.view import PipelinesPage
from app.ui.pipelines.learning_view import LearningPipelinePage
from app.ui.projects.view import ProjectsPage
from app.ui.reference_prediction.view import ReferencePredictionPage
from app.ui.reference_studio.view import ReferenceStudioPage
from app.ui.settings.view import SettingsPage
from app.ui.theme import COLORS, make_svg_icon
from app.ui.training.view import TrainingPage
from app.ui.upload_dataset.view import UploadDatasetPage

logger = get_logger("ui.main_window")


NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("home", "Home", "home"),
    ("projects", "Projects", "projects"),
    ("upload_dataset", "Upload Dataset", "upload_dataset"),
    ("auto_annotate", "Auto Annotate", "auto_annotate"),
    ("review_edit", "Review && Edit", "review_edit"),
    ("training", "Training", "training"),
    ("export_dataset", "Export Dataset", "export_dataset"),
    ("advanced_settings", "Advanced Settings", "advanced_settings"),
)

ADVANCED_ITEMS: tuple[tuple[str, str], ...] = (
    ("models", "Model Registry"),
    ("pipelines", "Pipeline Builder"),
    ("settings_providers", "Local Qwen Settings"),
    ("reference", "Reference Management"),
    ("ref_predict", "Inference Configuration"),
    ("datasets", "Dataset Management"),
    ("adv_training", "Training Configuration"),
    ("jobs", "Job Recovery"),
    ("settings", "Application Settings"),
)

_ADVANCED_KEY_SET: set[str] = {k for k, _ in ADVANCED_ITEMS}


class MainWindow(QMainWindow):
    """Primary desktop window hosting streamlined v2.0 navigation plus full Advanced Settings access."""

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle(f"{APP_TITLE} v{APP_VERSION}")
        self.resize(1380, 860)
        self.setMinimumSize(1040, 680)

        self._nav_buttons: dict[str, QPushButton] = {}
        self._adv_buttons: dict[str, QPushButton] = {}
        self._pages: dict[str, QWidget] = {}
        self._last_advanced_key: str = "models"

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._adv_group = QButtonGroup(self)
        self._adv_group.setExclusive(True)

        self._build_ui()
        self._connect_signals()
        self._refresh_project_selector()
        self.navigate_to("home")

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

        # Left Sidebar (7 Primary Sections + Advanced Settings)
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(240)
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
        ver_lbl = QLabel(f"Universal AI Platform v{APP_VERSION}")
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
            if key == "advanced_settings":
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

        # Collapsible Advanced Settings Top Sub-Navigation Ribbon (hidden on primary sections)
        self.advanced_subnav_bar = QFrame()
        self.advanced_subnav_bar.setObjectName("SubNavBar")
        adv_grid = QGridLayout(self.advanced_subnav_bar)
        adv_grid.setContentsMargins(14, 6, 14, 6)
        adv_grid.setSpacing(6)
        for idx, (akey, alabel) in enumerate(ADVANCED_ITEMS):
            abtn = QPushButton(alabel)
            abtn.setObjectName("SubNavButton")
            abtn.setCheckable(True)
            abtn.clicked.connect(lambda _chk=False, k=akey: self.navigate_to(k))
            self._adv_buttons[akey] = abtn
            self._adv_group.addButton(abtn)
            row, col = divmod(idx, 5)
            adv_grid.addWidget(abtn, row, col)
        self.advanced_subnav_bar.setVisible(False)

        self.stack = QStackedWidget()
        self._register_pages()

        right_col.addWidget(top_bar)
        right_col.addWidget(self.advanced_subnav_bar)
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

    def _wrap_scroll(self, page: QWidget) -> QWidget:
        content = QWidget()
        content.setLayout(page.layout())
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        viewport_layout = QVBoxLayout(page)
        viewport_layout.setContentsMargins(0, 0, 0, 0)
        viewport_layout.addWidget(scroll)
        return page

    def _register_pages(self) -> None:
        home_page = self._wrap_scroll(DashboardPage(self.ctx, self.navigate_to))
        projects_page = self._wrap_scroll(ProjectsPage(self.ctx))
        upload_page = UploadDatasetPage(self.ctx, self.navigate_to)
        auto_page = self._wrap_scroll(AutoAnnotatePage(self.ctx, self.navigate_to))
        review_page = AnnotationStudioPage(self.ctx)  # Full canvas splitter manages own viewport
        training_page = self._wrap_scroll(TrainingPage(self.ctx))
        training_page.learning_button.clicked.connect(lambda: self.navigate_to("learning"))
        export_page = self._wrap_scroll(ExportsPage(self.ctx))

        models_page = self._wrap_scroll(ModelsPage(self.ctx))
        pipelines_page = self._wrap_scroll(PipelinesPage(self.ctx))
        learning_page = self._wrap_scroll(LearningPipelinePage(self.ctx, self._open_ranked_review))
        jobs_page = self._wrap_scroll(JobsPage(self.ctx))
        reference_page = ReferenceStudioPage(self.ctx, on_workflow_step_cb=self._handle_reference_workflow_next)
        ref_predict_page = self._wrap_scroll(
            ReferencePredictionPage(self.ctx, on_open_studio_cb=lambda: self.navigate_to("review_edit"))
        )
        datasets_page = self._wrap_scroll(DatasetsPage(self.ctx))
        settings_page = SettingsPage(self.ctx)  # Already has internal QScrollArea

        unique_pages = [
            home_page,
            projects_page,
            upload_page,
            auto_page,
            review_page,
            training_page,
            export_page,
            models_page,
            pipelines_page,
            learning_page,
            jobs_page,
            reference_page,
            ref_predict_page,
            datasets_page,
            settings_page,
        ]
        for p in unique_pages:
            self.stack.addWidget(p)

        self._pages = {
            # v2.0 Primary Keys
            "home": home_page,
            "projects": projects_page,
            "upload_dataset": upload_page,
            "auto_annotate": auto_page,
            "review_edit": review_page,
            "training": training_page,
            "export_dataset": export_page,
            "advanced_settings": models_page,
            # Advanced Settings & Legacy Backwards-Compatibility Keys
            "dashboard": home_page,
            "studio": review_page,
            "exports": export_page,
            "models": models_page,
            "pipelines": pipelines_page,
            "learning": learning_page,
            "jobs": jobs_page,
            "reference": reference_page,
            "ref_predict": ref_predict_page,
            "datasets": datasets_page,
            "settings": settings_page,
            "settings_providers": settings_page,
            "adv_training": training_page,
        }

    def _open_ranked_review(self, dataset_id, image_ids):
        self.ctx.active_dataset_id = dataset_id
        self.navigate_to("review_edit")
        self._pages["review_edit"].set_ranked_queue(dataset_id, image_ids)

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
        eff_key = self._last_advanced_key if page_key == "advanced_settings" else page_key
        widget = self._pages.get(eff_key)
        if widget is None:
            return

        self.stack.setCurrentWidget(widget)
        is_adv = eff_key in _ADVANCED_KEY_SET or page_key == "advanced_settings"
        self.advanced_subnav_bar.setVisible(is_adv)

        if is_adv:
            self._last_advanced_key = eff_key
            self._pages["advanced_settings"] = widget
            adv_sb_btn = self._nav_buttons.get("advanced_settings")
            if adv_sb_btn is not None:
                adv_sb_btn.setChecked(True)
            sub_btn = self._adv_buttons.get(eff_key)
            if sub_btn is not None:
                sub_btn.setChecked(True)
        else:
            primary_btn = self._nav_buttons.get(eff_key)
            if primary_btn is None:
                # Alias mapping (e.g., "dashboard" -> "home", "studio" -> "review_edit", "exports" -> "export_dataset")
                alias_btn_map = {"dashboard": "home", "studio": "review_edit", "exports": "export_dataset",
                                 "learning": "training"}
                primary_btn = self._nav_buttons.get(alias_btn_map.get(eff_key, ""))
            if primary_btn is not None:
                primary_btn.setChecked(True)

        if hasattr(widget, "refresh"):
            widget.refresh()
        elif eff_key in {"settings", "settings_providers"} and hasattr(widget, "load_values"):
            widget.load_values()  # type: ignore[attr-defined]

        if eff_key == "settings_providers" and hasattr(widget, "focus_section"):
            widget.focus_section("providers")  # type: ignore[attr-defined]
        elif eff_key == "settings" and hasattr(widget, "focus_section"):
            widget.focus_section("top")  # type: ignore[attr-defined]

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

    def _on_top_project_selected(self, idx: int) -> None:
        pid = self.active_project_combo.itemData(idx)
        self.ctx.set_active_project(str(pid) if pid else None)

    def _update_status_telemetry(self) -> None:
        hw = self.ctx.hardware_manager.probe(check_accelerators=False)
        self.ram_status_lbl.setText(
            f"App RAM: {hw.process_rss_mb:.1f} MB | Host Free: {hw.available_ram_mb} MB"
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        self._telemetry_timer.stop()
        logger.info("Shutting down MainWindow cleanly")
        self.ctx.shutdown()
        event.accept()
