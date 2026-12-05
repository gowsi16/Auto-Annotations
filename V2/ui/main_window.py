"""MainWindow with 11-page navigation for Auto-Annotations V2 (YOLO + SAM + Active Learning)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app import V2ApplicationContext
from ui.pages_pipeline import (
    ActiveLearningPage,
    AnnotationEnginePage,
    SeedPrepPage,
    TrainingPage,
)
from ui.pages_review_export import (
    FinalAnnotatePage,
    ReviewStudioPage,
    ValidationReportsPage,
)
from ui.pages_setup import (
    DashboardPage,
    DatasetManagerPage,
    ModelManagerPage,
    SettingsPage,
)
from ui.theme import COLORS

NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("dashboard", "1. Dashboard"),
    ("datasets", "2. Dataset Manager"),
    ("models", "3. Model Manager"),
    ("annotate", "4. Annotation Engine"),
    ("seed_prep", "5. Seed Preparation"),
    ("training", "6. Training"),
    ("active_learning", "7. Active Learning"),
    ("review", "8. Review Studio"),
    ("final_annotate", "9. Final Auto-Annotate"),
    ("reports", "10. Validation && Reports"),
    ("settings", "11. Settings"),
)


class V2MainWindow(QMainWindow):
    """Independent V2 desktop workspace."""

    def __init__(self, ctx: V2ApplicationContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle(f"{ctx.config.app_name} v{ctx.config.version} — YOLO + SAM + Active Learning")
        self.resize(1360, 860)
        self.setMinimumSize(1024, 680)

        central = QWidget()
        self.setCentralWidget(central)
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # Left Navigation Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(225)
        side_lay = QVBoxLayout(sidebar)
        side_lay.setContentsMargins(6, 14, 6, 12)
        side_lay.setSpacing(4)

        brand = QLabel("AUTO-ANNOTATIONS V2")
        brand.setStyleSheet(f"color: {COLORS['accent']}; font-size: 14px; font-weight: 800; padding: 6px 10px; background: transparent;")
        sub = QLabel("YOLO + SAM + Active Learning")
        sub.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; padding: 0 10px 8px 10px; background: transparent;")
        side_lay.addWidget(brand)
        side_lay.addWidget(sub)

        self._nav_buttons: dict[str, QPushButton] = {}
        self._stack = QStackedWidget()
        self._pages: dict[str, QWidget] = {
            "dashboard": DashboardPage(ctx, self.navigate_to),
            "datasets": DatasetManagerPage(ctx),
            "models": ModelManagerPage(ctx),
            "annotate": AnnotationEnginePage(ctx),
            "seed_prep": SeedPrepPage(ctx),
            "training": TrainingPage(ctx),
            "active_learning": ActiveLearningPage(ctx, lambda: self.navigate_to("review")),
            "review": ReviewStudioPage(ctx),
            "final_annotate": FinalAnnotatePage(ctx),
            "reports": ValidationReportsPage(ctx),
            "settings": SettingsPage(ctx),
        }

        for key, label in NAV_ITEMS:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self.navigate_to(k))
            self._nav_buttons[key] = btn
            side_lay.addWidget(btn)
            self._stack.addWidget(self._pages[key])

        side_lay.addStretch(1)
        shell.addWidget(sidebar)

        # Right Main Content Area
        right = QWidget()
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        top_lay = QHBoxLayout(topbar)
        top_lay.setContentsMargins(16, 10, 16, 10)
        self.top_status_lbl = QLabel("Local Inference Ready (YOLO + SAM)")
        self.top_status_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; background: transparent;")
        top_lay.addWidget(self.top_status_lbl)
        top_lay.addStretch(1)
        right_lay.addWidget(topbar)
        right_lay.addWidget(self._stack, stretch=1)
        shell.addWidget(right, stretch=1)

        self.ctx.signals.project_changed.connect(lambda _p: self._refresh_current())
        self.ctx.signals.models_updated.connect(self._refresh_current)
        self.ctx.signals.annotations_updated.connect(lambda _p: self._refresh_current())
        self.navigate_to("dashboard")

    def navigate_to(self, key: str) -> None:
        if key not in self._pages:
            return
        for k, btn in self._nav_buttons.items():
            btn.setProperty("active", "true" if k == key else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        page = self._pages[key]
        self._stack.setCurrentWidget(page)
        if hasattr(page, "refresh"):
            page.refresh()
        self._update_top_bar()

    def _refresh_current(self) -> None:
        cur = self._stack.currentWidget()
        if cur is not None and hasattr(cur, "refresh"):
            cur.refresh()
        self._update_top_bar()

    def _update_top_bar(self) -> None:
        pid = self.ctx.active_project_id
        pname = self.ctx.projects.get_project(pid).name if pid else "No Project"
        self.top_status_lbl.setText(f"Active Project: {pname} | Models: {len(self.ctx.models.list_models())} | Workspace: {self.ctx.config.workspace_root}")

    def closeEvent(self, event: QCloseEvent) -> None:
        self.ctx.shutdown()
        super().closeEvent(event)
