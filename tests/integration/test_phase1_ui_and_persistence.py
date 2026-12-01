"""Integration tests for Phase 1 PySide6 MainWindow, navigation, and SQLite persistence across restarts."""

from __future__ import annotations

from pathlib import Path

from app.core.annotation_types import TaskType
from app.core.context import AppContext
from app.ui.main_window import MainWindow, NAV_ITEMS
from tests.conftest import make_synthetic_image


def test_main_window_navigation_and_reopen_persistence(qtbot, storage_dir: Path, tmp_path: Path) -> None:
    # Session 1: launch UI, create project, import dataset, verify UI updates, close
    ctx1 = AppContext(storage_root=storage_dir, persist_bootstrap=False)
    win1 = MainWindow(ctx1)
    qtbot.addWidget(win1)
    win1.show()

    for key, _label, _icon in NAV_ITEMS:
        win1.navigate_to(key)
        assert win1.stack.currentWidget() is win1._pages[key]

    proj = ctx1.project_manager.create_project(
        name="Persisted Industrial Project",
        task_type=TaskType.DETECTION.value,
        class_names=["part_a", "part_b"],
    )
    ctx1.set_active_project(proj.id)

    img_dir = tmp_path / "imgs"
    make_synthetic_image(img_dir / "item_1.jpg", 320, 240)
    make_synthetic_image(img_dir / "item_2.png", 320, 240, (90, 200, 120))
    ctx1.dataset_manager.import_images(proj.id, [img_dir])
    ctx1.signals.projects_updated.emit()
    ctx1.signals.datasets_updated.emit(proj.id)

    win1.navigate_to("dashboard")
    assert win1._pages["dashboard"].card_projects.value_lbl.text() == "1"
    assert win1._pages["dashboard"].card_images.value_lbl.text() == "2"

    win1.close()

    # Session 2: reopen fresh AppContext & MainWindow on same storage_dir
    ctx2 = AppContext(storage_root=storage_dir, persist_bootstrap=False)
    win2 = MainWindow(ctx2)
    qtbot.addWidget(win2)
    try:
        projects = ctx2.project_manager.list_projects()
        assert len(projects) == 1
        assert projects[0].name == "Persisted Industrial Project"
        classes = ctx2.class_manager.list_classes(projects[0].id)
        assert [c.name for c in classes] == ["part_a", "part_b"]

        win2.navigate_to("datasets")
        assert win2._pages["datasets"].images_table.rowCount() == 2
        win2.navigate_to("dashboard")
        assert win2._pages["dashboard"].card_projects.value_lbl.text() == "1"
        assert win2._pages["dashboard"].card_images.value_lbl.text() == "2"
    finally:
        win2.close()
