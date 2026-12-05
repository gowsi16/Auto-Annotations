"""Independent entry point for Auto-Annotations V2 (YOLO + SAM + Active Learning)."""

from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path
import sys

_V2_DIR = Path(__file__).resolve().parent
if str(_V2_DIR) not in sys.path:
    sys.path.insert(0, str(_V2_DIR))

from PySide6.QtCore import QTimer
from PySide6.QtGui import QPixmapCache
from PySide6.QtWidgets import QApplication

from app import V2ApplicationContext
from ui.main_window import NAV_ITEMS, V2MainWindow
from ui.theme import apply_v2_theme


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-Annotations V2 (YOLO + SAM + Active Learning)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override isolated V2 workspace directory")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Open V2 main window, visit all 11 pages, and exit cleanly",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = parse_args(argv if argv is not None else sys.argv[1:])

    qt_app = QApplication(sys.argv[:1])
    qt_app.setApplicationName("AUTO-ANNOTATIONS V2")
    qt_app.setApplicationVersion("2.0.0")
    apply_v2_theme(qt_app)

    ctx = V2ApplicationContext(workspace_root=args.data_dir, auto_discover_models=True)
    QPixmapCache.setCacheLimit(ctx.config.pixmap_cache_mb * 1024)

    win = V2MainWindow(ctx)
    win.show()

    if args.smoke_test:
        def _visit_all() -> None:
            for key, _label in NAV_ITEMS:
                win.navigate_to(key)
            win.close()

        QTimer.singleShot(200, _visit_all)

    return qt_app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
