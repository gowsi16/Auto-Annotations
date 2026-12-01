"""Application entry point for AUTO-ANNOTATIONS desktop application."""

from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path
import sys
import traceback

from PySide6.QtCore import QTimer
from PySide6.QtGui import QPixmapCache
from PySide6.QtWidgets import QApplication, QMessageBox

from app import APP_NAME, APP_VERSION
from app.core.context import AppContext
from app.core.logging_config import get_logger
from app.modules.gemini_vision.gemini_settings import resolve_default_gemini_key_file
from app.modules.gpt_vision.gpt_settings import resolve_default_api_key_file
from app.ui.main_window import MainWindow
from app.ui.theme import apply_dark_industrial_theme


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AUTO-ANNOTATIONS Desktop Platform")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override external storage root directory")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Launch window, verify all pages, and exit cleanly for automated verification",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = parse_args(argv if argv is not None else sys.argv[1:])

    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    apply_dark_industrial_theme(app)

    ctx = AppContext(
        storage_root=args.data_dir,
        persist_bootstrap=(args.data_dir is None),
        auto_discover_models=True,
        api_key_file=resolve_default_api_key_file(),
        gemini_api_key_file=resolve_default_gemini_key_file(),
    )
    QPixmapCache.setCacheLimit(ctx.config.pixmap_cache_mb * 1024)
    logger = get_logger("main")
    logger.info("Starting %s v%s (storage_root=%s)", APP_NAME, APP_VERSION, ctx.config.storage_root)

    def _excepthook(exc_type, exc_value, exc_tb) -> None:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("Unhandled exception:\n%s", tb_text)
        if not args.smoke_test:
            QMessageBox.critical(None, "Unexpected Error", f"{exc_value}\n\nCheck logs for details.")

    sys.excepthook = _excepthook

    window = MainWindow(ctx)
    window.show()

    if args.smoke_test:
        def _run_smoke() -> None:
            for key in (
                "home",
                "projects",
                "upload_dataset",
                "auto_annotate",
                "review_edit",
                "training",
                "export_dataset",
                "advanced_settings",
                "models",
                "pipelines",
                "settings_providers",
                "reference",
                "ref_predict",
                "datasets",
                "jobs",
                "settings",
                "home",
            ):
                window.navigate_to(key)
            window.close()

        QTimer.singleShot(250, _run_smoke)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
