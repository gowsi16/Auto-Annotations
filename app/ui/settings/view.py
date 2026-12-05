"""Settings UI: configurable external storage, memory limits, DB backup, and live log viewer."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.context import AppContext
from app.core.exceptions import AutoAnnotationsError
from app.core.logging_config import get_memory_log_handler
from app.modules.gpt_vision.gpt_api_client import ConnectionTestResult
from app.modules.ollama_vision.ollama_api_client import OllamaApiClient
from app.modules.ollama_vision.ollama_settings import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL_ID,
    OllamaSettings,
)
from app.ui.theme import COLORS
from app.ui.widgets.common import PageHeader
from app.workers.base_worker import FunctionWorker


class SettingsPage(QWidget):
    """Application settings, storage path configuration, backups, and diagnostics."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._build_ui()
        self.load_values()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll = scroll
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        header = PageHeader(
            "Settings, API Providers & Diagnostics",
            "Configure external storage directory, local Qwen settings, hardware limits, backups, and logs.",
        )
        root.addWidget(header)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        storage_row = QHBoxLayout()
        self.storage_edit = QLineEdit()
        self.storage_edit.setReadOnly(True)
        browse_btn = QPushButton("Change Storage Folder...")
        browse_btn.clicked.connect(self._browse_storage)
        open_btn = QPushButton("Open in Explorer")
        open_btn.clicked.connect(self._open_storage_dir)
        storage_row.addWidget(self.storage_edit, stretch=1)
        storage_row.addWidget(browse_btn)
        storage_row.addWidget(open_btn)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda"])

        self.ram_limit_spin = QSpinBox()
        self.ram_limit_spin.setRange(512, 65536)
        self.ram_limit_spin.setSingleStep(512)
        self.ram_limit_spin.setSuffix(" MB")

        self.thumb_px_spin = QSpinBox()
        self.thumb_px_spin.setRange(128, 1024)
        self.thumb_px_spin.setSingleStep(64)
        self.thumb_px_spin.setSuffix(" px")

        self.unload_chk = QCheckBox("Unload AI models immediately after batch job completes (recommended for 8 GB RAM)")

        save_btn = QPushButton("Save Global Settings")
        save_btn.setObjectName("PrimaryButton")
        save_btn.clicked.connect(self._save)

        form.addRow("External Storage Root", storage_row)
        form.addRow("Default Inference Device", self.device_combo)
        form.addRow("Soft RAM Budget", self.ram_limit_spin)
        form.addRow("Thumbnail Max Size", self.thumb_px_spin)
        form.addRow("Memory Policy", self.unload_chk)
        form.addRow("", save_btn)
        root.addWidget(card)

        # Local Ollama Vision (Qwen3-VL / Offline) Configuration Card
        ollama_card = QFrame()
        ollama_card.setObjectName("Card")
        ollama_layout = QVBoxLayout(ollama_card)
        ollama_layout.setContentsMargins(16, 14, 16, 14)
        ollama_layout.setSpacing(10)

        ollama_title = QLabel("Local Qwen Vision")
        ollama_title.setObjectName("SectionTitle")
        ollama_layout.addWidget(ollama_title)

        ol_form = QFormLayout()
        ol_form.setSpacing(9)

        self.ollama_base_url_edit = QLineEdit()
        self.ollama_base_url_edit.setPlaceholderText(DEFAULT_OLLAMA_BASE_URL)

        ol_model_row = QHBoxLayout()
        self.ollama_model_id_edit = QLineEdit()
        self.ollama_model_id_edit.setPlaceholderText(DEFAULT_OLLAMA_MODEL_ID)
        self.ollama_save_btn = QPushButton("Save Ollama Settings")
        self.ollama_save_btn.setObjectName("SuccessButton")
        self.ollama_save_btn.clicked.connect(lambda: self.save_ollama_settings(show_dialog=True))
        self.ollama_refresh_btn = QPushButton("Check Local Models")
        self.ollama_refresh_btn.clicked.connect(self.refresh_ollama_models)
        self.ollama_test_btn = QPushButton("Test Ollama")
        self.ollama_test_btn.setObjectName("PrimaryButton")
        self.ollama_test_btn.clicked.connect(self.test_ollama_connection)
        ol_model_row.addWidget(self.ollama_model_id_edit, stretch=1)
        ol_model_row.addWidget(self.ollama_save_btn)
        ol_model_row.addWidget(self.ollama_refresh_btn)
        ol_model_row.addWidget(self.ollama_test_btn)

        self.ollama_active_model_lbl = QLabel(f"Selected Local Model: {DEFAULT_OLLAMA_MODEL_ID}")
        self.ollama_conn_status_lbl = QLabel("Connection Status: Untested")

        ol_form.addRow("Ollama Server URL", self.ollama_base_url_edit)
        ol_form.addRow("Ollama Model Tag", ol_model_row)
        ol_form.addRow("Active Local Model", self.ollama_active_model_lbl)
        ol_form.addRow("Daemon Status", self.ollama_conn_status_lbl)
        ollama_layout.addLayout(ol_form)
        self.ollama_card = ollama_card
        root.addWidget(ollama_card)

        # Backup & Recovery Card
        bk_card = QFrame()
        bk_card.setObjectName("Card")
        bk_row = QHBoxLayout(bk_card)
        bk_row.setContentsMargins(16, 12, 16, 12)
        bk_lbl = QLabel("Database Maintenance & Backup:")
        bk_lbl.setObjectName("SectionTitle")
        integrity_btn = QPushButton("Run SQLite Integrity Check")
        integrity_btn.clicked.connect(self._run_integrity)
        backup_btn = QPushButton("Create Timestamped DB Backup")
        backup_btn.setObjectName("SuccessButton")
        backup_btn.clicked.connect(self._create_backup)
        restore_btn = QPushButton("Restore DB From Backup...")
        restore_btn.clicked.connect(self._restore_backup)
        bk_row.addWidget(bk_lbl)
        bk_row.addStretch(1)
        bk_row.addWidget(integrity_btn)
        bk_row.addWidget(backup_btn)
        bk_row.addWidget(restore_btn)
        root.addWidget(bk_card)

        # Live Log Viewer
        log_card = QFrame()
        log_card.setObjectName("Card")
        log_layout = QVBoxLayout(log_card)
        log_layout.setContentsMargins(14, 12, 14, 12)
        log_hdr = QHBoxLayout()
        log_title = QLabel("Application Logs")
        log_title.setObjectName("SectionTitle")
        refresh_log_btn = QPushButton("Refresh Logs")
        refresh_log_btn.clicked.connect(self._refresh_logs)
        log_hdr.addWidget(log_title)
        log_hdr.addStretch(1)
        log_hdr.addWidget(refresh_log_btn)

        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(140)
        self.log_text.setStyleSheet('font-family: "Consolas", monospace; font-size: 12px;')
        log_layout.addLayout(log_hdr)
        log_layout.addWidget(self.log_text, stretch=1)
        root.addWidget(log_card, stretch=1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def load_values(self) -> None:
        cfg = self.ctx.config
        self.storage_edit.setText(str(cfg.storage_root))
        idx = self.device_combo.findText(cfg.default_device)
        if idx >= 0:
            self.device_combo.setCurrentIndex(idx)
        self.ram_limit_spin.setValue(cfg.max_ram_usage_mb)
        self.thumb_px_spin.setValue(cfg.thumbnail_max_px)
        self.unload_chk.setChecked(cfg.unload_model_after_job)
        self._refresh_ollama_section()
        self._refresh_logs()

    def focus_section(self, section: str) -> None:
        if section == "providers":
            self._scroll.ensureWidgetVisible(self.ollama_card, 0, 20)
        else:
            self._scroll.verticalScrollBar().setValue(0)

    def _refresh_ollama_section(self) -> None:
        cfg = self.ctx.ollama_settings_manager.load()
        self.ollama_base_url_edit.setText(cfg.base_url)
        self.ollama_model_id_edit.setText(cfg.model_id)
        self.ollama_active_model_lbl.setText(f"Selected Local Model: {cfg.model_id} @ {cfg.base_url}")

        st = cfg.last_connection_status
        msg = cfg.last_connection_message
        color = {"connected": COLORS["emerald"], "error": COLORS["rose"]}.get(st, COLORS["text_secondary"])
        status_text = f"Status: {st.upper()}"
        if msg:
            status_text += f" — {msg}"
        self.ollama_conn_status_lbl.setText(status_text)
        self.ollama_conn_status_lbl.setStyleSheet(f"color: {color}; font-weight: 600;")

    def save_ollama_settings(self, show_dialog: bool = False) -> OllamaSettings | None:
        cur = self.ctx.ollama_settings_manager.load()
        try:
            cur.base_url = self.ollama_base_url_edit.text().strip() or DEFAULT_OLLAMA_BASE_URL
            cur.model_id = self.ollama_model_id_edit.text().strip() or DEFAULT_OLLAMA_MODEL_ID
            saved = self.ctx.ollama_settings_manager.save(cur)
        except AutoAnnotationsError as exc:
            if show_dialog:
                QMessageBox.warning(self, "Invalid Ollama Settings", str(exc))
            return None
        self.ctx.model_registry.register_ollama_vision_provider(model_id=saved.model_id)
        self._refresh_ollama_section()
        self.ctx.signals.models_updated.emit()
        self.ctx.signals.settings_updated.emit()
        if show_dialog:
            QMessageBox.information(self, "Ollama Settings Saved", f"Configured Local Ollama model: {saved.model_id}")
        return saved

    def refresh_ollama_models(self) -> None:
        saved = self.save_ollama_settings(show_dialog=False)
        if saved is None:
            return
        try:
            models = OllamaApiClient().list_models(base_url=saved.base_url, timeout_sec=5.0)
            msg = (
                f"Installed local models ({len(models)}): {', '.join(models)}"
                if models
                else f"No local models pulled yet. Run: ollama pull {DEFAULT_OLLAMA_MODEL_ID}"
            )
            self.ctx.ollama_settings_manager.update_connection_status("connected" if models else "untested", msg)
            self._refresh_ollama_section()
        except Exception as exc:
            self.ctx.ollama_settings_manager.update_connection_status("error", str(exc))
            self._refresh_ollama_section()

    def test_ollama_connection(self) -> None:
        saved = self.save_ollama_settings(show_dialog=False)
        if saved is None:
            return
        self.ollama_test_btn.setEnabled(False)
        self.ollama_conn_status_lbl.setText(f"Testing local Ollama ({saved.model_id})...")
        self.ollama_conn_status_lbl.setStyleSheet(f"color: {COLORS['cyan']};")

        def _check() -> ConnectionTestResult:
            return OllamaApiClient().test_connection(base_url=saved.base_url, model_id=saved.model_id)

        worker = FunctionWorker(_check)
        worker.signals.result.connect(self._on_ollama_test_result)
        worker.signals.error.connect(self._on_ollama_test_error)
        worker.signals.finished.connect(lambda: self.ollama_test_btn.setEnabled(True))
        self.ctx.thread_pool.start(worker)

    def _on_ollama_test_result(self, result: ConnectionTestResult) -> None:
        self.ctx.ollama_settings_manager.update_connection_status(result.status, result.message)
        self._refresh_ollama_section()
        self.ctx.signals.settings_updated.emit()

    def _on_ollama_test_error(self, err: str) -> None:
        first_line = err.splitlines()[0] if err else "Ollama connection check failed"
        self.ctx.ollama_settings_manager.update_connection_status("error", first_line)
        self._refresh_ollama_section()
        self.ctx.signals.settings_updated.emit()

    def _browse_storage(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose External Storage Folder", str(self.ctx.config.storage_root))
        if folder:
            self.ctx.config_manager.set_storage_root(Path(folder))
            self.storage_edit.setText(str(self.ctx.config.storage_root))
            QMessageBox.information(
                self,
                "Storage Path Updated",
                "Storage directory updated. Restart the application to bind a new SQLite database at that location.",
            )

    def _open_storage_dir(self) -> None:
        path = self.ctx.config.storage_root
        if os.name == "nt" and path.exists():
            os.startfile(str(path))  # type: ignore[attr-defined]

    def _save(self) -> None:
        cfg = self.ctx.config
        cfg.default_device = self.device_combo.currentText()
        cfg.max_ram_usage_mb = int(self.ram_limit_spin.value())
        cfg.thumbnail_max_px = int(self.thumb_px_spin.value())
        cfg.unload_model_after_job = self.unload_chk.isChecked()
        self.ctx.config_manager.save()
        self.ctx.signals.settings_updated.emit()
        QMessageBox.information(self, "Settings Saved", "Global settings saved.")

    def _run_integrity(self) -> None:
        ok, msg = self.ctx.db.integrity_check()
        if ok:
            QMessageBox.information(self, "SQLite Integrity Check", f"Database status: {msg}")
        else:
            QMessageBox.warning(self, "SQLite Integrity Check", f"Issue detected: {msg}")

    def _create_backup(self) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = self.ctx.config.backups_dir / f"auto_annotations_backup_{stamp}.sqlite3"
        self.ctx.db.backup_to(target)
        QMessageBox.information(self, "Backup Created", f"Database backup saved to:\n{target}")

    def _restore_backup(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select SQLite Backup File",
            str(self.ctx.config.backups_dir),
            "SQLite Databases (*.sqlite3 *.db)",
        )
        if not path:
            return
        ans = QMessageBox.question(
            self,
            "Confirm Database Restore",
            "Restore database from the selected backup?\nA safety snapshot of the current database will be created first.",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            safety = self.ctx.config.backups_dir / f"pre_restore_{datetime.now().strftime('%Y%m%d_%H%M%S')}.sqlite3"
            self.ctx.db.backup_to(safety)
            self.ctx.db.restore_from(Path(path))
            self.ctx.signals.projects_updated.emit()
            QMessageBox.information(self, "Database Restored", "Database restored successfully.")
        except Exception as exc:
            QMessageBox.critical(self, "Restore Failed", str(exc))

    def _refresh_logs(self) -> None:
        handler = get_memory_log_handler()
        if handler is not None:
            self.log_text.setPlainText("\n".join(handler.recent_lines()))
            self.log_text.verticalScrollBar().setValue(self.log_text.verticalScrollBar().maximum())
