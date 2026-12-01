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
from app.modules.gemini_vision.gemini_api_client import GeminiApiClient
from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID, GeminiSettings
from app.modules.gpt_vision.gpt_api_client import ConnectionTestResult, GptApiClient
from app.modules.gpt_vision.gpt_settings import (
    DEFAULT_GPT_MODEL_ID,
    GptSettings,
    mask_api_key,
    sanitize_secrets,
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
            "Configure external storage directory, OpenAI GPT Vision credentials, hardware limits, backups, and logs.",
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

        # OpenAI / GPT Vision API Configuration Card
        gpt_card = QFrame()
        gpt_card.setObjectName("Card")
        gpt_layout = QVBoxLayout(gpt_card)
        gpt_layout.setContentsMargins(16, 14, 16, 14)
        gpt_layout.setSpacing(10)

        gpt_title = QLabel("OpenAI / GPT Vision API Configuration")
        gpt_title.setObjectName("SectionTitle")
        gpt_layout.addWidget(gpt_title)

        gpt_form = QFormLayout()
        gpt_form.setSpacing(9)

        key_row = QHBoxLayout()
        self.gpt_api_key_edit = QLineEdit()
        self.gpt_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.gpt_api_key_edit.setPlaceholderText("Enter OpenAI API key (stored in Windows Credential Manager)")
        self.gpt_show_key_btn = QPushButton("Show")
        self.gpt_show_key_btn.setCheckable(True)
        self.gpt_show_key_btn.toggled.connect(self._toggle_api_key_visibility)
        self.gpt_save_key_btn = QPushButton("Save API Key")
        self.gpt_save_key_btn.setObjectName("PrimaryButton")
        self.gpt_save_key_btn.clicked.connect(lambda: self.save_gpt_api_key(show_dialog=True))
        self.gpt_remove_key_btn = QPushButton("Remove Credentials")
        self.gpt_remove_key_btn.setObjectName("DangerButton")
        self.gpt_remove_key_btn.clicked.connect(lambda: self.remove_gpt_credentials(show_dialog=True))
        key_row.addWidget(self.gpt_api_key_edit, stretch=1)
        key_row.addWidget(self.gpt_show_key_btn)
        key_row.addWidget(self.gpt_save_key_btn)
        key_row.addWidget(self.gpt_remove_key_btn)

        self.gpt_key_status_lbl = QLabel("Key Store Status: Checking...")
        self.gpt_key_status_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px;")

        model_row = QHBoxLayout()
        self.gpt_model_id_edit = QLineEdit()
        self.gpt_model_id_edit.setPlaceholderText(DEFAULT_GPT_MODEL_ID)
        self.gpt_save_model_btn = QPushButton("Save Model ID")
        self.gpt_save_model_btn.setObjectName("SuccessButton")
        self.gpt_save_model_btn.clicked.connect(lambda: self.save_gpt_model_settings(show_dialog=True))
        self.gpt_test_conn_btn = QPushButton("Test API Connection")
        self.gpt_test_conn_btn.setObjectName("PrimaryButton")
        self.gpt_test_conn_btn.clicked.connect(self.test_gpt_connection)
        model_row.addWidget(self.gpt_model_id_edit, stretch=1)
        model_row.addWidget(self.gpt_save_model_btn)
        model_row.addWidget(self.gpt_test_conn_btn)

        self.gpt_active_model_lbl = QLabel(f"Selected GPT Model: {DEFAULT_GPT_MODEL_ID}")
        self.gpt_conn_status_lbl = QLabel("Connection Status: Untested")
        self.gpt_usage_summary_lbl = QLabel("API Token Usage: 0 requests | 0 total tokens")
        self.gpt_usage_summary_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px;")

        gpt_form.addRow("OpenAI API Key", key_row)
        gpt_form.addRow("Credential Store", self.gpt_key_status_lbl)
        gpt_form.addRow("GPT Model ID", model_row)
        gpt_form.addRow("Active Model", self.gpt_active_model_lbl)
        gpt_form.addRow("Connection Status", self.gpt_conn_status_lbl)
        gpt_form.addRow("Tracked API Usage", self.gpt_usage_summary_lbl)
        gpt_layout.addLayout(gpt_form)
        self.gpt_card = gpt_card
        root.addWidget(gpt_card)

        # Google Gemini Vision API Configuration Card
        gemini_card = QFrame()
        gemini_card.setObjectName("Card")
        gemini_layout = QVBoxLayout(gemini_card)
        gemini_layout.setContentsMargins(16, 14, 16, 14)
        gemini_layout.setSpacing(10)

        gemini_title = QLabel("Google Gemini Vision API Configuration")
        gemini_title.setObjectName("SectionTitle")
        gemini_layout.addWidget(gemini_title)

        gem_form = QFormLayout()
        gem_form.setSpacing(9)

        gkey_row = QHBoxLayout()
        self.gemini_api_key_edit = QLineEdit()
        self.gemini_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.gemini_api_key_edit.setPlaceholderText("Enter Google Gemini API key (or place gemini-api-key.txt in app root)")
        self.gemini_show_key_btn = QPushButton("Show")
        self.gemini_show_key_btn.setCheckable(True)
        self.gemini_show_key_btn.toggled.connect(self._toggle_gemini_key_visibility)
        self.gemini_save_key_btn = QPushButton("Save Gemini Key")
        self.gemini_save_key_btn.setObjectName("PrimaryButton")
        self.gemini_save_key_btn.clicked.connect(lambda: self.save_gemini_api_key(show_dialog=True))
        self.gemini_remove_key_btn = QPushButton("Remove Gemini Key")
        self.gemini_remove_key_btn.setObjectName("DangerButton")
        self.gemini_remove_key_btn.clicked.connect(lambda: self.remove_gemini_credentials(show_dialog=True))
        gkey_row.addWidget(self.gemini_api_key_edit, stretch=1)
        gkey_row.addWidget(self.gemini_show_key_btn)
        gkey_row.addWidget(self.gemini_save_key_btn)
        gkey_row.addWidget(self.gemini_remove_key_btn)

        self.gemini_key_status_lbl = QLabel("Key Store Status: Checking...")
        self.gemini_key_status_lbl.setStyleSheet(f"color: {COLORS['text_secondary']}; font-size: 12px;")

        gmodel_row = QHBoxLayout()
        self.gemini_model_id_edit = QLineEdit()
        self.gemini_model_id_edit.setPlaceholderText(DEFAULT_GEMINI_MODEL_ID)
        self.gemini_save_model_btn = QPushButton("Save Model ID")
        self.gemini_save_model_btn.setObjectName("SuccessButton")
        self.gemini_save_model_btn.clicked.connect(lambda: self.save_gemini_model_settings(show_dialog=True))
        self.gemini_test_conn_btn = QPushButton("Test Gemini API")
        self.gemini_test_conn_btn.setObjectName("PrimaryButton")
        self.gemini_test_conn_btn.clicked.connect(self.test_gemini_connection)
        gmodel_row.addWidget(self.gemini_model_id_edit, stretch=1)
        gmodel_row.addWidget(self.gemini_save_model_btn)
        gmodel_row.addWidget(self.gemini_test_conn_btn)

        self.gemini_active_model_lbl = QLabel(f"Selected Gemini Model: {DEFAULT_GEMINI_MODEL_ID}")
        self.gemini_conn_status_lbl = QLabel("Connection Status: Untested")

        gem_form.addRow("Gemini API Key", gkey_row)
        gem_form.addRow("Credential Store", self.gemini_key_status_lbl)
        gem_form.addRow("Gemini Model ID", gmodel_row)
        gem_form.addRow("Active Model", self.gemini_active_model_lbl)
        gem_form.addRow("Connection Status", self.gemini_conn_status_lbl)
        gemini_layout.addLayout(gem_form)
        self.gemini_card = gemini_card
        root.addWidget(gemini_card)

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
        self._refresh_gpt_section()
        self._refresh_gemini_section()
        self._refresh_logs()

    def focus_section(self, section: str) -> None:
        if section == "providers":
            self._scroll.ensureWidgetVisible(self.gpt_card, 0, 20)
        else:
            self._scroll.verticalScrollBar().setValue(0)

    def _toggle_gemini_key_visibility(self, checked: bool) -> None:
        self.gemini_api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password)
        self.gemini_show_key_btn.setText("Hide" if checked else "Show")

    def _refresh_gemini_section(self) -> None:
        gem_cfg = self.ctx.gemini_settings_manager.load()
        self.gemini_model_id_edit.setText(gem_cfg.model_id)
        self.gemini_active_model_lbl.setText(f"Selected Gemini Model: {gem_cfg.model_id}")

        stored_key = self.ctx.gemini_settings_manager.get_api_key()
        self.gemini_key_status_lbl.setText(self.ctx.gemini_settings_manager.key_source_summary())
        if stored_key:
            self.gemini_key_status_lbl.setStyleSheet(f"color: {COLORS['emerald']}; font-weight: 600;")
        else:
            self.gemini_key_status_lbl.setStyleSheet(f"color: {COLORS['accent']};")

        st = gem_cfg.last_connection_status
        msg = gem_cfg.last_connection_message
        if not stored_key and st != "connected":
            st = "no_key"
        color = {"connected": COLORS["emerald"], "error": COLORS["rose"], "no_key": COLORS["accent"]}.get(
            st, COLORS["text_secondary"]
        )
        status_text = f"Status: {st.upper()}"
        if msg:
            status_text += f" — {sanitize_secrets(msg)}"
        self.gemini_conn_status_lbl.setText(status_text)
        self.gemini_conn_status_lbl.setStyleSheet(f"color: {color}; font-weight: 600;")

    def save_gemini_api_key(self, show_dialog: bool = False) -> bool:
        raw_key = self.gemini_api_key_edit.text().strip()
        try:
            self.ctx.gemini_settings_manager.save_api_key(raw_key)
            self.gemini_api_key_edit.clear()
            self.ctx.gemini_settings_manager.update_connection_status("untested", "Gemini key saved; test connection to verify.")
            self._refresh_gemini_section()
            self.ctx.signals.settings_updated.emit()
            if show_dialog:
                QMessageBox.information(self, "Gemini Key Saved", "Google Gemini API key saved securely.")
            return True
        except AutoAnnotationsError as exc:
            if show_dialog:
                QMessageBox.warning(self, "Invalid Gemini Key", sanitize_secrets(str(exc), (raw_key,)))
            return False

    def save_gemini_model_settings(self, show_dialog: bool = False) -> GeminiSettings:
        current = self.ctx.gemini_settings_manager.load()
        current.model_id = self.gemini_model_id_edit.text().strip() or DEFAULT_GEMINI_MODEL_ID
        saved = self.ctx.gemini_settings_manager.save(current)
        self.ctx.model_registry.register_gemini_vision_provider(model_id=saved.model_id)
        self._refresh_gemini_section()
        self.ctx.signals.models_updated.emit()
        self.ctx.signals.settings_updated.emit()
        if show_dialog:
            QMessageBox.information(self, "Gemini Model Saved", f"Configured Gemini Vision model: {saved.model_id}")
        return saved

    def remove_gemini_credentials(self, show_dialog: bool = False) -> None:
        self.ctx.gemini_settings_manager.remove_api_key()
        self.gemini_api_key_edit.clear()
        self._refresh_gemini_section()
        self.ctx.signals.settings_updated.emit()
        if show_dialog:
            QMessageBox.information(self, "Gemini Key Removed", "Stored Gemini credentials removed.")

    def test_gemini_connection(self) -> None:
        self.save_gemini_model_settings(show_dialog=False)
        cfg = self.ctx.gemini_settings_manager.load()
        api_key = self.ctx.gemini_settings_manager.get_api_key()
        self.gemini_test_conn_btn.setEnabled(False)
        self.gemini_conn_status_lbl.setText(f"Testing Google Gemini API ({cfg.model_id})...")
        self.gemini_conn_status_lbl.setStyleSheet(f"color: {COLORS['cyan']};")

        def _check() -> ConnectionTestResult:
            return GeminiApiClient().test_connection(api_key=api_key, model_id=cfg.model_id)

        worker = FunctionWorker(_check)
        worker.signals.result.connect(self._on_gemini_test_result)
        worker.signals.error.connect(self._on_gemini_test_error)
        worker.signals.finished.connect(lambda: self.gemini_test_conn_btn.setEnabled(True))
        self.ctx.thread_pool.start(worker)

    def _on_gemini_test_result(self, result: ConnectionTestResult) -> None:
        self.ctx.gemini_settings_manager.update_connection_status(result.status, result.message)
        self._refresh_gemini_section()
        self.ctx.signals.settings_updated.emit()

    def _on_gemini_test_error(self, err: str) -> None:
        safe = sanitize_secrets(err.splitlines()[0] if err else "Gemini check failed")
        self.ctx.gemini_settings_manager.update_connection_status("error", safe)
        self._refresh_gemini_section()
        self.ctx.signals.settings_updated.emit()

    def _toggle_api_key_visibility(self, checked: bool) -> None:
        self.gpt_api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password)
        self.gpt_show_key_btn.setText("Hide" if checked else "Show")

    def _refresh_gpt_section(self) -> None:
        gpt_cfg = self.ctx.gpt_settings_manager.load()
        self.gpt_model_id_edit.setText(gpt_cfg.model_id)
        self.gpt_active_model_lbl.setText(f"Selected GPT Model: {gpt_cfg.model_id} (detail={gpt_cfg.detail_level})")

        stored_key = self.ctx.gpt_settings_manager.get_api_key()
        if stored_key:
            self.gpt_key_status_lbl.setText(self.ctx.gpt_settings_manager.key_source_summary())
            self.gpt_key_status_lbl.setStyleSheet(f"color: {COLORS['emerald']}; font-weight: 600;")
        else:
            self.gpt_key_status_lbl.setText(self.ctx.gpt_settings_manager.key_source_summary())
            self.gpt_key_status_lbl.setStyleSheet(f"color: {COLORS['accent']};")

        st = gpt_cfg.last_connection_status
        msg = gpt_cfg.last_connection_message
        if not stored_key and st != "connected":
            st = "no_key"
        color = {
            "connected": COLORS["emerald"],
            "error": COLORS["rose"],
            "no_key": COLORS["accent"],
        }.get(st, COLORS["text_secondary"])
        status_text = f"Status: {st.upper()}"
        if msg:
            status_text += f" — {sanitize_secrets(msg)}"
        self.gpt_conn_status_lbl.setText(status_text)
        self.gpt_conn_status_lbl.setStyleSheet(f"color: {color}; font-weight: 600;")

        totals = self.ctx.gpt_cost_tracker.get_overall_totals()
        self.gpt_usage_summary_lbl.setText(
            f"Requests: {totals['requests']} (ok={totals['succeeded_requests']}, err={totals['failed_requests']}) | "
            f"Input Tokens: {totals['input_tokens']} | Output Tokens: {totals['output_tokens']} | "
            f"Total Tokens: {totals['total_tokens']}"
        )

    def save_gpt_api_key(self, show_dialog: bool = False) -> bool:
        raw_key = self.gpt_api_key_edit.text().strip()
        try:
            self.ctx.gpt_settings_manager.save_api_key(raw_key)
            self.gpt_api_key_edit.clear()
            self.ctx.gpt_settings_manager.update_connection_status("untested", "API key saved; test connection to verify.")
            self._refresh_gpt_section()
            self.ctx.signals.settings_updated.emit()
            if show_dialog:
                QMessageBox.information(self, "API Key Saved", "OpenAI API key saved securely to Windows Credential Manager.")
            return True
        except AutoAnnotationsError as exc:
            if show_dialog:
                QMessageBox.warning(self, "Invalid API Key", sanitize_secrets(str(exc), (raw_key,)))
            return False

    def save_gpt_model_settings(self, show_dialog: bool = False) -> GptSettings:
        current = self.ctx.gpt_settings_manager.load()
        current.model_id = self.gpt_model_id_edit.text().strip() or DEFAULT_GPT_MODEL_ID
        saved = self.ctx.gpt_settings_manager.save(current)
        # Keep registered GPT Vision provider synchronized with active model ID
        self.ctx.model_registry.register_gpt_vision_provider(model_id=saved.model_id)
        self._refresh_gpt_section()
        self.ctx.signals.models_updated.emit()
        self.ctx.signals.settings_updated.emit()
        if show_dialog:
            QMessageBox.information(self, "GPT Model Saved", f"Configured GPT Vision model: {saved.model_id}")
        return saved

    def remove_gpt_credentials(self, show_dialog: bool = False) -> None:
        self.ctx.gpt_settings_manager.remove_api_key()
        self.gpt_api_key_edit.clear()
        self._refresh_gpt_section()
        self.ctx.signals.settings_updated.emit()
        if show_dialog:
            QMessageBox.information(self, "Credentials Removed", "Stored OpenAI API credentials removed from Credential Manager.")

    def test_gpt_connection(self) -> None:
        self.save_gpt_model_settings(show_dialog=False)
        cfg = self.ctx.gpt_settings_manager.load()
        api_key = self.ctx.gpt_settings_manager.get_api_key()
        self.gpt_test_conn_btn.setEnabled(False)
        self.gpt_conn_status_lbl.setText(f"Testing connection to OpenAI Responses API ({cfg.model_id})...")
        self.gpt_conn_status_lbl.setStyleSheet(f"color: {COLORS['cyan']};")

        def _check() -> ConnectionTestResult:
            return GptApiClient().test_connection(api_key=api_key, model_id=cfg.model_id, timeout_sec=min(cfg.request_timeout_sec, 25.0))

        worker = FunctionWorker(_check)
        worker.signals.result.connect(self._on_connection_test_result)
        worker.signals.error.connect(self._on_connection_test_error)
        worker.signals.finished.connect(lambda: self.gpt_test_conn_btn.setEnabled(True))
        self.ctx.thread_pool.start(worker)

    def _on_connection_test_result(self, result: ConnectionTestResult) -> None:
        self.ctx.gpt_settings_manager.update_connection_status(result.status, result.message)
        self._refresh_gpt_section()
        self.ctx.signals.settings_updated.emit()

    def _on_connection_test_error(self, err: str) -> None:
        safe = sanitize_secrets(err.splitlines()[0] if err else "Connection check failed")
        self.ctx.gpt_settings_manager.update_connection_status("error", safe)
        self._refresh_gpt_section()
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
