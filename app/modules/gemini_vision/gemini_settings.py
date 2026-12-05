"""Secure Google Gemini API configuration and gemini-api-key.txt / Credential Manager integration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

from app.core.config import get_install_dir
from app.core.exceptions import ConfigurationError
from app.database.models import utc_now_iso
from app.database.repositories.project_repo import SettingsRepository
from app.modules.gpt_vision.gpt_settings import (
    KeyringBackendProtocol,
    mask_api_key,
    read_api_key_file,
    sanitize_secrets,
)

DEFAULT_GEMINI_MODEL_ID = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_KEY_FILENAME = "gemini-api-key.txt"
GEMINI_SUGGESTED_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
)


def build_gemini_model_choices(selected_model: str | None = None) -> list[str]:
    """Return ordered unique Gemini Vision model IDs starting with `selected_model` if provided."""
    cleaned = (selected_model or "").strip()
    candidates = ([cleaned] if cleaned else []) + list(GEMINI_SUGGESTED_MODELS)
    return list(dict.fromkeys(candidates))
GEMINI_SETTINGS_KEY = "gemini_vision"
GEMINI_KEYRING_SERVICE = "AUTO-ANNOTATIONS-Gemini"
GEMINI_KEYRING_USERNAME = "gemini_api_key"


def resolve_default_gemini_key_file() -> Path:
    """Return default gemini-api-key.txt location next to application root."""
    candidate = get_install_dir() / DEFAULT_GEMINI_KEY_FILENAME
    if candidate.exists():
        return candidate
    cwd_candidate = Path.cwd() / DEFAULT_GEMINI_KEY_FILENAME
    if cwd_candidate.exists():
        return cwd_candidate
    return candidate


@dataclass(slots=True)
class GeminiSettings:
    """Non-secret Gemini Vision provider settings stored in SQLite."""

    model_id: str = DEFAULT_GEMINI_MODEL_ID
    request_timeout_sec: float = 60.0
    retry_count: int = 2
    custom_instructions: str = ""
    last_connection_status: str = "untested"
    last_connection_message: str = ""
    last_connection_checked_at: str = ""

    def validated(self) -> GeminiSettings:
        model = (self.model_id or DEFAULT_GEMINI_MODEL_ID).strip() or DEFAULT_GEMINI_MODEL_ID
        timeout = max(5.0, min(float(self.request_timeout_sec), 600.0))
        retries = max(0, min(int(self.retry_count), 6))
        status = (self.last_connection_status or "untested").strip().lower()
        if status not in {"untested", "connected", "error", "no_key"}:
            status = "untested"
        return GeminiSettings(
            model_id=model,
            request_timeout_sec=timeout,
            retry_count=retries,
            custom_instructions=(self.custom_instructions or "").strip(),
            last_connection_status=status,
            last_connection_message=sanitize_secrets(self.last_connection_message or ""),
            last_connection_checked_at=self.last_connection_checked_at or "",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.validated())

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> GeminiSettings:
        if not isinstance(raw, dict):
            return cls()
        return cls(
            model_id=str(raw.get("model_id", DEFAULT_GEMINI_MODEL_ID)),
            request_timeout_sec=float(raw.get("request_timeout_sec", 60.0)),
            retry_count=int(raw.get("retry_count", 2)),
            custom_instructions=str(raw.get("custom_instructions", "")),
            last_connection_status=str(raw.get("last_connection_status", "untested")),
            last_connection_message=str(raw.get("last_connection_message", "")),
            last_connection_checked_at=str(raw.get("last_connection_checked_at", "")),
        ).validated()


class GeminiSettingsManager:
    """Coordinates SQLite non-secret Gemini settings, gemini-api-key.txt, and OS Credential Manager."""

    def __init__(
        self,
        settings_repo: SettingsRepository,
        keyring_backend: KeyringBackendProtocol | None = None,
        service_name: str = GEMINI_KEYRING_SERVICE,
        username: str = GEMINI_KEYRING_USERNAME,
        api_key_file: Path | None = None,
    ) -> None:
        self.settings_repo = settings_repo
        self._keyring: KeyringBackendProtocol = keyring_backend or keyring
        self.service_name = service_name
        self.username = username
        self.api_key_file: Path | None = api_key_file

    def load(self) -> GeminiSettings:
        return GeminiSettings.from_dict(self.settings_repo.get(GEMINI_SETTINGS_KEY, {}))

    def save(self, settings: GeminiSettings) -> GeminiSettings:
        cleaned = settings.validated()
        self.settings_repo.set(GEMINI_SETTINGS_KEY, cleaned.to_dict())
        return cleaned

    def save_api_key(self, api_key: str) -> None:
        cleaned = (api_key or "").strip()
        if not cleaned:
            raise ConfigurationError("Gemini API key cannot be empty.")
        if any(ch in cleaned for ch in ("\r", "\n")):
            raise ConfigurationError("Gemini API key cannot contain newline characters.")
        try:
            self._keyring.set_password(self.service_name, self.username, cleaned)
        except KeyringError as exc:
            raise ConfigurationError(
                f"Failed to store Gemini API key: {sanitize_secrets(str(exc), (cleaned,))}"
            ) from exc

    def get_api_key_with_source(self) -> tuple[str | None, str]:
        file_key = read_api_key_file(self.api_key_file)
        if file_key:
            return file_key, "file"
        try:
            secret = self._keyring.get_password(self.service_name, self.username)
        except KeyringError:
            return None, "none"
        if secret is None:
            return None, "none"
        cleaned = secret.strip()
        return (cleaned, "keyring") if cleaned else (None, "none")

    def get_api_key(self) -> str | None:
        return self.get_api_key_with_source()[0]

    def has_api_key(self) -> bool:
        return self.get_api_key() is not None

    def key_source_summary(self) -> str:
        key, src = self.get_api_key_with_source()
        if not key:
            return "No Gemini API key configured (checked gemini-api-key.txt and Windows Credential Manager)"
        masked = mask_api_key(key)
        if src == "file":
            fname = self.api_key_file.name if self.api_key_file else DEFAULT_GEMINI_KEY_FILENAME
            return f"Loaded securely from {fname} ({masked})"
        return f"Saved securely in Windows Credential Manager ({masked})"

    def remove_api_key(self) -> bool:
        removed = False
        try:
            self._keyring.delete_password(self.service_name, self.username)
            removed = True
        except PasswordDeleteError:
            removed = False
        except KeyringError as exc:
            raise ConfigurationError(f"Failed to remove Gemini API key: {sanitize_secrets(str(exc))}") from exc

        cur = self.load()
        cur.last_connection_status = "no_key"
        cur.last_connection_message = "Stored Gemini API key removed."
        cur.last_connection_checked_at = utc_now_iso()
        self.save(cur)
        return removed

    def update_connection_status(self, status: str, message: str = "") -> GeminiSettings:
        cur = self.load()
        cur.last_connection_status = status
        cur.last_connection_message = sanitize_secrets(message)
        cur.last_connection_checked_at = utc_now_iso()
        return self.save(cur)
