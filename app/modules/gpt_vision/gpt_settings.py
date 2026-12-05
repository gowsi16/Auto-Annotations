"""Secure GPT Vision API configuration and Windows Credential Manager integration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any, Protocol

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

from app.core.config import get_install_dir
from app.core.exceptions import ConfigurationError
from app.database.models import utc_now_iso
from app.database.repositories.project_repo import SettingsRepository

DEFAULT_API_KEY_FILENAME = "gpt-api-key.txt"
DEFAULT_GPT_MODEL_ID = "gpt-6-luna"
GPT_SETTINGS_KEY = "gpt_vision"
KEYRING_SERVICE = "AUTO-ANNOTATIONS-OpenAI"
KEYRING_USERNAME = "openai_api_key"
VALID_DETAIL_LEVELS = ("auto", "low", "high", "original")

_KEY_PATTERN = re.compile(r"(?:sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{10,}|AQ\.[A-Za-z0-9_.-]{10,})")


class KeyringBackendProtocol(Protocol):
    """Minimal credential store interface compatible with python-keyring."""

    def set_password(self, service_name: str, username: str, password: str) -> None: ...
    def get_password(self, service_name: str, username: str) -> str | None: ...
    def delete_password(self, service_name: str, username: str) -> None: ...


def mask_api_key(api_key: str | None) -> str:
    """Return a non-recoverable masked summary of an API key for UI display."""
    if not api_key:
        return "Not configured"
    cleaned = api_key.strip()
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:5]}...{cleaned[-4:]}"


def sanitize_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys and known secrets from logs, UI status messages, and exceptions."""
    if not text:
        return ""
    sanitized = _KEY_PATTERN.sub("[REDACTED_API_KEY]", text)
    for secret in extra_secrets:
        if secret and len(secret.strip()) >= 6:
            sanitized = sanitized.replace(secret.strip(), "[REDACTED_API_KEY]")
    return sanitized


@dataclass(slots=True)
class GptSettings:
    """Non-secret GPT Vision provider settings stored in SQLite settings."""

    model_id: str = DEFAULT_GPT_MODEL_ID
    detail_level: str = "auto"
    max_images_per_batch: int = 10
    request_timeout_sec: float = 60.0
    retry_count: int = 2
    custom_instructions: str = ""
    last_connection_status: str = "untested"  # untested | connected | error | no_key
    last_connection_message: str = ""
    last_connection_checked_at: str = ""

    def validated(self) -> GptSettings:
        """Return a clamped/normalized copy ensuring safe bounds."""
        model = (self.model_id or DEFAULT_GPT_MODEL_ID).strip() or DEFAULT_GPT_MODEL_ID
        detail = (self.detail_level or "auto").strip().lower()
        if detail not in VALID_DETAIL_LEVELS:
            detail = "auto"
        max_batch = max(1, min(int(self.max_images_per_batch), 100))
        timeout = max(5.0, min(float(self.request_timeout_sec), 600.0))
        retries = max(0, min(int(self.retry_count), 6))
        status = (self.last_connection_status or "untested").strip().lower()
        if status not in {"untested", "connected", "error", "no_key"}:
            status = "untested"
        return GptSettings(
            model_id=model,
            detail_level=detail,
            max_images_per_batch=max_batch,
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
    def from_dict(cls, raw: dict[str, Any] | None) -> GptSettings:
        if not isinstance(raw, dict):
            return cls()
        return cls(
            model_id=str(raw.get("model_id", DEFAULT_GPT_MODEL_ID)),
            detail_level=str(raw.get("detail_level", "auto")),
            max_images_per_batch=int(raw.get("max_images_per_batch", 10)),
            request_timeout_sec=float(raw.get("request_timeout_sec", 60.0)),
            retry_count=int(raw.get("retry_count", 2)),
            custom_instructions=str(raw.get("custom_instructions", "")),
            last_connection_status=str(raw.get("last_connection_status", "untested")),
            last_connection_message=str(raw.get("last_connection_message", "")),
            last_connection_checked_at=str(raw.get("last_connection_checked_at", "")),
        ).validated()


def resolve_default_api_key_file() -> Path:
    """Return default gpt-api-key.txt location next to application root."""
    candidate = get_install_dir() / DEFAULT_API_KEY_FILENAME
    if candidate.exists():
        return candidate
    cwd_candidate = Path.cwd() / DEFAULT_API_KEY_FILENAME
    if cwd_candidate.exists():
        return cwd_candidate
    return candidate


def read_api_key_file(path: Path | None) -> str | None:
    """Safely read an OpenAI API key from a plain text file without logging its value."""
    if path is None or not path.exists() or not path.is_file():
        return None
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return None
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" in stripped and stripped.split("=", 1)[0].strip().upper() in {"OPENAI_API_KEY", "API_KEY", "GPT_API_KEY"}:
            stripped = stripped.split("=", 1)[1].strip().strip('"').strip("'")
        else:
            stripped = stripped.strip('"').strip("'")
        if stripped:
            return stripped
    return None


class GptSettingsManager:
    """Coordinates SQLite non-secret GPT settings, gpt-api-key.txt, and OS Credential Manager secrets."""

    def __init__(
        self,
        settings_repo: SettingsRepository,
        keyring_backend: KeyringBackendProtocol | None = None,
        service_name: str = KEYRING_SERVICE,
        username: str = KEYRING_USERNAME,
        api_key_file: Path | None = None,
    ) -> None:
        self.settings_repo = settings_repo
        self._keyring: KeyringBackendProtocol = keyring_backend or keyring
        self.service_name = service_name
        self.username = username
        self.api_key_file: Path | None = api_key_file

    def load(self) -> GptSettings:
        raw = self.settings_repo.get(GPT_SETTINGS_KEY, {})
        return GptSettings.from_dict(raw)

    def save(self, settings: GptSettings) -> GptSettings:
        cleaned = settings.validated()
        self.settings_repo.set(GPT_SETTINGS_KEY, cleaned.to_dict())
        return cleaned

    def save_api_key(self, api_key: str) -> None:
        cleaned = (api_key or "").strip()
        if not cleaned:
            raise ConfigurationError("OpenAI API key cannot be empty.")
        if any(ch in cleaned for ch in ("\r", "\n")):
            raise ConfigurationError("OpenAI API key cannot contain newline characters.")
        try:
            self._keyring.set_password(self.service_name, self.username, cleaned)
        except KeyringError as exc:
            raise ConfigurationError(
                f"Failed to store OpenAI API key in OS credential store: {sanitize_secrets(str(exc), (cleaned,))}"
            ) from exc

    def get_api_key_with_source(self) -> tuple[str | None, str]:
        """Return (api_key, source) checking gpt-api-key.txt first, then OS Credential Manager."""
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
        if cleaned:
            return cleaned, "keyring"
        return None, "none"

    def get_api_key(self) -> str | None:
        key, _src = self.get_api_key_with_source()
        return key

    def key_source_summary(self) -> str:
        """Return a safe non-secret summary describing where the active API key is loaded from."""
        key, src = self.get_api_key_with_source()
        if not key:
            return "No API key configured (checked gpt-api-key.txt and Windows Credential Manager)"
        masked = mask_api_key(key)
        if src == "file":
            fname = self.api_key_file.name if self.api_key_file else DEFAULT_API_KEY_FILENAME
            return f"Loaded securely from {fname} ({masked})"
        return f"Saved securely in Windows Credential Manager ({masked})"

    def has_api_key(self) -> bool:
        return self.get_api_key() is not None

    def remove_api_key(self) -> bool:
        removed = False
        try:
            self._keyring.delete_password(self.service_name, self.username)
            removed = True
        except PasswordDeleteError:
            removed = False
        except KeyringError as exc:
            raise ConfigurationError(
                f"Failed to remove OpenAI API key from OS credential store: {sanitize_secrets(str(exc))}"
            ) from exc

        current = self.load()
        current.last_connection_status = "no_key"
        current.last_connection_message = "Stored API key removed."
        current.last_connection_checked_at = utc_now_iso()
        self.save(current)
        return removed

    def update_connection_status(self, status: str, message: str = "") -> GptSettings:
        current = self.load()
        current.last_connection_status = status
        current.last_connection_message = sanitize_secrets(message)
        current.last_connection_checked_at = utc_now_iso()
        return self.save(current)
