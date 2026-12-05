"""Local Ollama Vision runtime configuration management."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlparse

from app.core.annotation_types import utc_now_iso
from app.core.exceptions import ConfigurationError
from app.database.repositories import SettingsRepository

OLLAMA_SETTINGS_KEY = "ollama_vision"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL_ID = "qwen2.5vl:3b"
OLLAMA_SUGGESTED_MODELS: tuple[str, ...] = (
    "qwen2.5vl:3b",
    "qwen3-vl:2b",
    "qwen3-vl:4b",
)


def build_ollama_model_choices(
    selected_model: str | None = None,
    installed_models: list[str] | None = None,
) -> list[str]:
    """Return ordered unique Ollama Vision model tags starting with `selected_model`."""
    cleaned = (selected_model or "").strip()
    installed = [str(m).strip() for m in (installed_models or []) if str(m).strip()]
    candidates = ([cleaned] if cleaned else []) + installed + list(OLLAMA_SUGGESTED_MODELS)
    return list(dict.fromkeys(candidates))


def normalize_ollama_base_url(base_url: str | None) -> str:
    """Validate and normalize a local/LAN Ollama server URL."""
    raw = (base_url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    if not raw:
        return DEFAULT_OLLAMA_BASE_URL
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigurationError(
            f"Invalid Ollama base URL '{raw}'. Expected an http:// or https:// endpoint such as {DEFAULT_OLLAMA_BASE_URL}."
        )
    return raw


@dataclass(slots=True)
class OllamaSettings:
    """Non-secret configuration for local Ollama Vision inference persisted in SQLite."""

    base_url: str = DEFAULT_OLLAMA_BASE_URL
    model_id: str = DEFAULT_OLLAMA_MODEL_ID
    request_timeout_sec: float = 240.0
    max_images_per_batch: int = 1
    retry_count: int = 1
    custom_instructions: str = ""
    last_connection_status: str = "untested"
    last_connection_message: str = ""
    last_connection_checked_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["base_url"] = normalize_ollama_base_url(self.base_url)
        data["model_id"] = (self.model_id or DEFAULT_OLLAMA_MODEL_ID).strip() or DEFAULT_OLLAMA_MODEL_ID
        data["request_timeout_sec"] = max(10.0, min(float(self.request_timeout_sec), 600.0))
        data["max_images_per_batch"] = max(1, min(int(self.max_images_per_batch), 10))
        data["retry_count"] = max(0, min(int(self.retry_count), 3))
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> OllamaSettings:
        if not isinstance(raw, dict):
            return cls()
        raw_url = str(raw.get("base_url", DEFAULT_OLLAMA_BASE_URL)).strip() or DEFAULT_OLLAMA_BASE_URL
        try:
            clean_url = normalize_ollama_base_url(raw_url)
        except ConfigurationError:
            clean_url = DEFAULT_OLLAMA_BASE_URL
        return cls(
            base_url=clean_url,
            model_id=str(raw.get("model_id", DEFAULT_OLLAMA_MODEL_ID)).strip() or DEFAULT_OLLAMA_MODEL_ID,
            request_timeout_sec=max(10.0, min(float(raw.get("request_timeout_sec", 240.0)), 600.0)),
            max_images_per_batch=max(1, min(int(raw.get("max_images_per_batch", 1)), 10)),
            retry_count=max(0, min(int(raw.get("retry_count", 1)), 3)),
            custom_instructions=str(raw.get("custom_instructions", "")),
            last_connection_status=str(raw.get("last_connection_status", "untested")),
            last_connection_message=str(raw.get("last_connection_message", "")),
            last_connection_checked_at=str(raw.get("last_connection_checked_at", "")),
        )


class OllamaSettingsManager:
    """Coordinates SQLite configuration for local Ollama Vision models."""

    def __init__(self, settings_repo: SettingsRepository) -> None:
        self.settings_repo = settings_repo

    def load(self) -> OllamaSettings:
        raw = self.settings_repo.get(OLLAMA_SETTINGS_KEY, {})
        return OllamaSettings.from_dict(raw if isinstance(raw, dict) else {})

    def save(self, settings: OllamaSettings) -> OllamaSettings:
        clean = OllamaSettings.from_dict(settings.to_dict())
        self.settings_repo.set(OLLAMA_SETTINGS_KEY, clean.to_dict())
        return clean

    def update_connection_status(self, status: str, message: str = "") -> OllamaSettings:
        cur = self.load()
        cur.last_connection_status = status
        cur.last_connection_message = message.strip()
        cur.last_connection_checked_at = utc_now_iso()
        return self.save(cur)

    def status_summary(self) -> str:
        cfg = self.load()
        return f"Local Ollama at {cfg.base_url} (model={cfg.model_id}, offline)"
