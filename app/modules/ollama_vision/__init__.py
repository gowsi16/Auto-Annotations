"""Local Ollama Vision integration package (settings, HTTP client, and BaseModelAdapter)."""

from app.modules.ollama_vision.ollama_api_client import OllamaApiClient
from app.modules.ollama_vision.ollama_settings import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL_ID,
    OLLAMA_SETTINGS_KEY,
    OLLAMA_SUGGESTED_MODELS,
    OllamaSettings,
    OllamaSettingsManager,
    build_ollama_model_choices,
    normalize_ollama_base_url,
)

__all__ = [
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OLLAMA_MODEL_ID",
    "OLLAMA_SETTINGS_KEY",
    "OLLAMA_SUGGESTED_MODELS",
    "OllamaApiClient",
    "OllamaSettings",
    "OllamaSettingsManager",
    "build_ollama_model_choices",
    "normalize_ollama_base_url",
]
