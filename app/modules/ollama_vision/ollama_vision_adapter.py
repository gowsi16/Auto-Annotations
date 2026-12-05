"""BaseModelAdapter implementation for Local Ollama Vision object detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.core.annotation_types import ProviderType, TaskType
from app.modules.gpt_vision.gpt_api_client import TokenUsageSummary
from app.modules.gpt_vision.gpt_prediction_schema import convert_and_validate_predictions
from app.modules.model_adapters.base import (
    AdapterType,
    BaseModelAdapter,
    ModelCapabilities,
    RawPrediction,
)
from app.modules.ollama_vision.ollama_api_client import OllamaApiClient
from app.modules.ollama_vision.ollama_settings import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL_ID,
    OllamaSettings,
)
from app.workers.base_worker import CancellationToken


class OllamaVisionAdapter(BaseModelAdapter):
    """Object detection adapter powered by local Ollama HTTP REST API (e.g. qwen2.5vl:3b)."""

    adapter_type = AdapterType.OLLAMA_VISION

    def __init__(
        self,
        weights_path: Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(weights_path=weights_path or Path(f"api://ollama/{DEFAULT_OLLAMA_MODEL_ID}"), config=config)
        self._client: OllamaApiClient | None = None
        self.last_usage: TokenUsageSummary | None = None
        self.last_error: str | None = None

    def _resolve_settings(self) -> OllamaSettings:
        mgr = self.config.get("settings_manager")
        base = mgr.load() if mgr is not None else OllamaSettings()
        return OllamaSettings.from_dict(
            {
                "base_url": self.config.get("base_url", base.base_url),
                "model_id": self.config.get("model_id", base.model_id),
                "request_timeout_sec": self.config.get("request_timeout_sec", base.request_timeout_sec),
                "retry_count": self.config.get("retry_count", base.retry_count),
                "custom_instructions": self.config.get("custom_instructions", base.custom_instructions),
            }
        )

    def load(self) -> None:
        self._client = self.config.get("api_client") or OllamaApiClient()
        self._loaded = True

    def capabilities(self) -> ModelCapabilities:
        raw_classes = list(self.config.get("class_names") or [])
        return ModelCapabilities(
            supported_tasks=[TaskType.DETECTION],
            class_names={i: str(n) for i, n in enumerate(raw_classes)},
            supports_prompts=True,
            supports_batch=True,
            input_size=None,
            framework="ollama-http",
            device="local",
        )

    def consume_last_usage(self) -> tuple[TokenUsageSummary | None, str | None]:
        u, e = self.last_usage, self.last_error
        self.last_usage = None
        self.last_error = None
        return u, e

    def predict(
        self,
        image: np.ndarray,
        conf: float = 0.0,
        iou: float = 0.45,
        **kwargs: Any,
    ) -> list[RawPrediction]:
        if not self._loaded or self._client is None:
            self.load()
        assert self._client is not None

        self.last_usage = None
        self.last_error = None
        cfg = self._resolve_settings()
        base_url = str(kwargs.get("base_url") or cfg.base_url or DEFAULT_OLLAMA_BASE_URL)
        model_id = str(kwargs.get("model_id") or cfg.model_id or DEFAULT_OLLAMA_MODEL_ID)
        class_names = list(kwargs.get("class_names") or self.config.get("class_names") or [])
        token: CancellationToken | None = kwargs.get("token")

        h, w = image.shape[:2]
        try:
            parsed, usage = self._client.analyze_image(
                base_url=base_url,
                image_bgr=image,
                class_names=class_names,
                model_id=model_id,
                timeout_sec=cfg.request_timeout_sec,
                retry_count=cfg.retry_count,
                custom_instructions=cfg.custom_instructions,
                token=token,
            )
        except Exception as exc:
            self.last_usage = TokenUsageSummary()
            self.last_error = str(exc)
            raise

        self.last_usage = usage
        validated = convert_and_validate_predictions(
            response=parsed,
            image_width=w,
            image_height=h,
            allowed_classes=class_names,
            model_source=f"ollama:{model_id}",
            min_confidence=float(conf),
        )
        for pred in validated.predictions:
            pred.provider_type = ProviderType.OLLAMA.value
        return validated.predictions

    def unload(self) -> None:
        self._client = None
        self._loaded = False
        self.last_usage = None
        self.last_error = None
