"""BaseModelAdapter implementation for Google Gemini Vision object detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.core.annotation_types import ProviderType, TaskType
from app.modules.gemini_vision.gemini_api_client import GeminiApiClient
from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID, GeminiSettings
from app.modules.gpt_vision.gpt_api_client import TokenUsageSummary
from app.modules.gpt_vision.gpt_prediction_schema import convert_and_validate_predictions
from app.modules.model_adapters.base import (
    AdapterType,
    BaseModelAdapter,
    ModelCapabilities,
    RawPrediction,
)
from app.workers.base_worker import CancellationToken


class GeminiVisionAdapter(BaseModelAdapter):
    """Object detection adapter powered by the Google Gemini API (`google-genai`)."""

    adapter_type = AdapterType.GEMINI_VISION

    def __init__(
        self,
        weights_path: Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(weights_path=weights_path or Path(f"api://gemini/{DEFAULT_GEMINI_MODEL_ID}"), config=config)
        self._client: GeminiApiClient | None = None
        self.last_usage: TokenUsageSummary | None = None
        self.last_error: str | None = None

    def _resolve_settings(self) -> GeminiSettings:
        mgr = self.config.get("settings_manager")
        base = mgr.load() if mgr is not None else GeminiSettings()
        return GeminiSettings.from_dict(
            {
                "model_id": self.config.get("model_id", base.model_id),
                "request_timeout_sec": self.config.get("request_timeout_sec", base.request_timeout_sec),
                "retry_count": self.config.get("retry_count", base.retry_count),
                "custom_instructions": self.config.get("custom_instructions", base.custom_instructions),
            }
        )

    def _resolve_api_key(self) -> str | None:
        explicit = self.config.get("api_key")
        if explicit:
            return str(explicit).strip() or None
        mgr = self.config.get("settings_manager")
        return mgr.get_api_key() if mgr is not None else None

    def load(self) -> None:
        self._client = self.config.get("api_client") or GeminiApiClient()
        self._loaded = True

    def capabilities(self) -> ModelCapabilities:
        raw_classes = list(self.config.get("class_names") or [])
        return ModelCapabilities(
            supported_tasks=[TaskType.DETECTION],
            class_names={i: str(n) for i, n in enumerate(raw_classes)},
            supports_prompts=True,
            supports_batch=True,
            input_size=None,
            framework="google-genai",
            device="api",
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
        model_id = str(kwargs.get("model_id") or cfg.model_id or DEFAULT_GEMINI_MODEL_ID)
        class_names = list(kwargs.get("class_names") or self.config.get("class_names") or [])
        token: CancellationToken | None = kwargs.get("token")

        h, w = image.shape[:2]
        try:
            parsed, usage = self._client.analyze_image(
                api_key=self._resolve_api_key(),
                image_bgr=image,
                class_names=class_names,
                model_id=model_id,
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
            model_source=f"gemini:{model_id}",
            min_confidence=float(conf),
        )
        for pred in validated.predictions:
            pred.provider_type = ProviderType.GEMINI.value
        return validated.predictions

    def unload(self) -> None:
        self._client = None
        self._loaded = False
        self.last_usage = None
        self.last_error = None
