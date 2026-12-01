"""BaseModelAdapter implementation for OpenAI GPT Vision object detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.core.annotation_types import TaskType
from app.core.exceptions import InferenceError
from app.modules.gpt_vision.gpt_api_client import GptApiClient, TokenUsageSummary
from app.modules.gpt_vision.gpt_prediction_schema import (
    GptValidatedResult,
    convert_and_validate_predictions,
)
from app.modules.gpt_vision.gpt_settings import DEFAULT_GPT_MODEL_ID, GptSettings
from app.modules.model_adapters.base import (
    AdapterType,
    BaseModelAdapter,
    ModelCapabilities,
    RawPrediction,
)
from app.workers.base_worker import CancellationToken


class GptVisionAdapter(BaseModelAdapter):
    """Object detection adapter powered by the OpenAI Responses API."""

    adapter_type = AdapterType.GPT_VISION

    def __init__(
        self,
        weights_path: Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(weights_path=weights_path or Path(f"api://openai/{DEFAULT_GPT_MODEL_ID}"), config=config)
        self._client: GptApiClient | None = None
        self.last_usage: TokenUsageSummary | None = None
        self.last_validation: GptValidatedResult | None = None
        self.last_error: str | None = None
        self.last_batch_usage: list[TokenUsageSummary] = []

    def _resolve_gpt_settings(self) -> GptSettings:
        settings_mgr = self.config.get("settings_manager")
        base = settings_mgr.load() if settings_mgr is not None else GptSettings()
        merged = {
            "model_id": self.config.get("model_id", base.model_id),
            "detail_level": self.config.get("detail_level", base.detail_level),
            "max_images_per_batch": self.config.get("max_images_per_batch", base.max_images_per_batch),
            "request_timeout_sec": self.config.get("request_timeout_sec", base.request_timeout_sec),
            "retry_count": self.config.get("retry_count", base.retry_count),
            "custom_instructions": self.config.get("custom_instructions", base.custom_instructions),
            "last_connection_status": base.last_connection_status,
            "last_connection_message": base.last_connection_message,
            "last_connection_checked_at": base.last_connection_checked_at,
        }
        return GptSettings.from_dict(merged)

    def _resolve_api_key(self) -> str | None:
        explicit = self.config.get("api_key")
        if explicit:
            return str(explicit).strip() or None
        settings_mgr = self.config.get("settings_manager")
        if settings_mgr is not None:
            return settings_mgr.get_api_key()
        return None

    def load(self) -> None:
        injected = self.config.get("api_client")
        self._client = injected if injected is not None else GptApiClient()
        self._loaded = True

    def capabilities(self) -> ModelCapabilities:
        raw_classes = list(self.config.get("class_names") or [])
        class_map = {idx: str(name) for idx, name in enumerate(raw_classes)}
        return ModelCapabilities(
            supported_tasks=[TaskType.DETECTION],
            class_names=class_map,
            supports_prompts=True,
            supports_batch=True,
            input_size=None,
            framework="openai-responses",
            device="api",
        )

    def consume_last_usage(self) -> tuple[TokenUsageSummary | None, str | None]:
        """Return and clear the most recent single-image token telemetry and error state."""
        usage = self.last_usage
        err = self.last_error
        self.last_usage = None
        self.last_error = None
        return usage, err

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
        self.last_validation = None
        self.last_error = None

        gpt_cfg = self._resolve_gpt_settings()
        model_id = str(kwargs.get("model_id") or gpt_cfg.model_id or DEFAULT_GPT_MODEL_ID)
        detail = str(kwargs.get("detail_level") or gpt_cfg.detail_level)
        timeout_sec = float(kwargs.get("request_timeout_sec") or gpt_cfg.request_timeout_sec)
        retry_count = int(kwargs.get("retry_count") if kwargs.get("retry_count") is not None else gpt_cfg.retry_count)
        custom_instructions = str(
            kwargs.get("custom_instructions")
            if kwargs.get("custom_instructions") is not None
            else gpt_cfg.custom_instructions
        )
        class_names = list(kwargs.get("class_names") or self.config.get("class_names") or [])
        token: CancellationToken | None = kwargs.get("token")
        api_key = self._resolve_api_key()

        h, w = image.shape[:2]
        try:
            output = self._client.analyze_image(
                api_key=api_key,
                image_bgr=image,
                class_names=class_names,
                model_id=model_id,
                detail_level=detail,
                timeout_sec=timeout_sec,
                retry_count=retry_count,
                custom_instructions=custom_instructions,
                token=token,
            )
        except Exception as exc:
            self.last_usage = TokenUsageSummary()
            self.last_error = str(exc)
            raise

        self.last_usage = output.usage
        validated = convert_and_validate_predictions(
            response=output.parsed,
            image_width=w,
            image_height=h,
            allowed_classes=class_names,
            model_source=f"gpt:{output.model_id}",
            min_confidence=float(conf),
        )
        self.last_validation = validated
        return validated.predictions

    def predict_batch(self, images: list[np.ndarray], **kwargs: Any) -> list[list[RawPrediction]]:
        """Process images sequentially honoring batch limits and cancellation checkpoints."""
        token: CancellationToken | None = kwargs.get("token")
        usage_sink: list[tuple[TokenUsageSummary | None, str | None]] | None = kwargs.get("usage_sink")
        self.last_batch_usage = []
        results: list[list[RawPrediction]] = []
        for im in images:
            if token is not None:
                token.check_point()
            try:
                preds = self.predict(im, **kwargs)
                usage, err = self.consume_last_usage()
                if usage is not None:
                    self.last_batch_usage.append(usage)
                if usage_sink is not None:
                    usage_sink.append((usage, err))
                results.append(preds)
            except InferenceError as exc:
                usage, err = self.consume_last_usage()
                if usage is not None:
                    self.last_batch_usage.append(usage)
                if usage_sink is not None:
                    usage_sink.append((usage, err or str(exc)))
                raise
        return results

    def unload(self) -> None:
        self._client = None
        self._loaded = False
        self.last_usage = None
        self.last_validation = None
        self.last_error = None
        self.last_batch_usage.clear()
