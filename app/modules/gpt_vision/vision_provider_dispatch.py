"""Structured local Qwen vision requests and usage tracking."""

from __future__ import annotations

from typing import Any, TypeVar

import numpy as np
from pydantic import BaseModel

from app.core.exceptions import InferenceError, JobCancelledError
from app.database.models import ApiUsageRecord
from app.modules.gpt_vision.gpt_api_client import TokenUsageSummary
from app.modules.gpt_vision.gpt_settings import sanitize_secrets
from app.workers.base_worker import CancellationToken

TModel = TypeVar("TModel", bound=BaseModel)


def normalize_vision_provider(vision_provider: str | None) -> str:
    """Reject retired cloud providers at the prediction boundary."""
    provider = (vision_provider or "ollama").strip().lower()
    if provider != "ollama":
        raise InferenceError("This application uses local Qwen vision through Ollama.")
    return provider


def resolve_non_openai_target_model(
    *,
    vision_provider: str,
    model_id: str | None = None,
    gemini_settings_manager: Any | None = None,
    ollama_settings_manager: Any | None = None,
) -> tuple[str, str]:
    """Return the local model tag and its cache key."""
    normalize_vision_provider(vision_provider)

    from app.modules.ollama_vision.ollama_settings import DEFAULT_OLLAMA_MODEL_ID

    cfg = ollama_settings_manager.load() if ollama_settings_manager else None
    target = (model_id or (cfg.model_id if cfg else DEFAULT_OLLAMA_MODEL_ID)).strip()
    return f"ollama:{target}", target


def invoke_non_openai_structured(
    *,
    vision_provider: str,
    prompt_text: str,
    images_bgr: list[np.ndarray],
    schema_cls: type[TModel],
    instructions: str,
    model_id: str | None = None,
    gemini_settings_manager: Any | None = None,
    gemini_client: Any | None = None,
    ollama_settings_manager: Any | None = None,
    ollama_client: Any | None = None,
    cost_tracker: Any | None = None,
    job_id: str | None = None,
    image_id: str | None = None,
    error_prefix: str = "Vision request failed",
    token: CancellationToken | None = None,
) -> tuple[TModel, TokenUsageSummary, str]:
    """Execute one structured local multimodal call and record its usage."""
    prov = normalize_vision_provider(vision_provider)
    _, target_model = resolve_non_openai_target_model(
        vision_provider=prov,
        model_id=model_id,
        gemini_settings_manager=gemini_settings_manager,
        ollama_settings_manager=ollama_settings_manager,
    )

    from app.modules.ollama_vision.ollama_api_client import OllamaApiClient
    from app.modules.ollama_vision.ollama_settings import DEFAULT_OLLAMA_BASE_URL

    cfg = ollama_settings_manager.load() if ollama_settings_manager else None
    client = ollama_client or OllamaApiClient()
    try:
        parsed, usage = client.generate_structured(
            base_url=cfg.base_url if cfg else DEFAULT_OLLAMA_BASE_URL,
            model_id=target_model,
            prompt_text=prompt_text,
            images_bgr=images_bgr,
            schema_cls=schema_cls,
            instructions=instructions,
            timeout_sec=(cfg.request_timeout_sec if cfg else 240.0) * max(1, len(images_bgr)),
            retry_count=cfg.retry_count if cfg else 1,
            token=token,
        )

        if cost_tracker is not None:
            cost_tracker.record_usage(
                ApiUsageRecord(
                    job_id=job_id,
                    provider=prov,
                    model_name=target_model,
                    image_id=image_id,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    status="success",
                )
            )
        return parsed, usage, target_model
    except JobCancelledError:
        raise
    except Exception as exc:
        safe = sanitize_secrets(str(exc))
        if cost_tracker is not None:
            cost_tracker.record_usage(
                ApiUsageRecord(
                    job_id=job_id,
                    provider=prov,
                    model_name=target_model,
                    image_id=image_id,
                    status="error",
                    error_message=safe[:500],
                )
            )
        raise InferenceError(f"{error_prefix}: {safe}") from exc
