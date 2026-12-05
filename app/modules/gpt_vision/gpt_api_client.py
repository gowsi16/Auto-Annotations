"""Official OpenAI Responses API client wrapper for GPT Vision connection & detection."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import time
from typing import Any, Callable

import cv2
import numpy as np
from app.core.exceptions import InferenceError, JobCancelledError
from app.core.logging_config import get_logger
from app.modules.gpt_vision.gpt_prediction_schema import GptImagePredictionResponse
from app.modules.gpt_vision.gpt_prompt_builder import (
    build_detection_instructions,
    build_detection_user_prompt,
)
from app.modules.gpt_vision.gpt_settings import (
    DEFAULT_GPT_MODEL_ID,
    VALID_DETAIL_LEVELS,
    sanitize_secrets,
)
from app.workers.base_worker import CancellationToken

logger = get_logger("gpt_vision.client")


@dataclass(slots=True)
class TokenUsageSummary:
    """Token counts extracted from an OpenAI Responses API payload."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(slots=True)
class ConnectionTestResult:
    """Outcome of a non-destructive API connectivity check."""

    ok: bool
    model_id: str
    status: str  # connected | error | no_key
    message: str
    latency_ms: float = 0.0
    usage: TokenUsageSummary = field(default_factory=TokenUsageSummary)


@dataclass(slots=True)
class GptImageInferenceOutput:
    """Structured prediction payload plus API usage telemetry for one image."""

    parsed: GptImagePredictionResponse
    usage: TokenUsageSummary
    model_id: str
    response_id: str = ""


def encode_image_bgr_to_data_url(image_bgr: np.ndarray, quality: int = 92) -> str:
    """Encode an OpenCV BGR numpy array as a JPEG base64 data URL."""
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise InferenceError("Cannot send an empty or invalid image buffer to GPT Vision.")
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok or buf is None:
        raise InferenceError("Failed to JPEG-encode image for GPT Vision API.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_token_usage(response: Any) -> TokenUsageSummary:
    """Safely extract input/output/total tokens from an OpenAI Responses object."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsageSummary()
    input_t = int(getattr(usage, "input_tokens", 0) or 0)
    output_t = int(getattr(usage, "output_tokens", 0) or 0)
    total_t = int(getattr(usage, "total_tokens", 0) or (input_t + output_t))
    return TokenUsageSummary(input_tokens=input_t, output_tokens=output_t, total_tokens=total_t)


def _sleep_with_cancel(seconds: float, token: CancellationToken | None) -> None:
    if seconds <= 0:
        return
    if token is None:
        time.sleep(seconds)
        return
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        token.check_point()
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))


def _is_retryable_exception(exc: Exception) -> bool:
    from openai import APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError, RateLimitError

    if isinstance(exc, AuthenticationError):
        return False
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", 0) or 0
        return status == 429 or status >= 500
    return False


class GptApiClient:
    """Official OpenAI SDK wrapper using the Responses API (`responses.create` / `responses.parse`)."""

    def __init__(
        self,
        client_factory: Callable[[str, float], Any] | None = None,
    ) -> None:
        self._client_factory = client_factory or self._default_client_factory

    @staticmethod
    def _default_client_factory(api_key: str, timeout_sec: float) -> Any:
        from openai import OpenAI

        return OpenAI(api_key=api_key, timeout=timeout_sec, max_retries=0)

    def test_connection(
        self,
        api_key: str | None,
        model_id: str = DEFAULT_GPT_MODEL_ID,
        timeout_sec: float = 20.0,
    ) -> ConnectionTestResult:
        """Send a minimal Responses API text ping to verify credentials and model access."""
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            return ConnectionTestResult(
                ok=False,
                model_id=model_id,
                status="no_key",
                message="No OpenAI API key is saved in Windows Credential Manager.",
            )

        target_model = (model_id or DEFAULT_GPT_MODEL_ID).strip() or DEFAULT_GPT_MODEL_ID
        started = time.perf_counter()
        try:
            client = self._client_factory(cleaned_key, float(timeout_sec))
            response = client.responses.create(
                model=target_model,
                input="Reply with OK.",
                max_output_tokens=16,
                timeout=float(timeout_sec),
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            usage = extract_token_usage(response)
            resp_model = str(getattr(response, "model", None) or target_model)
            return ConnectionTestResult(
                ok=True,
                model_id=resp_model,
                status="connected",
                message=f"Connected successfully to OpenAI Responses API ({resp_model}) in {elapsed_ms:.0f} ms.",
                latency_ms=elapsed_ms,
                usage=usage,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            safe_msg = sanitize_secrets(str(exc), (cleaned_key,))
            logger.warning("GPT connection test failed for model '%s': %s", target_model, safe_msg)
            return ConnectionTestResult(
                ok=False,
                model_id=target_model,
                status="error",
                message=f"Connection failed: {safe_msg}",
                latency_ms=elapsed_ms,
            )

    def analyze_image(
        self,
        api_key: str | None,
        image_bgr: np.ndarray,
        class_names: list[str],
        model_id: str = DEFAULT_GPT_MODEL_ID,
        detail_level: str = "auto",
        timeout_sec: float = 60.0,
        retry_count: int = 2,
        custom_instructions: str = "",
        token: CancellationToken | None = None,
    ) -> GptImageInferenceOutput:
        """Analyze one BGR image via Responses API structured outputs and return parsed objects."""
        from openai import AuthenticationError

        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise InferenceError(
                "OpenAI API key is not configured. Save an API key in Settings -> OpenAI / GPT Vision."
            )

        cleaned_classes = [c.strip() for c in class_names if c and c.strip()]
        if not cleaned_classes:
            raise InferenceError(
                "No active project classes provided. Add or select project classes before running GPT Vision."
            )

        target_model = (model_id or DEFAULT_GPT_MODEL_ID).strip() or DEFAULT_GPT_MODEL_ID
        detail = (detail_level or "auto").strip().lower()
        if detail not in VALID_DETAIL_LEVELS:
            detail = "auto"

        h, w = image_bgr.shape[:2]
        data_url = encode_image_bgr_to_data_url(image_bgr)
        instructions = build_detection_instructions(cleaned_classes, custom_instructions)
        user_prompt = build_detection_user_prompt(cleaned_classes, w, h, custom_instructions)

        max_attempts = max(1, int(retry_count) + 1)
        client = self._client_factory(cleaned_key, float(timeout_sec))

        last_error: Exception | None = None
        for attempt in range(max_attempts):
            if token is not None:
                token.check_point()
            try:
                response = client.responses.parse(
                    model=target_model,
                    instructions=instructions,
                    input=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": user_prompt},
                                {
                                    "type": "input_image",
                                    "image_url": data_url,
                                    "detail": detail,
                                },
                            ],
                        }
                    ],
                    text_format=GptImagePredictionResponse,
                    timeout=float(timeout_sec),
                )
                parsed = getattr(response, "output_parsed", None)
                if parsed is None:
                    raw_text = str(getattr(response, "output_text", "") or "").strip()
                    if raw_text:
                        parsed = GptImagePredictionResponse.model_validate_json(raw_text)
                    else:
                        raise InferenceError(
                            "GPT Vision API returned an empty or refused structured response."
                        )
                usage = extract_token_usage(response)
                return GptImageInferenceOutput(
                    parsed=parsed,
                    usage=usage,
                    model_id=str(getattr(response, "model", None) or target_model),
                    response_id=str(getattr(response, "id", "") or ""),
                )
            except JobCancelledError:
                raise
            except AuthenticationError as exc:
                safe = sanitize_secrets(str(exc), (cleaned_key,))
                raise InferenceError(f"OpenAI authentication failed: {safe}") from exc
            except Exception as exc:
                last_error = exc
                safe = sanitize_secrets(str(exc), (cleaned_key,))
                can_retry = _is_retryable_exception(exc) and attempt < (max_attempts - 1)
                logger.warning(
                    "GPT Vision API error (attempt %d/%d, retry=%s): %s",
                    attempt + 1,
                    max_attempts,
                    can_retry,
                    safe,
                )
                if not can_retry:
                    raise InferenceError(
                        f"GPT Vision API request failed after {attempt + 1} attempt(s): {safe}"
                    ) from exc
                backoff = min(0.5 * (2**attempt), 5.0)
                _sleep_with_cancel(backoff, token)

        safe_final = sanitize_secrets(str(last_error) if last_error else "Unknown error", (cleaned_key,))
        raise InferenceError(f"GPT Vision API request failed: {safe_final}")
