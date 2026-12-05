"""Official Google GenAI SDK client wrapper for Gemini Vision connection & structured outputs."""

from __future__ import annotations

import time
from typing import Any, Callable, TypeVar

import cv2
import numpy as np
from pydantic import BaseModel

from app.core.exceptions import InferenceError, JobCancelledError
from app.core.logging_config import get_logger
from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID
from app.modules.gpt_vision.gpt_api_client import (
    ConnectionTestResult,
    TokenUsageSummary,
    _sleep_with_cancel,
)
from app.modules.gpt_vision.gpt_prediction_schema import GptImagePredictionResponse
from app.modules.gpt_vision.gpt_prompt_builder import (
    build_detection_instructions,
    build_detection_user_prompt,
)
from app.modules.gpt_vision.gpt_settings import sanitize_secrets
from app.workers.base_worker import CancellationToken

logger = get_logger("gemini_vision.client")
TModel = TypeVar("TModel", bound=BaseModel)


def _encode_bgr_jpeg_bytes(image_bgr: np.ndarray, quality: int = 92) -> bytes:
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise InferenceError("Cannot send an empty or invalid image buffer to Gemini Vision.")
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok or buf is None:
        raise InferenceError("Failed to JPEG-encode image for Gemini Vision API.")
    return buf.tobytes()


def _extract_gemini_usage(response: Any) -> TokenUsageSummary:
    um = getattr(response, "usage_metadata", None)
    if um is None:
        return TokenUsageSummary()
    inp = int(getattr(um, "prompt_token_count", 0) or 0)
    out = int(getattr(um, "candidates_token_count", 0) or 0)
    tot = int(getattr(um, "total_token_count", 0) or (inp + out))
    return TokenUsageSummary(input_tokens=inp, output_tokens=out, total_tokens=tot)


class GeminiApiClient:
    """Google GenAI SDK wrapper (`google.genai.Client`) for Gemini Vision."""

    def __init__(self, client_factory: Callable[[str], Any] | None = None) -> None:
        self._client_factory = client_factory or self._default_client_factory

    @staticmethod
    def _default_client_factory(api_key: str) -> Any:
        from google import genai

        cleaned = (api_key or "").strip()
        # AI Studio keys may begin with either 'AIza...' or 'AQ....'; force Developer API (vertexai=False)
        return genai.Client(vertexai=False, api_key=cleaned)

    def test_connection(
        self,
        api_key: str | None,
        model_id: str = DEFAULT_GEMINI_MODEL_ID,
    ) -> ConnectionTestResult:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            return ConnectionTestResult(
                ok=False,
                model_id=model_id,
                status="no_key",
                message="No Gemini API key found in gemini-api-key.txt or Credential Manager.",
            )

        target_model = (model_id or DEFAULT_GEMINI_MODEL_ID).strip() or DEFAULT_GEMINI_MODEL_ID
        started = time.perf_counter()
        try:
            from google.genai import types

            client = self._client_factory(cleaned_key)
            resp = client.models.generate_content(
                model=target_model,
                contents="Reply with OK.",
                config=types.GenerateContentConfig(max_output_tokens=16),
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            usage = _extract_gemini_usage(resp)
            return ConnectionTestResult(
                ok=True,
                model_id=target_model,
                status="connected",
                message=f"Connected successfully to Google Gemini ({target_model}) in {elapsed_ms:.0f} ms.",
                latency_ms=elapsed_ms,
                usage=usage,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            safe = sanitize_secrets(str(exc), (cleaned_key,))
            logger.warning("Gemini connection test failed for '%s': %s", target_model, safe)
            return ConnectionTestResult(
                ok=False,
                model_id=target_model,
                status="error",
                message=f"Connection failed: {safe}",
                latency_ms=elapsed_ms,
            )

    def generate_structured(
        self,
        api_key: str | None,
        model_id: str,
        prompt_text: str,
        images_bgr: list[np.ndarray],
        schema_cls: type[TModel],
        instructions: str = "",
        retry_count: int = 2,
        token: CancellationToken | None = None,
    ) -> tuple[TModel, TokenUsageSummary]:
        """Send text + 1..N JPEG images to Gemini and parse structured JSON matching `schema_cls`."""
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise InferenceError(
                "Gemini API key is not configured. Place your key in gemini-api-key.txt or save it in Settings."
            )

        from google.genai import types

        parts: list[Any] = [prompt_text]
        for bgr in images_bgr:
            parts.append(types.Part.from_bytes(data=_encode_bgr_jpeg_bytes(bgr), mime_type="image/jpeg"))

        cfg = types.GenerateContentConfig(
            system_instruction=instructions or None,
            response_mime_type="application/json",
            response_schema=schema_cls,
        )

        client = self._client_factory(cleaned_key)
        max_attempts = max(1, int(retry_count) + 1)
        last_exc: Exception | None = None

        for attempt in range(max_attempts):
            if token is not None:
                token.check_point()
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=parts,
                    config=cfg,
                )
                parsed = getattr(resp, "parsed", None)
                if parsed is None:
                    raw_txt = str(getattr(resp, "text", "") or "").strip()
                    if not raw_txt:
                        raise InferenceError("Gemini API returned an empty structured response.")
                    parsed = schema_cls.model_validate_json(raw_txt)
                usage = _extract_gemini_usage(resp)
                return parsed, usage
            except JobCancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                safe = sanitize_secrets(str(exc), (cleaned_key,))
                low = safe.lower()
                is_dns = (
                    "getaddrinfo failed" in low
                    or "name or service not known" in low
                    or "temporary failure in name resolution" in low
                )
                is_auth = "api_key" in low or "permission" in low or "401" in low or "403" in low
                can_retry = (not is_auth) and (not is_dns) and attempt < (max_attempts - 1)
                logger.warning("Gemini API error (attempt %d/%d, retry=%s): %s", attempt + 1, max_attempts, can_retry, safe)
                if not can_retry:
                    if is_dns:
                        raise InferenceError(
                            f"Cannot reach Google Gemini API ({safe}). Check your internet/DNS connection, "
                            "or switch Prediction Method to an offline local mode (YOLO Detection, YOLO Segmentation, or YOLO + SAM)."
                        ) from exc
                    raise InferenceError(f"Gemini Vision API failed: {safe}") from exc
                _sleep_with_cancel(min(0.5 * (2**attempt), 5.0), token)

        raise InferenceError(
            f"Gemini Vision API failed: {sanitize_secrets(str(last_exc) if last_exc else 'Unknown error', (cleaned_key,))}"
        )

    def analyze_image(
        self,
        api_key: str | None,
        image_bgr: np.ndarray,
        class_names: list[str],
        model_id: str = DEFAULT_GEMINI_MODEL_ID,
        retry_count: int = 2,
        custom_instructions: str = "",
        token: CancellationToken | None = None,
    ) -> tuple[GptImagePredictionResponse, TokenUsageSummary]:
        cleaned_classes = [c.strip() for c in class_names if c and c.strip()]
        if not cleaned_classes:
            raise InferenceError("No active project classes provided for Gemini Vision detection.")
        h, w = image_bgr.shape[:2]
        instr = build_detection_instructions(cleaned_classes, custom_instructions)
        prompt = build_detection_user_prompt(cleaned_classes, w, h, custom_instructions)
        return self.generate_structured(
            api_key=api_key,
            model_id=(model_id or DEFAULT_GEMINI_MODEL_ID).strip(),
            prompt_text=prompt,
            images_bgr=[image_bgr],
            schema_cls=GptImagePredictionResponse,
            instructions=instr,
            retry_count=retry_count,
            token=token,
        )
