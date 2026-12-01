"""Single-call image-level Reference-Based GPT predictor and YOLO candidate disambiguator."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, Field

from app.core.annotation_types import ProviderType, ReviewStatus, TaskType
from app.core.exceptions import InferenceError, JobCancelledError
from app.core.logging_config import get_logger
from app.database.models import ApiUsageRecord
from app.modules.gpt_vision.gpt_api_client import (
    TokenUsageSummary,
    encode_image_bgr_to_data_url,
    extract_token_usage,
)
from app.modules.gpt_vision.gpt_cost_tracker import GptCostTracker
from app.modules.gpt_vision.gpt_reference_analyzer import CachedReferenceKnowledge
from app.modules.gpt_vision.gpt_settings import (
    DEFAULT_GPT_MODEL_ID,
    GptSettingsManager,
    sanitize_secrets,
)
from app.modules.model_adapters.base import RawPrediction
from app.workers.base_worker import CancellationToken

logger = get_logger("gpt_vision.ref_predictor")


class RefDetectedObject(BaseModel):
    """Single object prediction comparing target image against reference knowledge."""

    class_name: str = Field(description="Exact project class name from allowed reference classes.")
    confidence: float = Field(ge=0.0, le=1.0, description="Model-estimated confidence score (uncalibrated).")
    uncertainty: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Qualitative model uncertainty assessment.",
    )
    bbox: list[float] | None = Field(
        default=None,
        description="Candidate bounding box [x1, y1, x2, y2] in pixel coordinates relative to image dimensions.",
    )
    reason: str = Field(
        default="",
        description="Short visual comparison rationale citing matching reference traits.",
    )
    description: str = Field(default="", description="Concise description of detected object.")


class RefTargetDetectionResponse(BaseModel):
    """Structured GPT output for Reference-Based GPT Detection (GPT+SAM)."""

    objects: list[RefDetectedObject] = Field(default_factory=list)
    image_notes: str = Field(default="")


class CandidateResolution(BaseModel):
    """Resolution decision for a single YOLO candidate proposal during single-call image analysis."""

    candidate_index: int = Field(description="0-based index of the candidate proposal.")
    keep: bool = Field(default=True, description="False if the candidate is a false positive / background.")
    resolved_class_name: str = Field(description="Matched reference/project class name.")
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty: Literal["low", "medium", "high"] = Field(default="medium")
    reason: str = Field(default="", description="Visual reasoning comparing candidate against references.")
    description: str = Field(default="")
    refined_bbox: list[float] | None = Field(default=None, description="Optional tightened pixel [x1, y1, x2, y2].")


class RefYoloResolutionResponse(BaseModel):
    """Single image-level GPT response resolving all YOLO candidates and catching missed reference objects."""

    resolutions: list[CandidateResolution] = Field(default_factory=list)
    additional_objects: list[RefDetectedObject] = Field(default_factory=list)
    image_notes: str = Field(default="")


@dataclass(slots=True)
class ReferenceGptOutput:
    """Validated image-level predictions paired with API token usage & diagnostics."""

    predictions: list[RawPrediction] = field(default_factory=list)
    usage: TokenUsageSummary = field(default_factory=TokenUsageSummary)
    rejected_count: int = 0
    rejected_reasons: list[str] = field(default_factory=list)
    image_notes: str = ""
    api_called: bool = False


def clamp_and_validate_bbox(
    bbox: list[float] | None,
    width: int,
    height: int,
    min_box_px: float = 2.0,
) -> list[float] | None:
    """Validate and clamp a bounding box to `[0, width] x [0, height]`."""
    if bbox is None or len(bbox) != 4 or width <= 0 or height <= 0:
        return None
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in bbox):
        return None

    x1, y1, x2, y2 = (float(v) for v in bbox)
    # If coordinates appear normalized in [0, 1] on a realistic image, scale up cleanly
    if width >= 32 and height >= 32 and 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0:
        x1, y1, x2, y2 = x1 * width, y1 * height, x2 * width, y2 * height

    if x2 <= x1 or y2 <= y1:
        return None
    # Reject boxes completely outside image bounds
    if x2 <= 0.0 or y2 <= 0.0 or x1 >= float(width) or y1 >= float(height):
        return None

    cx1 = round(max(0.0, min(x1, float(width))), 2)
    cy1 = round(max(0.0, min(y1, float(height))), 2)
    cx2 = round(max(0.0, min(x2, float(width))), 2)
    cy2 = round(max(0.0, min(y2, float(height))), 2)

    if (cx2 - cx1) < min_box_px or (cy2 - cy1) < min_box_px:
        return None
    return [cx1, cy1, cx2, cy2]


class GptReferencePredictor:
    """Executes at most ONE image-level GPT Vision request per target image using cached reference context."""

    def __init__(
        self,
        settings_manager: GptSettingsManager,
        cost_tracker: GptCostTracker | None = None,
        client_factory: Callable[[str, float], Any] | None = None,
        gemini_settings_manager: Any | None = None,
        gemini_client: Any | None = None,
    ) -> None:
        self.settings_manager = settings_manager
        self.cost_tracker = cost_tracker
        self._client_factory = client_factory
        self.gemini_settings_manager = gemini_settings_manager
        self.gemini_client = gemini_client

    def _create_client(self, api_key: str, timeout_sec: float) -> Any:
        if self._client_factory is not None:
            return self._client_factory(api_key, timeout_sec)
        from openai import OpenAI

        return OpenAI(api_key=api_key, timeout=timeout_sec, max_retries=0)

    def predict_target_image(
        self,
        image_bgr: np.ndarray,
        class_names: list[str],
        reference_knowledge: CachedReferenceKnowledge | None = None,
        model_id: str | None = None,
        detail_level: str | None = None,
        min_confidence: float = 0.0,
        image_id: str | None = None,
        job_id: str | None = None,
        token: CancellationToken | None = None,
        vision_provider: str = "openai",
    ) -> ReferenceGptOutput:
        """Predict object classes, descriptions, and candidate pixel bboxes in ONE API call."""
        if token is not None:
            token.check_point()

        use_gemini = (vision_provider or "openai").strip().lower() == "gemini"
        h, w = image_bgr.shape[:2]

        class_lookup = {c.strip().lower(): (idx, c.strip()) for idx, c in enumerate(class_names) if c and c.strip()}
        if not class_lookup:
            raise InferenceError("No project/reference classes available for vision prediction.")

        ref_context = (
            reference_knowledge.format_prompt_context()
            if reference_knowledge is not None
            else f"Allowed project classes: {', '.join(c for _, c in class_lookup.values())}"
        )
        instructions = (
            "You are performing reference-guided object detection.\n"
            f"{ref_context}\n\n"
            "Rules:\n"
            "1. Compare the target image against the cached reference visual guide.\n"
            "2. NEVER invent an object when visual evidence is insufficient; return empty objects if unsure.\n"
            "3. Only use exact class names from the allowed list.\n"
            f"4. Return pixel bounding boxes [x1, y1, x2, y2] within width={w}, height={h}.\n"
            "5. Provide model-estimated confidence [0..1], uncertainty ('low','medium','high'), and brief visual reason."
        )
        prompt = (
            f"Analyze this {w}x{h} target image against the reference visual guide and return structured detections "
            f"for allowed classes: {', '.join(c for _, c in class_lookup.values())}."
        )

        if use_gemini:
            from app.modules.gemini_vision.gemini_api_client import GeminiApiClient
            from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID

            api_key = self.gemini_settings_manager.get_api_key() if self.gemini_settings_manager else None
            if not api_key:
                raise InferenceError("Gemini API key not found. Configure gemini-api-key.txt or save a key in Settings.")
            gem_cfg = self.gemini_settings_manager.load() if self.gemini_settings_manager else None
            target_model = (model_id or (gem_cfg.model_id if gem_cfg else DEFAULT_GEMINI_MODEL_ID)).strip()
            g_client = self.gemini_client or GeminiApiClient()
            try:
                parsed, usage = g_client.generate_structured(
                    api_key=api_key,
                    model_id=target_model,
                    prompt_text=prompt,
                    images_bgr=[image_bgr],
                    schema_cls=RefTargetDetectionResponse,
                    instructions=instructions,
                    token=token,
                )
                if self.cost_tracker is not None:
                    self.cost_tracker.record_usage(
                        ApiUsageRecord(
                            job_id=job_id,
                            provider="gemini",
                            model_name=target_model,
                            image_id=image_id,
                            input_tokens=usage.input_tokens,
                            output_tokens=usage.output_tokens,
                            total_tokens=usage.total_tokens,
                            status="success",
                        )
                    )
            except JobCancelledError:
                raise
            except Exception as exc:
                safe = sanitize_secrets(str(exc), (api_key,))
                if self.cost_tracker is not None:
                    self.cost_tracker.record_usage(
                        ApiUsageRecord(job_id=job_id, provider="gemini", model_name=target_model, image_id=image_id, status="error", error_message=safe[:500])
                    )
                raise InferenceError(f"Gemini reference prediction failed: {safe}") from exc
        else:
            api_key = self.settings_manager.get_api_key()
            if not api_key:
                raise InferenceError(
                    "OpenAI API key not found. Configure gpt-api-key.txt or save a key in Settings."
                )

            cfg = self.settings_manager.load()
            target_model = (model_id or cfg.model_id or DEFAULT_GPT_MODEL_ID).strip()
            detail = (detail_level or cfg.detail_level or "auto").strip().lower()
            data_url = encode_image_bgr_to_data_url(image_bgr, quality=92)
            client = self._create_client(api_key, float(cfg.request_timeout_sec))

            try:
                resp = client.responses.parse(
                    model=target_model,
                    instructions=instructions,
                    input=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": prompt},
                                {"type": "input_image", "image_url": data_url, "detail": detail},
                            ],
                        }
                    ],
                    text_format=RefTargetDetectionResponse,
                    timeout=float(cfg.request_timeout_sec),
                )
                parsed = getattr(resp, "output_parsed", None)
                if parsed is None:
                    raw_txt = str(getattr(resp, "output_text", "") or "").strip()
                    parsed = (
                        RefTargetDetectionResponse.model_validate_json(raw_txt)
                        if raw_txt
                        else RefTargetDetectionResponse()
                    )
                usage = extract_token_usage(resp)
                if self.cost_tracker is not None:
                    self.cost_tracker.record_usage(
                        ApiUsageRecord(
                            job_id=job_id,
                            provider="openai",
                            model_name=target_model,
                            image_id=image_id,
                            input_tokens=usage.input_tokens,
                            output_tokens=usage.output_tokens,
                            total_tokens=usage.total_tokens,
                            status="success",
                        )
                    )
            except JobCancelledError:
                raise
            except Exception as exc:
                safe = sanitize_secrets(str(exc), (api_key,))
                if self.cost_tracker is not None:
                    self.cost_tracker.record_usage(
                        ApiUsageRecord(
                            job_id=job_id,
                            provider="openai",
                            model_name=target_model,
                            image_id=image_id,
                            status="error",
                            error_message=safe[:500],
                        )
                    )
                raise InferenceError(f"GPT reference prediction failed: {safe}") from exc

        preds: list[RawPrediction] = []
        rejected_reasons: list[str] = []
        for idx, obj in enumerate(parsed.objects):
            matched = class_lookup.get((obj.class_name or "").strip().lower())
            if matched is None:
                rejected_reasons.append(f"obj[{idx}] unknown_class='{obj.class_name}'")
                continue
            conf = max(0.0, min(1.0, float(obj.confidence)))
            if conf < min_confidence:
                rejected_reasons.append(f"obj[{idx}] below_min_conf={conf:.2f}")
                continue
            clamped = clamp_and_validate_bbox(obj.bbox, w, h)
            if clamped is None:
                rejected_reasons.append(f"obj[{idx}] invalid_bbox={obj.bbox}")
                continue
            c_idx, canonical_cls = matched
            preds.append(
                RawPrediction(
                    class_id=c_idx,
                    class_name=canonical_cls,
                    confidence=conf,
                    bbox=clamped,
                    task_type=TaskType.DETECTION,
                    review_status=ReviewStatus.PENDING_REVIEW,
                    provider_type=ProviderType.GPT.value,
                    metadata={
                        "confidence_kind": "model_estimated",
                        "is_calibrated": False,
                        "uncertainty_level": obj.uncertainty,
                        "reason": (obj.reason or "").strip(),
                        "description": (obj.description or "").strip(),
                        "model_source": f"gpt:{target_model}",
                    },
                )
            )

        return ReferenceGptOutput(
            predictions=preds,
            usage=usage,
            rejected_count=len(rejected_reasons),
            rejected_reasons=rejected_reasons,
            image_notes=parsed.image_notes or "",
            api_called=True,
        )

    def resolve_yolo_candidates(
        self,
        image_bgr: np.ndarray,
        yolo_candidates: list[RawPrediction],
        class_names: list[str],
        reference_knowledge: CachedReferenceKnowledge | None = None,
        model_id: str | None = None,
        detail_level: str | None = None,
        min_confidence: float = 0.0,
        image_id: str | None = None,
        job_id: str | None = None,
        token: CancellationToken | None = None,
        vision_provider: str = "openai",
    ) -> ReferenceGptOutput:
        """Resolve all YOLO candidate classes and catch missed objects in ONE single image-level Vision call."""
        if token is not None:
            token.check_point()
        use_gemini = (vision_provider or "openai").strip().lower() == "gemini"
        h, w = image_bgr.shape[:2]

        class_lookup = {c.strip().lower(): (idx, c.strip()) for idx, c in enumerate(class_names) if c and c.strip()}
        if not class_lookup:
            raise InferenceError("No project/reference classes available for hybrid resolution.")

        cand_lines = []
        for idx, cand in enumerate(yolo_candidates):
            box_str = [round(v, 1) for v in (cand.bbox or [])]
            cand_lines.append(
                f"  cand_{idx}: yolo_class='{cand.class_name}', yolo_conf={cand.confidence:.2f}, bbox={box_str}"
            )
        cand_block = "\n".join(cand_lines) if cand_lines else "  (None detected by YOLO)"

        ref_context = (
            reference_knowledge.format_prompt_context()
            if reference_knowledge is not None
            else f"Allowed project classes: {', '.join(c for _, c in class_lookup.values())}"
        )
        instructions = (
            "You are performing hybrid reference-guided object resolution on a single image.\n"
            f"{ref_context}\n\n"
            "Instructions:\n"
            "1. Review EVERY candidate box detected by YOLO against the target image and reference visual guide.\n"
            "2. For each candidate_index, decide keep=True/False, resolve exact class_name from the allowed list, "
            "and state your reason and model-estimated confidence.\n"
            "3. Optionally list additional missed objects visible in the image matching allowed reference classes.\n"
            "4. NEVER invent classes outside the allowed list and NEVER hallucinate invisible objects.\n"
            f"5. All coordinates must stay within pixel dimensions {w}x{h}."
        )
        prompt = (
            f"Target image size: {w}x{h} px.\n"
            f"YOLO candidate proposals:\n{cand_block}\n\n"
            "Analyze the image once and resolve all candidates + any missed reference objects."
        )

        if use_gemini:
            from app.modules.gemini_vision.gemini_api_client import GeminiApiClient
            from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID

            api_key = self.gemini_settings_manager.get_api_key() if self.gemini_settings_manager else None
            if not api_key:
                raise InferenceError("Gemini API key not found. Configure gemini-api-key.txt or save a key in Settings.")
            gem_cfg = self.gemini_settings_manager.load() if self.gemini_settings_manager else None
            target_model = (model_id or (gem_cfg.model_id if gem_cfg else DEFAULT_GEMINI_MODEL_ID)).strip()
            g_client = self.gemini_client or GeminiApiClient()
            try:
                parsed, usage = g_client.generate_structured(
                    api_key=api_key,
                    model_id=target_model,
                    prompt_text=prompt,
                    images_bgr=[image_bgr],
                    schema_cls=RefYoloResolutionResponse,
                    instructions=instructions,
                    token=token,
                )
                if self.cost_tracker is not None:
                    self.cost_tracker.record_usage(
                        ApiUsageRecord(
                            job_id=job_id,
                            provider="gemini",
                            model_name=target_model,
                            image_id=image_id,
                            input_tokens=usage.input_tokens,
                            output_tokens=usage.output_tokens,
                            total_tokens=usage.total_tokens,
                            status="success",
                        )
                    )
            except JobCancelledError:
                raise
            except Exception as exc:
                safe = sanitize_secrets(str(exc), (api_key,))
                if self.cost_tracker is not None:
                    self.cost_tracker.record_usage(
                        ApiUsageRecord(
                            job_id=job_id,
                            provider="gemini",
                            model_name=target_model,
                            image_id=image_id,
                            status="error",
                            error_message=safe[:500],
                        )
                    )
                raise InferenceError(f"Gemini YOLO-candidate resolution failed: {safe}") from exc
        else:
            api_key = self.settings_manager.get_api_key()
            if not api_key:
                raise InferenceError(
                    "OpenAI API key not found. Configure gpt-api-key.txt or save a key in Settings."
                )

            cfg = self.settings_manager.load()
            target_model = (model_id or cfg.model_id or DEFAULT_GPT_MODEL_ID).strip()
            detail = (detail_level or cfg.detail_level or "auto").strip().lower()
            data_url = encode_image_bgr_to_data_url(image_bgr, quality=92)
            client = self._create_client(api_key, float(cfg.request_timeout_sec))

            try:
                resp = client.responses.parse(
                    model=target_model,
                    instructions=instructions,
                    input=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": prompt},
                                {"type": "input_image", "image_url": data_url, "detail": detail},
                            ],
                        }
                    ],
                    text_format=RefYoloResolutionResponse,
                    timeout=float(cfg.request_timeout_sec),
                )
                parsed = getattr(resp, "output_parsed", None)
                if parsed is None:
                    raw_txt = str(getattr(resp, "output_text", "") or "").strip()
                    parsed = (
                        RefYoloResolutionResponse.model_validate_json(raw_txt)
                        if raw_txt
                        else RefYoloResolutionResponse()
                    )
                usage = extract_token_usage(resp)
                if self.cost_tracker is not None:
                    self.cost_tracker.record_usage(
                        ApiUsageRecord(
                            job_id=job_id,
                            provider="openai",
                            model_name=target_model,
                            image_id=image_id,
                            input_tokens=usage.input_tokens,
                            output_tokens=usage.output_tokens,
                            total_tokens=usage.total_tokens,
                            status="success",
                        )
                    )
            except JobCancelledError:
                raise
            except Exception as exc:
                safe = sanitize_secrets(str(exc), (api_key,))
                if self.cost_tracker is not None:
                    self.cost_tracker.record_usage(
                        ApiUsageRecord(
                            job_id=job_id,
                            provider="openai",
                            model_name=target_model,
                            image_id=image_id,
                            status="error",
                            error_message=safe[:500],
                        )
                    )
                raise InferenceError(f"GPT YOLO-candidate resolution failed: {safe}") from exc

        preds: list[RawPrediction] = []
        rejected_reasons: list[str] = []
        handled_indices: set[int] = set()

        for res in parsed.resolutions:
            if res.candidate_index < 0 or res.candidate_index >= len(yolo_candidates):
                rejected_reasons.append(f"invalid candidate_index={res.candidate_index}")
                continue
            handled_indices.add(res.candidate_index)
            if not res.keep:
                rejected_reasons.append(f"cand[{res.candidate_index}] rejected_by_gpt")
                continue
            matched = class_lookup.get((res.resolved_class_name or "").strip().lower())
            if matched is None:
                rejected_reasons.append(f"cand[{res.candidate_index}] unknown_class='{res.resolved_class_name}'")
                continue
            conf = max(0.0, min(1.0, float(res.confidence)))
            if conf < min_confidence:
                rejected_reasons.append(f"cand[{res.candidate_index}] below_min_conf={conf:.2f}")
                continue
            base_cand = yolo_candidates[res.candidate_index]
            raw_box = res.refined_bbox if res.refined_bbox else base_cand.bbox
            clamped = clamp_and_validate_bbox(raw_box, w, h) or clamp_and_validate_bbox(base_cand.bbox, w, h)
            if clamped is None:
                rejected_reasons.append(f"cand[{res.candidate_index}] invalid_bbox")
                continue
            c_idx, canonical_cls = matched
            preds.append(
                RawPrediction(
                    class_id=c_idx,
                    class_name=canonical_cls,
                    confidence=conf,
                    bbox=clamped,
                    polygon=base_cand.polygon,
                    task_type=TaskType.DETECTION,
                    review_status=ReviewStatus.PENDING_REVIEW,
                    provider_type=ProviderType.GPT_YOLO_SAM.value,
                    metadata={
                        "confidence_kind": "model_estimated",
                        "is_calibrated": False,
                        "uncertainty_level": res.uncertainty,
                        "reason": (res.reason or "").strip(),
                        "description": (res.description or "").strip(),
                        "yolo_original_class": base_cand.class_name,
                        "yolo_confidence": round(float(base_cand.confidence), 4),
                        "model_source": f"gpt+yolo:{target_model}",
                    },
                )
            )

        # Keep high-confidence YOLO candidates NOT explicitly rejected if their YOLO class matches a reference class
        for idx, cand in enumerate(yolo_candidates):
            if idx in handled_indices:
                continue
            matched = class_lookup.get(cand.class_name.strip().lower())
            if matched is not None and float(cand.confidence) >= max(0.35, min_confidence):
                clamped = clamp_and_validate_bbox(cand.bbox, w, h)
                if clamped is not None:
                    c_idx, canonical_cls = matched
                    preds.append(
                        RawPrediction(
                            class_id=c_idx,
                            class_name=canonical_cls,
                            confidence=float(cand.confidence),
                            bbox=clamped,
                            polygon=cand.polygon,
                            task_type=TaskType.DETECTION,
                            review_status=ReviewStatus.PENDING_REVIEW,
                            provider_type=ProviderType.GPT_YOLO_SAM.value,
                            metadata={
                                "confidence_kind": "yolo_matched",
                                "reason": "Matched reference class directly from YOLO proposal",
                                "yolo_original_class": cand.class_name,
                                "model_source": f"yolo_fallback:{target_model}",
                            },
                        )
                    )

        for a_idx, obj in enumerate(parsed.additional_objects):
            matched = class_lookup.get((obj.class_name or "").strip().lower())
            if matched is None:
                rejected_reasons.append(f"add[{a_idx}] unknown_class='{obj.class_name}'")
                continue
            conf = max(0.0, min(1.0, float(obj.confidence)))
            if conf < min_confidence:
                continue
            clamped = clamp_and_validate_bbox(obj.bbox, w, h)
            if clamped is None:
                continue
            c_idx, canonical_cls = matched
            preds.append(
                RawPrediction(
                    class_id=c_idx,
                    class_name=canonical_cls,
                    confidence=conf,
                    bbox=clamped,
                    task_type=TaskType.DETECTION,
                    review_status=ReviewStatus.PENDING_REVIEW,
                    provider_type=ProviderType.GPT_YOLO_SAM.value,
                    metadata={
                        "confidence_kind": "model_estimated",
                        "is_calibrated": False,
                        "uncertainty_level": obj.uncertainty,
                        "reason": (obj.reason or "").strip(),
                        "description": (obj.description or "").strip(),
                        "model_source": f"gpt_add:{target_model}",
                    },
                )
            )

        return ReferenceGptOutput(
            predictions=preds,
            usage=usage,
            rejected_count=len(rejected_reasons),
            rejected_reasons=rejected_reasons,
            image_notes=parsed.image_notes or "",
            api_called=True,
        )
