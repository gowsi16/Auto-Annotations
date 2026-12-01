"""Structured Pydantic output schemas and strict bounding-box validator for GPT Vision."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from app.core.annotation_types import ProviderType, ReviewStatus, TaskType

if TYPE_CHECKING:
    from app.modules.model_adapters.base import RawPrediction


class GptBox2D(BaseModel):
    """Normalized [0.0, 1.0] axis-aligned bounding box in top-left image coordinates."""

    x_min: float = Field(description="Left edge normalized in [0.0, 1.0] relative to image width.")
    y_min: float = Field(description="Top edge normalized in [0.0, 1.0] relative to image height.")
    x_max: float = Field(description="Right edge normalized in [0.0, 1.0] relative to image width.")
    y_max: float = Field(description="Bottom edge normalized in [0.0, 1.0] relative to image height.")


class GptDetectedObject(BaseModel):
    """Single object prediction returned by GPT Vision via Responses structured outputs."""

    class_name: str = Field(description="Exact project class name from the allowed list.")
    bbox: GptBox2D = Field(description="Normalized [0,1] bounding box coordinates.")
    model_estimated_confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Model-estimated confidence score in [0.0, 1.0]. Subjective/uncalibrated assessment, "
            "not a calibrated statistical probability."
        ),
    )
    uncertainty_level: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Qualitative model uncertainty assessment ('low', 'medium', or 'high').",
    )
    description: str = Field(
        default="",
        description="Optional brief visual description of the detected object.",
    )
    uncertainty_reason: str = Field(
        default="",
        description="Optional reason if uncertainty is medium or high.",
    )


class GptImagePredictionResponse(BaseModel):
    """Top-level structured detection response schema for a single image."""

    objects: list[GptDetectedObject] = Field(
        default_factory=list,
        description="Detected objects matching the allowed project classes.",
    )
    image_notes: str = Field(
        default="",
        description="Optional image-level visibility or ambiguity note.",
    )


@dataclass(slots=True)
class GptValidatedResult:
    """Validated predictions and explicit rejection diagnostics."""

    predictions: list[RawPrediction] = field(default_factory=list)
    rejected_count: int = 0
    rejected_reasons: list[str] = field(default_factory=list)


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def convert_and_validate_predictions(
    response: GptImagePredictionResponse,
    image_width: int,
    image_height: int,
    allowed_classes: list[str],
    model_source: str,
    min_confidence: float = 0.0,
    min_box_px: float = 1.0,
) -> GptValidatedResult:
    from app.modules.model_adapters.base import RawPrediction
    """Validate GPT predictions and convert normalized [0, 1] boxes to pixel [x1, y1, x2, y2].

    Rules enforced:
    - Image dimensions must be positive.
    - All 4 box coordinates and confidence must be finite numbers (no NaN/Inf).
    - Raw box must have positive extent (x_max > x_min, y_max > y_min) and not be wholly outside [0, 1].
    - Clipped pixel box must lie strictly inside [0, width] x [0, height] with width/height >= min_box_px.
    - Predicted class_name must match one of ``allowed_classes`` (case-insensitive trimmed lookup).
      Unknown / invented classes are rejected.
    """
    if image_width <= 0 or image_height <= 0:
        return GptValidatedResult(rejected_count=len(response.objects), rejected_reasons=["invalid_image_dimensions"])

    class_lookup: dict[str, tuple[int, str]] = {}
    for idx, cls_name in enumerate(allowed_classes):
        cleaned = (cls_name or "").strip()
        if cleaned and cleaned.lower() not in class_lookup:
            class_lookup[cleaned.lower()] = (idx, cleaned)

    accepted: list[RawPrediction] = []
    reasons: list[str] = []

    for idx, obj in enumerate(response.objects):
        # 1. Strict class match against allowed project classes
        norm_cls = (obj.class_name or "").strip().lower()
        matched = class_lookup.get(norm_cls)
        if matched is None:
            reasons.append(f"item[{idx}] unknown_class='{obj.class_name}'")
            continue
        canonical_idx, canonical_cls = matched

        # 2. Validate finite numeric confidence
        conf = float(obj.model_estimated_confidence)
        if not math.isfinite(conf):
            reasons.append(f"item[{idx}] non_finite_confidence")
            continue
        conf = _clip(conf, 0.0, 1.0)
        if conf < min_confidence:
            reasons.append(f"item[{idx}] below_min_confidence={conf:.3f}")
            continue

        # 3. Validate finite normalized bounding box coordinates
        coords = (obj.bbox.x_min, obj.bbox.y_min, obj.bbox.x_max, obj.bbox.y_max)
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in coords):
            reasons.append(f"item[{idx}] non_finite_bbox")
            continue

        x1_n, y1_n, x2_n, y2_n = (float(v) for v in coords)
        if x2_n <= x1_n or y2_n <= y1_n:
            reasons.append(f"item[{idx}] degenerate_normalized_bbox=({x1_n},{y1_n},{x2_n},{y2_n})")
            continue

        # Reject boxes that are completely outside or wildly beyond valid normalized bounds
        if x2_n <= 0.0 or x1_n >= 1.0 or y2_n <= 0.0 or y1_n >= 1.0:
            reasons.append(f"item[{idx}] out_of_bounds_bbox=({x1_n},{y1_n},{x2_n},{y2_n})")
            continue
        if x1_n < -0.25 or y1_n < -0.25 or x2_n > 1.25 or y2_n > 1.25:
            reasons.append(f"item[{idx}] gross_out_of_range_bbox=({x1_n},{y1_n},{x2_n},{y2_n})")
            continue

        # 4. Clip normalized bounds to [0, 1] and convert to original image pixel coordinates
        px1 = round(_clip(_clip(x1_n, 0.0, 1.0) * float(image_width), 0.0, float(image_width)), 2)
        py1 = round(_clip(_clip(y1_n, 0.0, 1.0) * float(image_height), 0.0, float(image_height)), 2)
        px2 = round(_clip(_clip(x2_n, 0.0, 1.0) * float(image_width), 0.0, float(image_width)), 2)
        py2 = round(_clip(_clip(y2_n, 0.0, 1.0) * float(image_height), 0.0, float(image_height)), 2)

        if (px2 - px1) < min_box_px or (py2 - py1) < min_box_px:
            reasons.append(f"item[{idx}] zero_area_pixel_bbox=({px1},{py1},{px2},{py2})")
            continue

        if not (0.0 <= px1 < px2 <= float(image_width) and 0.0 <= py1 < py2 <= float(image_height)):
            reasons.append(f"item[{idx}] invalid_pixel_bounds=({px1},{py1},{px2},{py2})")
            continue

        accepted.append(
            RawPrediction(
                class_id=canonical_idx,
                class_name=canonical_cls,
                confidence=conf,
                bbox=[px1, py1, px2, py2],
                task_type=TaskType.DETECTION,
                review_status=ReviewStatus.PENDING_REVIEW,
                provider_type=ProviderType.GPT.value,
                metadata={
                    "model_source": model_source,
                    "confidence_kind": "model_estimated",
                    "is_calibrated": False,
                    "uncertainty_level": obj.uncertainty_level,
                    "uncertainty_reason": (obj.uncertainty_reason or "").strip(),
                    "description": (obj.description or "").strip(),
                    "normalized_bbox": [round(x1_n, 5), round(y1_n, 5), round(x2_n, 5), round(y2_n, 5)],
                    "image_notes": (response.image_notes or "").strip(),
                },
            )
        )

    return GptValidatedResult(
        predictions=accepted,
        rejected_count=len(reasons),
        rejected_reasons=reasons,
    )
