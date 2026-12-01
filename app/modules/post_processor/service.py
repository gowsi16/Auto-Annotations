"""Configurable confidence filtering, NMS, duplicate removal, and annotation validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.core.annotation_types import NormalizedAnnotation, TaskType
from app.utils.geometry import bbox_from_polygon, clip_bbox, clip_polygon, compute_iou


@dataclass(slots=True)
class PostProcessConfig:
    """Parameters governing filtering, NMS, duplicate suppression, and validation."""

    default_confidence: float = 0.25
    per_class_confidence: dict[str, float] = field(default_factory=dict)
    nms_enabled: bool = True
    nms_iou_threshold: float = 0.45
    class_agnostic_nms: bool = False
    duplicate_removal_enabled: bool = True
    duplicate_iou_threshold: float = 0.85
    min_box_area_px: float = 16.0
    min_polygon_area_px: float = 16.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PostProcessConfig:
        conf_cfg = data.get("confidence_thresholds", {})
        pp_cfg = data.get("post_processing", {})
        return cls(
            default_confidence=float(conf_cfg.get("default", data.get("conf", 0.25))),
            per_class_confidence={str(k): float(v) for k, v in (conf_cfg.get("per_class", {}) or {}).items()},
            nms_enabled=bool(pp_cfg.get("nms_enabled", True)),
            nms_iou_threshold=float(pp_cfg.get("nms_iou_threshold", 0.45)),
            class_agnostic_nms=bool(pp_cfg.get("class_agnostic_nms", False)),
            duplicate_removal_enabled=bool(pp_cfg.get("duplicate_removal_enabled", True)),
            duplicate_iou_threshold=float(pp_cfg.get("duplicate_iou_threshold", 0.85)),
            min_box_area_px=float(pp_cfg.get("min_box_area_px", 16.0)),
            min_polygon_area_px=float(pp_cfg.get("min_polygon_area_px", 16.0)),
        )


@dataclass(slots=True)
class PostProcessResult:
    """Annotations after filtering plus dropped-prediction diagnostics."""

    accepted: list[NormalizedAnnotation]
    dropped_low_confidence: int = 0
    dropped_nms: int = 0
    dropped_duplicates: int = 0
    dropped_invalid: int = 0


class PostProcessor:
    """Applies confidence thresholds, NMS, duplicate removal, and coordinate validation."""

    def process(
        self,
        predictions: list[NormalizedAnnotation],
        image_width: int,
        image_height: int,
        config: PostProcessConfig,
    ) -> PostProcessResult:
        res = PostProcessResult(accepted=[])
        if not predictions:
            return res

        # 1. Geometry validation & bounds clipping
        validated: list[NormalizedAnnotation] = []
        for pred in predictions:
            cleaned = self._validate_and_clip(pred, image_width, image_height, config)
            if cleaned is None:
                res.dropped_invalid += 1
            else:
                validated.append(cleaned)

        # 2. Global + class-specific confidence filtering
        conf_passed: list[NormalizedAnnotation] = []
        for pred in validated:
            thresh = config.per_class_confidence.get(
                pred.class_name,
                config.per_class_confidence.get(str(pred.class_id), config.default_confidence),
            )
            score = 1.0 if pred.confidence is None else float(pred.confidence)
            if score < thresh:
                res.dropped_low_confidence += 1
            else:
                conf_passed.append(pred)

        # Sort descending by confidence so highest-confidence keeps win in NMS & dedup
        conf_passed.sort(key=lambda p: float(p.confidence or 0.0), reverse=True)

        # 3. NMS
        after_nms = conf_passed
        if config.nms_enabled and len(conf_passed) > 1:
            after_nms = self._apply_nms(
                conf_passed,
                iou_threshold=config.nms_iou_threshold,
                class_agnostic=config.class_agnostic_nms,
            )
            res.dropped_nms = len(conf_passed) - len(after_nms)

        # 4. Duplicate removal (cross-class or same-class near-identical overlap)
        final_list = after_nms
        if config.duplicate_removal_enabled and len(after_nms) > 1:
            final_list = self._remove_duplicates(after_nms, dup_iou=config.duplicate_iou_threshold)
            res.dropped_duplicates = len(after_nms) - len(final_list)

        res.accepted = final_list
        return res

    def _validate_and_clip(
        self,
        pred: NormalizedAnnotation,
        width: int,
        height: int,
        config: PostProcessConfig,
    ) -> NormalizedAnnotation | None:
        if pred.task_type == TaskType.CLASSIFICATION:
            return pred

        if pred.polygon:
            clipped_poly = clip_polygon(pred.polygon, width, height, min_area=config.min_polygon_area_px)
            if clipped_poly is None:
                if pred.bbox is None:
                    return None
                pred.polygon = None
            else:
                pred.polygon = clipped_poly
                if pred.bbox is None:
                    pred.bbox = bbox_from_polygon(clipped_poly)

        if pred.bbox is not None:
            clipped_box = clip_bbox(pred.bbox, width, height)
            if clipped_box is None:
                return None
            area = (clipped_box[2] - clipped_box[0]) * (clipped_box[3] - clipped_box[1])
            if area < config.min_box_area_px:
                return None
            pred.bbox = clipped_box
        elif pred.task_type in {TaskType.DETECTION, TaskType.SEGMENTATION} and not pred.polygon:
            return None

        return pred

    def _apply_nms(
        self,
        items: list[NormalizedAnnotation],
        iou_threshold: float,
        class_agnostic: bool,
    ) -> list[NormalizedAnnotation]:
        kept: list[NormalizedAnnotation] = []
        for candidate in items:
            if candidate.bbox is None:
                kept.append(candidate)
                continue
            suppressed = False
            for prev in kept:
                if prev.bbox is None:
                    continue
                if not class_agnostic and prev.class_name != candidate.class_name:
                    continue
                if compute_iou(candidate.bbox, prev.bbox) > iou_threshold:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(candidate)
        return kept

    def _remove_duplicates(
        self,
        items: list[NormalizedAnnotation],
        dup_iou: float,
    ) -> list[NormalizedAnnotation]:
        kept: list[NormalizedAnnotation] = []
        for candidate in items:
            if candidate.bbox is None:
                kept.append(candidate)
                continue
            is_dup = False
            for prev in kept:
                if prev.bbox is None:
                    continue
                if compute_iou(candidate.bbox, prev.bbox) >= dup_iou:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(candidate)
        return kept
