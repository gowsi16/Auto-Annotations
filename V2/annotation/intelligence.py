"""Central Annotation Intelligence Engine coordinating YOLO, SAM, validation, and tiering."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from config.settings import V2Config
from core.database import V2Database
from core.geometry import (
    bbox_from_polygon,
    clip_bbox,
    clip_polygon,
    compute_iou,
    compute_mask_iou,
    polygon_area,
    polygon_to_binary_mask,
    validate_geometry,
)
from core.image_io import load_image_bgr
from core.logging_config import get_logger
from core.project_service import ProjectService
from core.types import (
    AnnotationRecord,
    ConfidenceCategory,
    ImageRecord,
    ImageStatus,
    ModelPrediction,
    ReviewStatus,
    TaskType,
    new_uuid,
    utc_now_iso,
)
from core.workers import CancellationToken
from dataset.importer import DatasetManager
from engines.sam.engine import SamEngine, SamRefinedProposal, SamRefinementCriteria
from engines.yolo.engine import YoloEngine

logger = get_logger("annotation.intelligence")


@dataclass(slots=True)
class AnnotationPipelineConfig:
    """Configurable thresholds and review policies for YOLO + SAM annotation."""

    task_type: str = TaskType.SEGMENTATION.value
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 640
    device: str = "auto"
    batch_size: int = 4
    duplicate_iou_threshold: float = 0.85
    mask_overlap_warning_iou: float = 0.55
    min_area_px: float = 16.0
    max_area_ratio: float = 0.90
    high_conf_threshold: float = 0.85
    medium_conf_threshold: float = 0.45
    auto_approve_high_confidence: bool = False
    no_detection_policy: str = "queue_for_inspection"
    filter_to_project_classes: bool = True
    sam_criteria: SamRefinementCriteria = field(default_factory=SamRefinementCriteria)
    save_masks: bool = True


@dataclass(slots=True)
class ImageAnnotationSummary:
    image_id: str
    file_name: str
    raw_yolo_count: int = 0
    sam_accepted_count: int = 0
    sam_fallback_count: int = 0
    saved_annotations: int = 0
    high_conf_count: int = 0
    medium_conf_count: int = 0
    low_or_suspicious_count: int = 0
    auto_approved_count: int = 0
    is_no_detection: bool = False
    warnings: list[str] = field(default_factory=list)
    error: str = ""


@dataclass(slots=True)
class BatchAnnotationReport:
    total_images: int = 0
    processed_images: int = 0
    failed_images: int = 0
    total_annotations: int = 0
    high_confidence_queue: list[str] = field(default_factory=list)
    medium_confidence_queue: list[str] = field(default_factory=list)
    low_or_suspicious_queue: list[str] = field(default_factory=list)
    no_detection_queue: list[str] = field(default_factory=list)
    auto_approved_image_ids: list[str] = field(default_factory=list)
    image_summaries: list[ImageAnnotationSummary] = field(default_factory=list)


class AnnotationIntelligenceEngine:
    """Coordinates YOLO proposals, SAM refinement, quality validation, and review tiering."""

    def __init__(
        self,
        db: V2Database,
        config: V2Config,
        yolo_engine: YoloEngine,
        sam_engine: SamEngine,
    ) -> None:
        self.db = db
        self.config = config
        self.yolo_engine = yolo_engine
        self.sam_engine = sam_engine
        self.datasets = DatasetManager(db, config)
        self.projects = ProjectService(db)

    def annotate_images(
        self,
        *,
        project_id: str,
        dataset_id: str,
        yolo_weights: Path,
        sam_weights: Path | None = None,
        image_ids: list[str] | None = None,
        pipeline_cfg: AnnotationPipelineConfig | None = None,
        job_id: str | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> BatchAnnotationReport:
        cfg = pipeline_cfg or AnnotationPipelineConfig()
        all_images = self.datasets.list_images(dataset_id, include_corrupt=False)
        if image_ids is not None:
            wanted = set(image_ids)
            targets = [im for im in all_images if im.id in wanted]
        else:
            targets = all_images

        project_classes = self.projects.list_classes(project_id, active_only=True)
        class_lookup = {c.name.strip().lower(): c for c in project_classes}
        report = BatchAnnotationReport(total_images=len(targets))
        batch_size = max(1, int(cfg.batch_size))

        for start in range(0, len(targets), batch_size):
            if token:
                token.check_point()
            batch_recs = targets[start : start + batch_size]
            loaded_pairs: list[tuple[ImageRecord, np.ndarray]] = []
            for rec in batch_recs:
                bgr = load_image_bgr(Path(rec.file_path))
                if bgr is None or bgr.size == 0:
                    report.failed_images += 1
                    report.image_summaries.append(
                        ImageAnnotationSummary(image_id=rec.id, file_name=rec.file_name, error="Failed to decode image")
                    )
                else:
                    loaded_pairs.append((rec, bgr))

            if not loaded_pairs:
                continue

            yolo_results = self.yolo_engine.predict_batch(
                yolo_weights,
                [bgr for _, bgr in loaded_pairs],
                task_type=cfg.task_type,
                conf=cfg.conf_threshold,
                iou=cfg.iou_threshold,
                imgsz=cfg.imgsz,
                device=cfg.device,
            )

            for (im_rec, bgr), y_res in zip(loaded_pairs, yolo_results):
                if token:
                    token.check_point()
                img_summary = self._process_single_image(
                    project_id=project_id,
                    im_rec=im_rec,
                    bgr=bgr,
                    raw_preds=y_res.predictions,
                    yolo_weights=yolo_weights,
                    sam_weights=sam_weights,
                    class_lookup=class_lookup,
                    cfg=cfg,
                    job_id=job_id,
                )
                report.processed_images += 1
                report.total_annotations += img_summary.saved_annotations
                report.image_summaries.append(img_summary)
                if img_summary.is_no_detection:
                    report.no_detection_queue.append(im_rec.id)
                elif img_summary.low_or_suspicious_count > 0:
                    report.low_or_suspicious_queue.append(im_rec.id)
                elif img_summary.medium_conf_count > 0:
                    report.medium_confidence_queue.append(im_rec.id)
                elif img_summary.auto_approved_count == img_summary.saved_annotations and img_summary.saved_annotations > 0:
                    report.auto_approved_image_ids.append(im_rec.id)
                else:
                    report.high_confidence_queue.append(im_rec.id)

            if progress_cb:
                progress_cb(min(start + len(batch_recs), len(targets)), len(targets), "Annotated batch with YOLO + SAM")

        if self.config.unload_after_job:
            self.yolo_engine.unload()
            self.sam_engine.unload()
        return report

    def _process_single_image(
        self,
        *,
        project_id: str,
        im_rec: ImageRecord,
        bgr: np.ndarray,
        raw_preds: list[ModelPrediction],
        yolo_weights: Path,
        sam_weights: Path | None,
        class_lookup: dict[str, Any],
        cfg: AnnotationPipelineConfig,
        job_id: str | None,
    ) -> ImageAnnotationSummary:
        h, w = bgr.shape[:2]
        now = utc_now_iso()
        filtered_preds = self._filter_and_map_classes(raw_preds, class_lookup, cfg.filter_to_project_classes, project_id)
        deduped_preds = self._suppress_duplicate_boxes(filtered_preds, cfg.duplicate_iou_threshold)

        # Layer 1: Store raw YOLO predictions separately
        raw_ids: list[str] = []
        with self.db.transaction() as conn:
            for pred in deduped_preds:
                rid = new_uuid()
                raw_ids.append(rid)
                conn.execute(
                    """
                    INSERT INTO raw_yolo_predictions (
                        id, image_id, project_id, job_id, class_index, class_name,
                        confidence, bbox_json, polygon_json, model_name, model_version, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rid, im_rec.id, project_id, job_id, pred.class_id, pred.class_name,
                        float(pred.confidence),
                        json.dumps(pred.bbox) if pred.bbox else None,
                        json.dumps(pred.polygon) if pred.polygon else None,
                        pred.model_name or yolo_weights.stem, pred.model_version or "1.0",
                        json.dumps(pred.metadata), now,
                    ),
                )

        if not deduped_preds:
            self.db.execute(
                "UPDATE images SET annotation_status = ?, updated_at = ? WHERE id = ?",
                (ImageStatus.IN_REVIEW.value, now, im_rec.id),
            )
            return ImageAnnotationSummary(
                image_id=im_rec.id,
                file_name=im_rec.file_name,
                is_no_detection=True,
                warnings=[f"No detections found; queued under policy '{cfg.no_detection_policy}'."],
            )

        # Layer 2: Refine with SAM when checkpoint provided (keeping YOLO fallback on failure/degradation)
        sam_proposals: list[SamRefinedProposal]
        if sam_weights is not None:
            sam_proposals = self.sam_engine.refine_yolo_proposals(
                sam_weights, bgr, deduped_preds, criteria=cfg.sam_criteria
            )
        else:
            sam_proposals = [
                SamRefinedProposal(
                    yolo_prediction=p,
                    accepted_over_yolo=False,
                    sam_confidence=0.0,
                    bbox=p.bbox,
                    polygon=p.polygon,
                    mask=p.mask,
                    quality_metrics={},
                    fallback_reason="SAM not selected; kept YOLO proposal.",
                    needs_review=False,
                )
                for p in deduped_preds
            ]

        sam_ids: list[str] = []
        sam_accepted = 0
        sam_fallbacks = 0
        with self.db.transaction() as conn:
            for raw_id, prop in zip(raw_ids, sam_proposals):
                sid = new_uuid()
                sam_ids.append(sid)
                if prop.accepted_over_yolo:
                    sam_accepted += 1
                elif sam_weights is not None:
                    sam_fallbacks += 1
                conn.execute(
                    """
                    INSERT INTO sam_proposals (
                        id, raw_yolo_id, image_id, project_id, sam_model_name, sam_confidence,
                        bbox_json, polygon_json, mask_path, quality_metrics_json,
                        accepted_over_yolo, fallback_reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid, raw_id, im_rec.id, project_id,
                        sam_weights.stem if sam_weights else "",
                        float(prop.sam_confidence),
                        json.dumps(prop.bbox) if prop.bbox else None,
                        json.dumps(prop.polygon) if prop.polygon else None,
                        "", json.dumps(prop.quality_metrics),
                        int(prop.accepted_over_yolo), prop.fallback_reason, now,
                    ),
                )

        # Layer 3: Coordinate geometry validation, overlap checks, size checks, confidence tiering
        summary = ImageAnnotationSummary(
            image_id=im_rec.id,
            file_name=im_rec.file_name,
            raw_yolo_count=len(deduped_preds),
            sam_accepted_count=sam_accepted,
            sam_fallback_count=sam_fallbacks,
        )

        # Clear prior unresolved AI annotations for clean re-annotation without touching approved/corrected GT
        self.db.execute(
            """
            UPDATE annotations SET is_deleted = 1, updated_at = ?
            WHERE image_id = ? AND is_ground_truth = 0 AND review_status = 'pending'
            """,
            (now, im_rec.id),
        )

        candidate_records: list[tuple[AnnotationRecord, np.ndarray | None, list[str]]] = []
        img_area = float(max(1, w * h))
        for raw_id, sid, prop in zip(raw_ids, sam_ids, sam_proposals):
            y_pred = prop.yolo_prediction
            clipped_poly = clip_polygon(prop.polygon, w, h, min_area=cfg.min_area_px) if prop.polygon else None
            clipped_box = clip_bbox(prop.bbox or bbox_from_polygon(clipped_poly), w, h)
            issues: list[str] = []
            if prop.needs_review and prop.fallback_reason:
                issues.append(prop.fallback_reason)

            geom_errs = validate_geometry(clipped_box, clipped_poly, w, h, require_polygon=False, min_area=cfg.min_area_px)
            if geom_errs:
                issues.extend(geom_errs)
                if clipped_box is None and clipped_poly is None:
                    summary.warnings.extend(geom_errs)
                    continue

            obj_area = polygon_area(clipped_poly) if clipped_poly else (
                (clipped_box[2] - clipped_box[0]) * (clipped_box[3] - clipped_box[1]) if clipped_box else 0.0
            )
            if obj_area < cfg.min_area_px:
                issues.append(f"Tiny object ({obj_area:.1f} px).")
            if (obj_area / img_area) > cfg.max_area_ratio:
                issues.append(f"Oversized object ({obj_area / img_area:.0%} of image).")

            if cfg.task_type == TaskType.SEGMENTATION.value and not clipped_poly:
                issues.append("Empty or missing segmentation polygon.")

            ann_id = new_uuid()
            mask_path = ""
            mask_arr = prop.mask
            if mask_arr is None and clipped_poly:
                mask_arr = polygon_to_binary_mask(clipped_poly, w, h)
            if cfg.save_masks and mask_arr is not None and int(mask_arr.sum()) > 0:
                mask_path = self.sam_engine.save_mask_png(
                    mask_arr, self.config.masks_dir, project_id, im_rec.id, ann_id
                )

            conf = float(y_pred.confidence)
            ann = AnnotationRecord(
                id=ann_id,
                image_id=im_rec.id,
                project_id=project_id,
                class_index=y_pred.class_id,
                class_name=y_pred.class_name,
                task_type=TaskType.SEGMENTATION.value if clipped_poly else TaskType.DETECTION.value,
                confidence=round(conf, 4),
                bbox=clipped_box,
                polygon=clipped_poly,
                mask_path=mask_path,
                source="yolo_sam" if (sam_weights and prop.accepted_over_yolo) else "yolo",
                model_name=y_pred.model_name or yolo_weights.stem,
                model_version=y_pred.model_version or "1.0",
                raw_yolo_id=raw_id,
                sam_proposal_id=sid,
                metadata={
                    "sam_model": sam_weights.stem if sam_weights else "",
                    "sam_score": round(float(prop.sam_confidence), 4),
                    "sam_accepted": prop.accepted_over_yolo,
                    "yolo_sam_mask_iou": prop.yolo_vs_sam_mask_iou,
                    "quality_metrics": prop.quality_metrics,
                    "issues": issues,
                },
                created_at=now,
                updated_at=now,
            )
            candidate_records.append((ann, mask_arr, issues))

        # Check pairwise mask/box overlaps across surviving detections on the image
        for i in range(len(candidate_records)):
            ann_i, mask_i, issues_i = candidate_records[i]
            for j in range(i + 1, len(candidate_records)):
                ann_j, mask_j, issues_j = candidate_records[j]
                overlap_iou = 0.0
                if mask_i is not None and mask_j is not None:
                    overlap_iou = compute_mask_iou(mask_i, mask_j)
                elif ann_i.bbox and ann_j.bbox:
                    overlap_iou = compute_iou(ann_i.bbox, ann_j.bbox)
                if overlap_iou >= cfg.mask_overlap_warning_iou:
                    msg = f"Overlapping mask/box (IoU={overlap_iou:.2f}) with '{ann_j.class_name}'."
                    issues_i.append(msg)
                    issues_j.append(f"Overlapping mask/box (IoU={overlap_iou:.2f}) with '{ann_i.class_name}'.")
                    ann_i.metadata["overlap_warning"] = True
                    ann_j.metadata["overlap_warning"] = True

        # Assign confidence category, review priority, and review status
        all_auto_approved = True
        with self.db.transaction() as conn:
            for ann, _mask, issues in candidate_records:
                ann.metadata["issues"] = issues
                conf = ann.confidence
                if issues or conf < cfg.medium_conf_threshold:
                    ann.confidence_category = ConfidenceCategory.LOW.value
                    ann.review_priority = round(min(1.0, (1.0 - conf) + (0.25 if issues else 0.0)), 4)
                    ann.review_status = ReviewStatus.PENDING.value
                    summary.low_or_suspicious_count += 1
                    all_auto_approved = False
                elif conf < cfg.high_conf_threshold:
                    ann.confidence_category = ConfidenceCategory.MEDIUM.value
                    ann.review_priority = round(1.0 - conf, 4)
                    ann.review_status = ReviewStatus.PENDING.value
                    summary.medium_conf_count += 1
                    all_auto_approved = False
                else:
                    ann.confidence_category = ConfidenceCategory.HIGH.value
                    ann.review_priority = round(max(0.0, 1.0 - conf), 4)
                    if cfg.auto_approve_high_confidence:
                        ann.review_status = ReviewStatus.APPROVED.value
                        ann.is_ground_truth = True
                        summary.auto_approved_count += 1
                    else:
                        ann.review_status = ReviewStatus.PENDING.value
                        all_auto_approved = False
                    summary.high_conf_count += 1

                conn.execute(
                    """
                    INSERT INTO annotations (
                        id, image_id, project_id, class_index, class_name, task_type, confidence,
                        bbox_json, polygon_json, mask_path, review_status, confidence_category,
                        review_priority, source, model_name, model_version, raw_yolo_id,
                        sam_proposal_id, is_ground_truth, is_deleted, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ann.id, ann.image_id, ann.project_id, ann.class_index, ann.class_name, ann.task_type,
                        ann.confidence,
                        json.dumps(ann.bbox) if ann.bbox else None,
                        json.dumps(ann.polygon) if ann.polygon else None,
                        ann.mask_path, ann.review_status, ann.confidence_category, ann.review_priority,
                        ann.source, ann.model_name, ann.model_version, ann.raw_yolo_id, ann.sam_proposal_id,
                        int(ann.is_ground_truth), 0, json.dumps(ann.metadata), ann.created_at, ann.updated_at,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO annotation_history (
                        id, annotation_id, image_id, project_id, action_type, previous_state_json, new_state_json, actor, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_uuid(), ann.id, ann.image_id, ann.project_id, "ai_predicted", "{}",
                        json.dumps({
                            "class_name": ann.class_name,
                            "confidence": ann.confidence,
                            "review_status": ann.review_status,
                            "category": ann.confidence_category,
                            "source": ann.source,
                        }),
                        "yolo_sam_pipeline", now,
                    ),
                )
                summary.saved_annotations += 1

        new_img_status = (
            ImageStatus.APPROVED.value
            if (summary.saved_annotations > 0 and all_auto_approved and cfg.auto_approve_high_confidence)
            else ImageStatus.PRE_ANNOTATED.value
        )
        self.db.execute(
            "UPDATE images SET annotation_status = ?, updated_at = ? WHERE id = ?",
            (new_img_status, now, im_rec.id),
        )
        return summary

    def _filter_and_map_classes(
        self,
        preds: list[ModelPrediction],
        class_lookup: dict[str, Any],
        filter_to_project: bool,
        project_id: str,
    ) -> list[ModelPrediction]:
        if not class_lookup:
            # Ensure classes exist when project has no predefined taxonomy yet
            for p in preds:
                cls_def = self.projects.add_class(project_id, p.class_name)
                class_lookup[cls_def.name.lower()] = cls_def
        out: list[ModelPrediction] = []
        for p in preds:
            key = p.class_name.strip().lower()
            matched = class_lookup.get(key)
            if matched is None:
                if filter_to_project:
                    continue
                matched = self.projects.add_class(project_id, p.class_name)
                class_lookup[matched.name.lower()] = matched
            out.append(
                ModelPrediction(
                    class_id=matched.class_index,
                    class_name=matched.name,
                    confidence=p.confidence,
                    bbox=p.bbox,
                    polygon=p.polygon,
                    mask=p.mask,
                    task_type=p.task_type,
                    model_name=p.model_name,
                    model_version=p.model_version,
                    metadata=dict(p.metadata),
                )
            )
        return out

    def _suppress_duplicate_boxes(
        self,
        preds: list[ModelPrediction],
        dup_iou: float,
    ) -> list[ModelPrediction]:
        ordered = sorted(preds, key=lambda p: float(p.confidence), reverse=True)
        kept: list[ModelPrediction] = []
        for cand in ordered:
            if not cand.bbox:
                kept.append(cand)
                continue
            if any(prev.bbox and compute_iou(cand.bbox, prev.bbox) >= dup_iou for prev in kept):
                continue
            kept.append(cand)
        return kept
