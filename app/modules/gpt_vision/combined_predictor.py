"""Combined GPT Vision + YOLO + SAM prediction workflow engine (3 selectable modes)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.core.annotation_types import (
    AnnotationSource,
    CombinedPredictionMode,
    ImageStatus,
    NormalizedAnnotation,
    ProviderType,
    ReviewStatus,
    TaskType,
    utc_now_iso,
)
from app.core.config import AppConfig
from app.core.exceptions import AutoAnnotationsError, JobCancelledError, ValidationError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import AnnotationRecord, ImageRecord, ModelRecord
from app.database.repositories import (
    AnnotationRepository,
    ClassRepository,
    DatasetRepository,
    ImageRepository,
)
from app.modules.class_manager.service import ClassManager
from app.modules.gemini_vision.gemini_settings import DEFAULT_GEMINI_MODEL_ID
from app.modules.gpt_vision.gpt_api_client import TokenUsageSummary
from app.modules.gpt_vision.gpt_cost_tracker import GptCostTracker
from app.modules.gpt_vision.gpt_reference_analyzer import (
    CachedReferenceKnowledge,
    GptReferenceAnalyzer,
)
from app.modules.gpt_vision.gpt_reference_predictor import (
    GptReferencePredictor,
    clamp_and_validate_bbox,
)
from app.modules.gpt_vision.gpt_settings import GptSettingsManager
from app.modules.gpt_vision.vision_provider_dispatch import (
    normalize_vision_provider,
    resolve_non_openai_target_model,
)
from app.modules.inference_engine.service import InferenceEngine
from app.modules.model_adapters.base import AdapterType, RawPrediction
from app.modules.model_registry.service import ModelRegistry
from app.modules.post_processor.service import PostProcessConfig, PostProcessor
from app.modules.reference_engine.service import ReferenceAnnotationEngine
from app.modules.refinement_engine.service import RefinementEngine
from app.utils.geometry import bbox_from_polygon, clip_bbox, clip_polygon
from app.utils.image_utils import load_image_bgr
from app.workers.base_worker import CancellationToken

logger = get_logger("gpt_vision.combined_predictor")


@dataclass(slots=True)
class ImagePredictionResult:
    """Result summary for a single target image processed by CombinedPredictionEngine."""

    image_id: str
    file_name: str
    file_path: str
    mode: str
    annotations: list[AnnotationRecord] = field(default_factory=list)
    yolo_proposals_count: int = 0
    gpt_tokens_used: int = 0
    image_notes: str = ""
    error: str = ""


@dataclass(slots=True)
class CombinedBatchSummary:
    """Batch prediction telemetry, results, and API usage totals."""

    mode: str
    project_id: str
    dataset_id: str
    processed_images: int = 0
    failed_images: int = 0
    annotations_created: int = 0
    sam_masks_generated: int = 0
    gpt_api_calls: int = 0
    total_tokens: int = 0
    used_cached_reference: bool = False
    reference_knowledge: CachedReferenceKnowledge | None = None
    image_results: list[ImagePredictionResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _match_yolo_class_to_reference(yolo_cls: str, reference_classes: list[str]) -> str | None:
    """Match a YOLO label string cleanly against reference classes (exact/case-insensitive)."""
    cleaned = (yolo_cls or "").strip().lower()
    if not cleaned:
        return None
    for rc in reference_classes:
        if rc.strip().lower() == cleaned:
            return rc.strip()
    return None


class CombinedPredictionEngine:
    """Executes Modes A (GPT+YOLO+SAM), B (YOLO+SAM), and C (GPT+SAM) with model reuse & caching."""

    def __init__(
        self,
        db: DatabaseManager,
        app_config: AppConfig,
        model_registry: ModelRegistry,
        inference_engine: InferenceEngine,
        refinement_engine: RefinementEngine,
        reference_engine: ReferenceAnnotationEngine,
        settings_manager: GptSettingsManager,
        cost_tracker: GptCostTracker | None = None,
        analyzer: GptReferenceAnalyzer | None = None,
        predictor: GptReferencePredictor | None = None,
        gemini_settings_manager: Any | None = None,
        ollama_settings_manager: Any | None = None,
    ) -> None:
        self.db = db
        self.app_config = app_config
        self.model_registry = model_registry
        self.inference_engine = inference_engine
        self.refinement_engine = refinement_engine
        self.reference_engine = reference_engine
        self.settings_manager = settings_manager
        self.gemini_settings_manager = gemini_settings_manager
        self.ollama_settings_manager = ollama_settings_manager
        self.cost_tracker = cost_tracker or GptCostTracker(db)
        self.analyzer = analyzer or GptReferenceAnalyzer(
            db,
            app_config,
            settings_manager,
            self.cost_tracker,
            gemini_settings_manager=gemini_settings_manager,
            ollama_settings_manager=ollama_settings_manager,
        )
        self.predictor = predictor or GptReferencePredictor(
            settings_manager,
            self.cost_tracker,
            gemini_settings_manager=gemini_settings_manager,
            ollama_settings_manager=ollama_settings_manager,
        )

        self.img_repo = ImageRepository(db)
        self.ds_repo = DatasetRepository(db)
        self.ann_repo = AnnotationRepository(db)
        self.cls_repo = ClassRepository(db)
        self.class_manager = ClassManager(db)
        self.post_processor = PostProcessor()

    def set_client_factory(self, client_factory: Callable[[str, float], Any] | None) -> None:
        """Inject custom OpenAI client factory cleanly for deterministic offline testing."""
        self.analyzer._client_factory = client_factory
        self.predictor._client_factory = client_factory

    def list_available_yolo_models(self) -> list[ModelRecord]:
        return [
            m
            for m in self.model_registry.list_models()
            if m.is_available and m.adapter_type in {AdapterType.YOLO_DETECTION.value, AdapterType.YOLO_SEGMENTATION.value}
        ]

    def list_available_sam_models(self) -> list[ModelRecord]:
        return [
            m
            for m in self.model_registry.list_models()
            if m.is_available and m.adapter_type in {AdapterType.SAM2.value, AdapterType.MOBILE_SAM.value}
        ]

    def run_prediction(
        self,
        project_id: str,
        dataset_id: str,
        mode: str,
        yolo_model_id: str | None = None,
        sam_model_id: str | None = None,
        gpt_model_id: str | None = None,
        reference_dataset_id: str | None = None,
        target_image_ids: list[str] | None = None,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        match_yolo_to_reference_classes: bool = True,
        replace_unreviewed: bool = True,
        batch_size: int = 8,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
        vision_provider: str = "ollama",
        postprocess_config: PostProcessConfig | None = None,
        task_type: str = TaskType.SEGMENTATION.value,
        selected_classes: list[str] | None = None,
        qwen_skip_confidence: float = 0.85,
    ) -> CombinedBatchSummary:
        """Run Reference-Based AI Prediction cleanly on target images in background batches."""
        try:
            eff_mode = CombinedPredictionMode(mode)
        except ValueError as exc:
            raise ValidationError(f"Unsupported prediction mode '{mode}'.") from exc

        if eff_mode not in {CombinedPredictionMode.GPT_YOLO_SAM, CombinedPredictionMode.YOLO_SAM}:
            raise ValidationError("Choose Qwen + YOLO + SAM or YOLO + SAM.")

        ds = self.ds_repo.get(dataset_id)
        if ds is None or ds.project_id != project_id:
            raise ValidationError(f"Dataset '{dataset_id}' not found.")

        project_classes = [c.name for c in self.cls_repo.list_by_project(project_id, active_only=True)]
        if not project_classes:
            raise ValidationError("Project has no active classes. Add classes or upload annotated references first.")

        # Collect non-corrupt target images (skipping Verified Ground Truth / manual reference images)
        readable = self.img_repo.list_by_dataset(dataset_id)
        all_ds_imgs = [
            im for im in readable
            if not im.is_corrupt and im.annotation_status not in {"approved", "rejected"}
        ]
        if target_image_ids:
            wanted = set(target_image_ids)
            targets = [im for im in all_ds_imgs if im.id in wanted and not im.is_verified_ground_truth]
        else:
            targets = [im for im in all_ds_imgs if not im.is_reference and not im.is_verified_ground_truth]
            if not targets:
                targets = [im for im in all_ds_imgs if not im.is_verified_ground_truth]

        if not targets:
            if any(not im.is_corrupt and not im.is_reference and im.annotation_status in {"approved", "rejected"}
                   and (target_image_ids is None or im.id in target_image_ids) for im in readable):
                return CombinedBatchSummary(mode=eff_mode.value, project_id=project_id, dataset_id=dataset_id)
            raise ValidationError(
                "No eligible non-reference target images found in this dataset. "
                "Import unlabeled target images into the dataset or select target images explicitly."
            )

        # Validate required engines per mode BEFORE making any API/inference calls
        needs_gpt = eff_mode == CombinedPredictionMode.GPT_YOLO_SAM
        if not yolo_model_id:
            raise ValidationError("Select a YOLO model.")
        if not sam_model_id:
            raise ValidationError("Select a SAM model for segmentation masks.")

        if task_type not in {TaskType.DETECTION.value, TaskType.SEGMENTATION.value}:
            raise ValidationError("Choose detection or segmentation.")
        allowed_classes = {name.casefold() for name in selected_classes or ()}

        eff_vision_prov = normalize_vision_provider(vision_provider)
        _, eff_gpt_model = resolve_non_openai_target_model(
            vision_provider=eff_vision_prov,
            model_id=gpt_model_id or None,
            ollama_settings_manager=self.ollama_settings_manager,
        )

        summary = CombinedBatchSummary(
            mode=eff_mode.value,
            project_id=project_id,
            dataset_id=dataset_id,
        )

        # Stage 0: Cached Reference Knowledge Understanding (once per reference set, never per target!)
        ref_knowledge: CachedReferenceKnowledge | None = None
        if needs_gpt:
            ref_lookup_ds = reference_dataset_id or dataset_id
            ref_images = self.reference_engine.list_project_reference_images(project_id, dataset_id=ref_lookup_ds)
            if not ref_images:
                raise ValidationError(
                    "Vision reference modes require at least 1 manually annotated reference image. "
                    "Upload a Reference Dataset or annotate reference images first."
                )
            ref_anns: dict[str, list[AnnotationRecord]] = {
                im.id: [
                    a
                    for a in self.ann_repo.list_by_image(im.id, include_deleted=False)
                    if a.review_status != ReviewStatus.REJECTED.value and a.source != AnnotationSource.AI.value
                ]
                for im in ref_images
            }
            if progress_cb:
                progress_cb(0, len(targets), f"Preparing reference understanding ({len(ref_images)} refs)...")
            ref_knowledge = self.analyzer.analyze_or_load_cached(
                project_id=project_id,
                dataset_id=ref_lookup_ds,
                ref_images=ref_images,
                anns_by_img=ref_anns,
                class_names=project_classes,
                model_id=eff_gpt_model,
                token=token,
                vision_provider=vision_provider,
            )
            summary.reference_knowledge = ref_knowledge
            summary.used_cached_reference = ref_knowledge.from_cache
            if not ref_knowledge.from_cache:
                summary.gpt_api_calls += 1
                summary.total_tokens += ref_knowledge.usage.total_tokens

        # Working per-image candidate lists accumulated cleanly across stages so models stay loaded without reload thrashing
        proposals_by_img: dict[str, list[RawPrediction]] = {im.id: [] for im in targets}
        gpt_notes_by_img: dict[str, str] = {}
        gpt_tokens_by_img: dict[str, int] = {}
        errors_by_img: dict[str, str] = {}
        yolo_counts_by_img: dict[str, int] = {im.id: 0 for im in targets}

        try:
            # ── Stage 1: Batched YOLO Inference (Model loaded ONCE for entire batch) ──────────
            yolo_adapter = self.inference_engine.load_model(yolo_model_id)
            eff_batch = max(1, int(batch_size))
            processed_y = 0
            for start in range(0, len(targets), eff_batch):
                if token is not None:
                    token.check_point()
                chunk_recs = targets[start : start + eff_batch]
                valid_chunk: list[tuple[ImageRecord, np.ndarray]] = []
                for im in chunk_recs:
                    bgr = load_image_bgr(Path(im.file_path))
                    if bgr is None:
                        errors_by_img[im.id] = f"Could not read image: {im.file_path}"
                    else:
                        valid_chunk.append((im, bgr))

                if valid_chunk:
                    # Pass 1 lower threshold slightly if GPT will disambiguate ambiguous candidates
                    yolo_conf = (
                        max(0.10, float(confidence_threshold) * 0.6)
                        if eff_mode == CombinedPredictionMode.GPT_YOLO_SAM
                        else float(confidence_threshold)
                    )
                    raw_batch = yolo_adapter.predict_batch(
                        [img for _, img in valid_chunk],
                        conf=yolo_conf,
                        iou=float(iou_threshold),
                    )
                    for (im, _), raw_preds in zip(valid_chunk, raw_batch):
                        yolo_counts_by_img[im.id] = len(raw_preds)
                        if eff_mode == CombinedPredictionMode.YOLO_SAM:
                            filtered: list[RawPrediction] = []
                            for rp in raw_preds:
                                matched_cls = _match_yolo_class_to_reference(rp.class_name, project_classes)
                                if matched_cls is not None:
                                    rp.class_name = matched_cls
                                    filtered.append(rp)
                                elif not match_yolo_to_reference_classes:
                                    filtered.append(rp)
                            for rp in filtered:
                                rp.review_status = ReviewStatus.PENDING_REVIEW
                                rp.provider_type = ProviderType.YOLO_SAM.value
                            proposals_by_img[im.id] = filtered
                        else:
                            proposals_by_img[im.id] = raw_preds

                processed_y += len(chunk_recs)
                if progress_cb:
                    progress_cb(processed_y, len(targets), f"YOLO detection: {processed_y}/{len(targets)}")

            # Free YOLO RAM before GPT/SAM pass if configured for low memory
            if self.app_config.unload_model_after_job:
                self.inference_engine.unload_all()

            # ── Stage 2: Single Image-Level GPT Analysis / Candidate Resolution ──────────────
            if needs_gpt:
                for idx, im in enumerate(targets, start=1):
                    if token is not None:
                        token.check_point()
                    if im.id in errors_by_img:
                        continue
                    candidates = proposals_by_img.get(im.id, [])
                    if candidates and all(
                        item.confidence >= qwen_skip_confidence
                        and _match_yolo_class_to_reference(item.class_name, project_classes)
                        for item in candidates
                    ):
                        for item in candidates:
                            item.metadata["qwen_skipped"] = "high-confidence known classes"
                        continue
                    bgr = load_image_bgr(Path(im.file_path))
                    if bgr is None:
                        errors_by_img[im.id] = f"Could not read image: {im.file_path}"
                        continue
                    try:
                        out = self.predictor.resolve_yolo_candidates(
                            image_bgr=bgr,
                            yolo_candidates=candidates,
                            class_names=project_classes,
                            reference_knowledge=ref_knowledge,
                            model_id=eff_gpt_model,
                            min_confidence=float(confidence_threshold),
                            image_id=im.id,
                            token=token,
                            vision_provider=vision_provider,
                        )
                        proposals_by_img[im.id] = out.predictions
                        gpt_notes_by_img[im.id] = out.image_notes
                        gpt_tokens_by_img[im.id] = out.usage.total_tokens
                        summary.gpt_api_calls += 1 if out.api_called else 0
                        summary.total_tokens += out.usage.total_tokens
                    except JobCancelledError:
                        raise
                    except Exception as exc:
                        errors_by_img[im.id] = str(exc)
                        summary.warnings.append(f"{im.file_name}: {exc}")

                    if progress_cb:
                        progress_cb(idx, len(targets), f"{eff_vision_prov.upper()} reference analysis: {idx}/{len(targets)}")

            # ── Stage 3: Deduplication + Single-Loaded SAM Mask Segmentation & Persistence ───────
            sam_adapter = self.refinement_engine._get_adapter(sam_model_id)
            cls_lookup = {c.name.lower(): c for c in self.cls_repo.list_by_project(project_id)}
            pp_cfg = postprocess_config or PostProcessConfig(
                default_confidence=float(confidence_threshold),
                nms_enabled=True,
                nms_iou_threshold=float(iou_threshold),
                duplicate_removal_enabled=True,
                duplicate_iou_threshold=max(0.80, float(iou_threshold)),
            )

            eff_provider = (
                ProviderType.OLLAMA_YOLO_SAM.value if needs_gpt else ProviderType.YOLO_SAM.value
            )

            for idx, im in enumerate(targets, start=1):
                if token is not None:
                    token.check_point()
                if im.id in errors_by_img:
                    summary.failed_images += 1
                    summary.processed_images += 1
                    summary.image_results.append(
                        ImagePredictionResult(
                            image_id=im.id,
                            file_name=im.file_name,
                            file_path=im.file_path,
                            mode=eff_mode.value,
                            yolo_proposals_count=yolo_counts_by_img.get(im.id, 0),
                            gpt_tokens_used=gpt_tokens_by_img.get(im.id, 0),
                            error=errors_by_img[im.id],
                        )
                    )
                    continue

                raw_cands = proposals_by_img.get(im.id, [])
                # Normalize + apply NMS / IoU duplicate suppression & coordinate validation
                norm_list: list[NormalizedAnnotation] = []
                ts = utc_now_iso()
                for rp in raw_cands:
                    if allowed_classes and rp.class_name.casefold() not in allowed_classes:
                        continue
                    clamped = clamp_and_validate_bbox(rp.bbox, im.width, im.height)
                    if clamped is None:
                        continue
                    c_def = cls_lookup.get(rp.class_name.strip().lower())
                    norm_list.append(
                        NormalizedAnnotation(
                            image_id=im.id,
                            class_id=c_def.class_index if c_def else int(rp.class_id),
                            class_name=c_def.name if c_def else rp.class_name,
                            confidence=round(float(rp.confidence), 5),
                            bbox=clamped,
                            polygon=rp.polygon,
                            model_source=str(rp.metadata.get("model_source") or yolo_model_id),
                            predicted_at=ts,
                            review_status=ReviewStatus.PENDING_REVIEW,
                            task_type=TaskType(task_type),
                            source=AnnotationSource.AI,
                            provider_type=eff_provider,
                            metadata={**dict(rp.metadata or {}), "mode": eff_mode.value},
                        )
                    )

                pp_res = self.post_processor.process(norm_list, im.width, im.height, pp_cfg)
                accepted = pp_res.accepted

                if not accepted:
                    self.ann_repo.replace_ai_predictions(im.id, [], replace_unreviewed=replace_unreviewed)
                    summary.processed_images += 1
                    summary.image_results.append(
                        ImagePredictionResult(
                            image_id=im.id,
                            file_name=im.file_name,
                            file_path=im.file_path,
                            mode=eff_mode.value,
                            yolo_proposals_count=yolo_counts_by_img.get(im.id, 0),
                            gpt_tokens_used=gpt_tokens_by_img.get(im.id, 0),
                            image_notes=gpt_notes_by_img.get(im.id, ""),
                        )
                    )
                    if progress_cb:
                        progress_cb(idx, len(targets), f"SAM segmentation: {idx}/{len(targets)}")
                    continue

                bgr = load_image_bgr(Path(im.file_path))
                if bgr is None:
                    summary.failed_images += 1
                    summary.processed_images += 1
                    summary.image_results.append(ImagePredictionResult(
                        image_id=im.id, file_name=im.file_name, file_path=im.file_path,
                        mode=eff_mode.value, error="Image became unreadable during refinement.",
                    ))
                    continue

                # Run SAM once on all candidate boxes for this image
                boxes = [a.bbox for a in accepted if a.bbox is not None]
                sam_preds: list[RawPrediction] = []
                if boxes:
                    try:
                        sam_preds = sam_adapter.predict(bgr, bboxes=boxes, simplify_epsilon=1.5)
                        if len(sam_preds) != len(boxes):
                            sam_preds = []
                            for box in boxes:
                                one = sam_adapter.predict(bgr, bboxes=[box], simplify_epsilon=1.5)
                                sam_preds.append(one[0] if one else RawPrediction(
                                    class_id=0, class_name="object", confidence=0.0, bbox=box))
                    except JobCancelledError:
                        raise
                    except Exception as exc:
                        summary.failed_images += 1
                        summary.processed_images += 1
                        summary.image_results.append(ImagePredictionResult(
                            image_id=im.id, file_name=im.file_name, file_path=im.file_path,
                            mode=eff_mode.value, error=f"SAM refinement failed: {exc}",
                        ))
                        continue

                new_records: list[AnnotationRecord] = []
                for ann_idx, norm in enumerate(accepted):
                    c_def = cls_lookup.get(norm.class_name.lower())
                    final_box = norm.bbox
                    final_poly = norm.polygon
                    mask_path = ""

                    if ann_idx < len(sam_preds):
                        sp = sam_preds[ann_idx]
                        if sp.polygon:
                            clipped_p = clip_polygon(sp.polygon, im.width, im.height, min_area=4.0)
                            if clipped_p:
                                final_poly = clipped_p
                                summary.sam_masks_generated += 1
                                if sp.mask is not None and task_type == TaskType.SEGMENTATION:
                                    tmp_rec_id = norm.id
                                    mask_path = self.refinement_engine.save_mask_png(
                                        sp.mask,
                                        project_id,
                                        im.id,
                                        tmp_rec_id,
                                    )
                    if task_type == TaskType.DETECTION:
                        final_box = bbox_from_polygon(final_poly) if final_poly else final_box
                        final_poly = None
                    eff_task = task_type
                    final_box = clip_bbox(final_box, im.width, im.height) if final_box else (bbox_from_polygon(final_poly) if final_poly else None)
                    rec = AnnotationRecord(
                        image_id=im.id,
                        project_id=project_id,
                        class_id=c_def.id if c_def else None,
                        class_index=c_def.class_index if c_def else norm.class_id,
                        class_name=c_def.name if c_def else norm.class_name,
                        task_type=eff_task,
                        confidence=norm.confidence,
                        bbox=final_box,
                        polygon=final_poly,
                        mask_path=mask_path,
                        model_source=norm.model_source,
                        source=AnnotationSource.AI.value,
                        provider_type=eff_provider,
                        review_status=ReviewStatus.PENDING_REVIEW.value,
                        metadata={
                            **dict(norm.metadata or {}),
                            "sam_refined": ann_idx < len(sam_preds) and bool(sam_preds[ann_idx].polygon),
                            "sam_score": float(sam_preds[ann_idx].confidence) if ann_idx < len(sam_preds) else 0.0,
                            "yolo_model_id": yolo_model_id,
                            "sam_model_id": sam_model_id,
                            "vision_model": eff_gpt_model if needs_gpt else None,
                        },
                        predicted_at=ts,
                    )
                    new_records.append(rec)

                if not self.ann_repo.replace_ai_predictions(
                    im.id, new_records, replace_unreviewed=replace_unreviewed
                ):
                    new_records = []
                summary.annotations_created += len(new_records)
                summary.processed_images += 1
                summary.image_results.append(
                    ImagePredictionResult(
                        image_id=im.id,
                        file_name=im.file_name,
                        file_path=im.file_path,
                        mode=eff_mode.value,
                        annotations=new_records,
                        yolo_proposals_count=yolo_counts_by_img.get(im.id, 0),
                        gpt_tokens_used=gpt_tokens_by_img.get(im.id, 0),
                        image_notes=gpt_notes_by_img.get(im.id, ""),
                    )
                )
                if progress_cb:
                    progress_cb(idx, len(targets), f"SAM segmentation: {idx}/{len(targets)}")

            return summary
        finally:
            if self.app_config.unload_model_after_job:
                self.inference_engine.unload_all()
                self.refinement_engine.unload()

