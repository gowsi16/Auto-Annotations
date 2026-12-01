"""Configurable batch auto-annotation pipeline engine with pause/resume/cancel and crash recovery."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable

from app.core.annotation_types import (
    AnnotationSource,
    ImageStatus,
    JobStatus,
    NormalizedAnnotation,
    ProviderType,
    ReviewStatus,
    TaskType,
    utc_now_iso,
)
from app.core.config import AppConfig
from app.core.exceptions import (
    AutoAnnotationsError,
    JobCancelledError,
    ModelCompatibilityError,
    ValidationError,
)
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import (
    AnnotationJob,
    AnnotationRecord,
    ApiUsageRecord,
    ImageRecord,
    JobItem,
    PipelineRecord,
)
from app.database.repositories import (
    AnnotationRepository,
    ClassRepository,
    DatasetRepository,
    ImageRepository,
    JobRepository,
    PipelineRepository,
    SettingsRepository,
)
from app.modules.class_manager.service import ClassManager
from app.modules.gpt_vision.gpt_cost_tracker import GptCostTracker
from app.modules.gpt_vision.gpt_settings import DEFAULT_GPT_MODEL_ID, GptSettingsManager
from app.modules.inference_engine.service import InferenceEngine
from app.modules.model_adapters.base import AdapterType
from app.modules.post_processor.service import PostProcessConfig, PostProcessor
from app.modules.refinement_engine.service import RefinementEngine
from app.utils.file_utils import atomic_write_text
from app.utils.image_utils import load_image_bgr
from app.workers.base_worker import CancellationToken

logger = get_logger("modules.annotation_engine")


class AnnotationEngine:
    """Orchestrates pipelines, batch inference jobs, post-processing, SAM refinement, and recovery."""

    def __init__(
        self,
        db: DatabaseManager,
        app_config: AppConfig,
        inference_engine: InferenceEngine,
        refinement_engine: RefinementEngine,
        gpt_cost_tracker: GptCostTracker | None = None,
        gpt_settings_manager: GptSettingsManager | None = None,
    ) -> None:
        self.db = db
        self.app_config = app_config
        self.inference_engine = inference_engine
        self.refinement_engine = refinement_engine
        self.gpt_cost_tracker = gpt_cost_tracker or GptCostTracker(db)
        self.gpt_settings_manager = gpt_settings_manager or GptSettingsManager(SettingsRepository(db))

        self.pipeline_repo = PipelineRepository(db)
        self.job_repo = JobRepository(db)
        self.dataset_repo = DatasetRepository(db)
        self.image_repo = ImageRepository(db)
        self.ann_repo = AnnotationRepository(db)
        self.cls_repo = ClassRepository(db)
        self.class_manager = ClassManager(db)
        self.post_processor = PostProcessor()

        self.mark_interrupted_jobs_paused()

    # ── Pipeline CRUD ────────────────────────────────────────────────────────────
    def create_pipeline(
        self,
        project_id: str,
        name: str,
        model_id: str | None,
        task_type: str,
        refinement_model_id: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> PipelineRecord:
        clean = name.strip()
        if not clean:
            raise ValidationError("Pipeline name is required.")
        rec = PipelineRecord(
            project_id=project_id,
            name=clean,
            model_id=model_id,
            refinement_model_id=refinement_model_id,
            task_type=task_type,
            config=dict(config or {}),
        )
        return self.pipeline_repo.create(rec)

    def list_pipelines(self, project_id: str) -> list[PipelineRecord]:
        return self.pipeline_repo.list_by_project(project_id)

    def update_pipeline(self, pipeline: PipelineRecord) -> PipelineRecord:
        return self.pipeline_repo.update(pipeline)

    def delete_pipeline(self, pipeline_id: str) -> None:
        self.pipeline_repo.delete(pipeline_id)

    # ── Job Creation & Recovery ──────────────────────────────────────────────────
    def mark_interrupted_jobs_paused(self) -> int:
        """Recover jobs left in 'running' state after an unexpected shutdown."""
        now = utc_now_iso()
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE annotation_jobs SET status = ?, updated_at = ? WHERE status = ?;",
                (JobStatus.PAUSED.value, now, JobStatus.RUNNING.value),
            )
            return cur.rowcount

    def create_job(
        self,
        project_id: str,
        dataset_id: str,
        model_id: str,
        pipeline_id: str | None = None,
        refinement_model_id: str | None = None,
        reference_dataset_id: str | None = None,
        task_type: str = TaskType.DETECTION.value,
        config_snapshot: dict[str, Any] | None = None,
    ) -> AnnotationJob:
        ds = self.dataset_repo.get(dataset_id)
        if ds is None:
            raise ValidationError(f"Dataset '{dataset_id}' not found.")

        images = self.image_repo.list_by_dataset(dataset_id)
        if not images:
            raise ValidationError("Cannot run auto-annotation on an empty dataset.")

        snapshot = dict(config_snapshot or {})
        snapshot.setdefault("task_type", task_type)
        snapshot.setdefault("batch_size", self.app_config.default_batch_size)
        snapshot.setdefault("skip_existing_approved", True)
        snapshot.setdefault("skip_verified_reference", True)
        snapshot.setdefault("auto_register_classes", True)
        if refinement_model_id:
            snapshot["refinement_model_id"] = refinement_model_id

        # Skip verified manual reference ground truth and optionally already-approved images
        skip_approved = bool(snapshot.get("skip_existing_approved", True))
        skip_ref = bool(snapshot.get("skip_verified_reference", True))
        selected_ids_raw = snapshot.get("selected_image_ids")
        if selected_ids_raw:
            selected_set = {str(i) for i in selected_ids_raw}
            eligible = [im for im in images if im.id in selected_set]
        else:
            eligible = list(images)

        target_images = [
            im
            for im in eligible
            if not (skip_ref and im.is_verified_ground_truth)
            and not (skip_approved and im.annotation_status == ImageStatus.APPROVED.value)
        ]
        if not target_images:
            # Never silently run AI over verified ground-truth reference images when skip_ref is enabled
            non_gt = [im for im in eligible if not (skip_ref and im.is_verified_ground_truth)]
            if not non_gt:
                raise ValidationError(
                    "All selected images in this dataset are already Verified Ground Truth reference images."
                )
            target_images = non_gt

        job = AnnotationJob(
            project_id=project_id,
            dataset_id=dataset_id,
            reference_dataset_id=reference_dataset_id,
            pipeline_id=pipeline_id,
            model_id=model_id,
            status=JobStatus.QUEUED.value,
            total_images=len(target_images),
            config_snapshot=snapshot,
        )
        self.job_repo.create(job)

        items = [JobItem(job_id=job.id, image_id=im.id, status="pending") for im in target_images]
        self.job_repo.create_items(items)
        logger.info("Created batch annotation job %s (%d images)", job.id, len(items))
        return job

    def list_jobs(self, project_id: str | None = None, limit: int = 30) -> list[AnnotationJob]:
        return self.job_repo.list_recent(limit=limit, project_id=project_id)

    def get_job(self, job_id: str) -> AnnotationJob:
        job = self.job_repo.get(job_id)
        if job is None:
            raise ValidationError(f"Job '{job_id}' not found.")
        return job

    def get_job_items(self, job_id: str) -> list[JobItem]:
        return self.job_repo.list_items(job_id)

    # ── Batch Execution Engine ───────────────────────────────────────────────────
    def run_job(
        self,
        job_id: str,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> AnnotationJob:
        """Execute or resume a checkpointed batch auto-annotation job."""
        t0 = time.perf_counter()
        job = self.get_job(job_id)
        if not job.model_id:
            raise ValidationError("Annotation job has no primary model_id assigned.")

        cfg = job.config_snapshot or {}
        task_type = TaskType(str(cfg.get("task_type", TaskType.DETECTION.value)))
        batch_size = max(1, int(cfg.get("batch_size", self.app_config.default_batch_size)))
        pp_cfg = PostProcessConfig.from_dict(cfg)
        refinement_model_id: str | None = cfg.get("refinement_model_id") or None
        simplify_eps = float(cfg.get("refinement", {}).get("polygon_simplify_epsilon", 1.5))
        auto_register_classes = bool(cfg.get("auto_register_classes", True))
        gpt_runtime_cfg = dict(cfg.get("gpt") or {})
        selected_classes = [str(c).strip() for c in (cfg.get("selected_classes") or []) if str(c).strip()]
        project_classes = selected_classes or [c.name for c in self.cls_repo.list_by_project(job.project_id)]

        # Validate primary model (+ optional two-stage SAM2 refiner) compatibility before processing
        try:
            if project_classes and "class_names" not in gpt_runtime_cfg:
                gpt_runtime_cfg["class_names"] = project_classes
            adapter = self.inference_engine.load_model(job.model_id, runtime_config=gpt_runtime_cfg or None)
            is_gemini = adapter.adapter_type == AdapterType.GEMINI_VISION
            is_vision_api = adapter.adapter_type in {AdapterType.GPT_VISION, AdapterType.GEMINI_VISION}

            if task_type == TaskType.SEGMENTATION and refinement_model_id:
                sam_rec = self.inference_engine.registry.get_model(refinement_model_id)
                if sam_rec.adapter_type not in {AdapterType.SAM2.value, AdapterType.MOBILE_SAM.value}:
                    raise ModelCompatibilityError(
                        f"Refinement model '{sam_rec.name}' ({sam_rec.adapter_type}) is not a SAM2/MobileSAM model."
                    )
                adapter.validate_compatibility(TaskType.DETECTION)
                pass1_task = TaskType.DETECTION
            else:
                adapter.validate_compatibility(task_type)
                pass1_task = task_type

            if is_vision_api:
                if not project_classes:
                    raise ValidationError(
                        "Project has no classes defined. Add classes before running Vision API detection."
                    )
                auto_register_classes = False
                if is_gemini and self.inference_engine.gemini_settings_manager is not None:
                    gem_cfg = self.inference_engine.gemini_settings_manager.load()
                    max_v_batch = int(gpt_runtime_cfg.get("max_images_per_batch", gem_cfg.max_images_per_batch))
                else:
                    gpt_cfg = self.gpt_settings_manager.load()
                    max_v_batch = int(gpt_runtime_cfg.get("max_images_per_batch", gpt_cfg.max_images_per_batch))
                batch_size = max(1, min(batch_size, max_v_batch))
                if "confidence_thresholds" not in cfg and "conf" not in cfg:
                    pp_cfg.default_confidence = 0.0
        except AutoAnnotationsError as exc:
            job.status = JobStatus.FAILED.value
            job.error_message = str(exc)
            job.finished_at = utc_now_iso()
            self.job_repo.update(job)
            raise

        job.status = JobStatus.RUNNING.value
        if not job.started_at:
            job.started_at = utc_now_iso()
        job.error_message = ""
        self.job_repo.update(job)

        diag_counts = {
            "dropped_low_confidence": int(job.report.get("dropped_low_confidence", 0)),
            "dropped_nms": int(job.report.get("dropped_nms", 0)),
            "dropped_duplicates": int(job.report.get("dropped_duplicates", 0)),
            "dropped_invalid": int(job.report.get("dropped_invalid", 0)),
            "refined_annotations": int(job.report.get("refined_annotations", 0)),
            "errors": list(job.report.get("errors", [])),
        }

        try:
            # ── Pass 1: Primary Detection / Segmentation Inference ───────────────
            pending_items = self.job_repo.list_pending_items(job_id)

            if is_vision_api:
                # Commit after each Vision API image so mid-batch cancellation/resumption never loses paid API responses
                prov_name = "gemini" if is_gemini else "openai"
                default_v_model = (
                    (self.inference_engine.gemini_settings_manager.load().model_id if self.inference_engine.gemini_settings_manager else "gemini-3.8-flash")
                    if is_gemini
                    else (self.gpt_settings_manager.load().model_id or DEFAULT_GPT_MODEL_ID)
                )
                eff_model_name = str(gpt_runtime_cfg.get("model_id") or default_v_model)
                total_pending = len(pending_items)
                for chunk_start in range(0, total_pending, batch_size):
                    chunk = pending_items[chunk_start : chunk_start + batch_size]
                    for it in chunk:
                        if token is not None:
                            self._check_pause_or_cancel(job, token)
                        im = self.image_repo.get(it.image_id)
                        if im is None:
                            continue
                        err_msg: str | None = None
                        preds: list[NormalizedAnnotation] | None = None
                        try:
                            preds = self.inference_engine.predict_image_record(
                                model_id=job.model_id,
                                image_rec=im,
                                expected_task=pass1_task,
                                conf=0.0,
                                iou=pp_cfg.nms_iou_threshold,
                                runtime_config=gpt_runtime_cfg,
                                class_names=project_classes,
                                token=token,
                            )
                            usage, _ = self.inference_engine.consume_last_gpt_usage()
                            if usage is not None:
                                self.gpt_cost_tracker.record_usage(
                                    ApiUsageRecord(
                                        job_id=job.id,
                                        model_id=job.model_id,
                                        provider=prov_name,
                                        model_name=eff_model_name,
                                        image_id=im.id,
                                        input_tokens=usage.input_tokens,
                                        output_tokens=usage.output_tokens,
                                        total_tokens=usage.total_tokens,
                                        status="success",
                                    )
                                )
                        except JobCancelledError:
                            raise
                        except Exception as exc:
                            err_msg = str(exc)
                            usage, usage_err = self.inference_engine.consume_last_gpt_usage()
                            self.gpt_cost_tracker.record_usage(
                                ApiUsageRecord(
                                    job_id=job.id,
                                    model_id=job.model_id,
                                    provider=prov_name,
                                    model_name=eff_model_name,
                                    image_id=im.id,
                                    input_tokens=usage.input_tokens if usage else 0,
                                    output_tokens=usage.output_tokens if usage else 0,
                                    total_tokens=usage.total_tokens if usage else 0,
                                    status="error",
                                    error_message=(usage_err or err_msg)[:500],
                                )
                            )

                        self._commit_image_prediction(
                            job=job,
                            im=im,
                            preds=preds,
                            err=err_msg,
                            pp_cfg=pp_cfg,
                            diag_counts=diag_counts,
                            auto_register_classes=auto_register_classes,
                            refinement_model_id=refinement_model_id,
                        )
                        self.job_repo.update(job)
                        if progress_cb is not None:
                            progress_cb(
                                job.processed_images,
                                job.total_images,
                                f"{prov_name.upper()} Vision: {job.processed_images}/{job.total_images} images",
                            )
            else:
                for start in range(0, len(pending_items), batch_size):
                    if token is not None:
                        self._check_pause_or_cancel(job, token)

                    batch_items = pending_items[start : start + batch_size]
                    batch_records: list[ImageRecord] = []
                    for it in batch_items:
                        im = self.image_repo.get(it.image_id)
                        if im is not None:
                            batch_records.append(im)

                    min_conf = min(
                        [pp_cfg.default_confidence] + list(pp_cfg.per_class_confidence.values())
                    )
                    batch_results = self.inference_engine.predict_batch_records(
                        model_id=job.model_id,
                        image_records=batch_records,
                        expected_task=pass1_task,
                        conf=max(0.01, min_conf * 0.8),
                        iou=pp_cfg.nms_iou_threshold,
                    )

                    for im in batch_records:
                        preds, err = batch_results.get(im.id, (None, "Missing prediction result"))
                        self._commit_image_prediction(
                            job=job,
                            im=im,
                            preds=preds,
                            err=err,
                            pp_cfg=pp_cfg,
                            diag_counts=diag_counts,
                            auto_register_classes=auto_register_classes,
                            refinement_model_id=refinement_model_id,
                        )

                    self.job_repo.update(job)
                    if progress_cb is not None:
                        progress_cb(
                            job.processed_images,
                            job.total_images,
                            f"Inference: {job.processed_images}/{job.total_images} images",
                        )

            # ── Pass 2: Optional SAM2 / MobileSAM Mask Refinement ───────────────
            if refinement_model_id:
                # Unload primary detector first to keep 8 GB RAM headroom for SAM2
                self.inference_engine.unload_all()
                all_items = self.job_repo.list_items(job.id)
                to_refine = [it for it in all_items if it.status == "inferred"]

                for idx, it in enumerate(to_refine, start=1):
                    if token is not None:
                        self._check_pause_or_cancel(job, token)

                    im = self.image_repo.get(it.image_id)
                    if im is None:
                        self.job_repo.mark_item(job.id, it.image_id, "done", it.detections_count)
                        continue

                    bgr = load_image_bgr(Path(im.file_path))
                    if bgr is None:
                        self.job_repo.mark_item(job.id, im.id, "done", it.detections_count)
                        continue

                    anns = [
                        a
                        for a in self.ann_repo.list_by_image(im.id, include_deleted=False)
                        if a.job_id == job.id and a.bbox
                    ]
                    if anns:
                        refined_n = self.refinement_engine.refine_annotations_on_image(
                            image_bgr=bgr,
                            project_id=im.project_id,
                            image_id=im.id,
                            annotations=anns,
                            sam_model_id=refinement_model_id,
                            simplify_epsilon=simplify_eps,
                            save_masks=True,
                        )
                        for a in anns:
                            if a.polygon:
                                if a.provider_type == ProviderType.GPT.value:
                                    a.provider_type = ProviderType.GPT_SAM2.value
                                elif a.provider_type == ProviderType.YOLO.value:
                                    a.provider_type = ProviderType.SAM2_REFINED.value
                                a.metadata = {
                                    **dict(a.metadata or {}),
                                    "mask_source": "sam2_refined",
                                    "segmentation_provider": "sam2",
                                }
                            self.ann_repo.update(a)
                        diag_counts["refined_annotations"] += refined_n

                    self.job_repo.mark_item(job.id, im.id, "done", it.detections_count)
                    if progress_cb is not None:
                        progress_cb(idx, len(to_refine), f"SAM Refining: {idx}/{len(to_refine)}")

            elapsed = round(time.perf_counter() - t0, 2)
            job.status = JobStatus.COMPLETED.value
            job.finished_at = utc_now_iso()
            job.report = self._build_report(job, diag_counts, elapsed)
            self.job_repo.update(job)
            self._save_report_file(job)
            return job

        except JobCancelledError:
            job.status = JobStatus.CANCELLED.value
            job.finished_at = utc_now_iso()
            job.report = self._build_report(job, diag_counts, round(time.perf_counter() - t0, 2))
            self.job_repo.update(job)
            raise
        except Exception as exc:
            logger.exception("Annotation job %s failed: %s", job.id, exc)
            job.status = JobStatus.FAILED.value
            job.error_message = str(exc)
            job.finished_at = utc_now_iso()
            job.report = self._build_report(job, diag_counts, round(time.perf_counter() - t0, 2))
            self.job_repo.update(job)
            raise
        finally:
            if self.app_config.unload_model_after_job:
                self.inference_engine.unload_all()
                self.refinement_engine.unload()

    def _check_pause_or_cancel(self, job: AnnotationJob, token: CancellationToken) -> None:
        if token.is_paused:
            job.status = JobStatus.PAUSED.value
            self.job_repo.update(job)
        token.check_point()
        if job.status != JobStatus.RUNNING.value:
            job.status = JobStatus.RUNNING.value
            self.job_repo.update(job)

    def _commit_image_prediction(
        self,
        job: AnnotationJob,
        im: ImageRecord,
        preds: list[NormalizedAnnotation] | None,
        err: str | None,
        pp_cfg: PostProcessConfig,
        diag_counts: dict[str, Any],
        auto_register_classes: bool,
        refinement_model_id: str | None,
    ) -> None:
        if err is not None or preds is None:
            self.job_repo.mark_item(job.id, im.id, "failed", 0, err or "Failed")
            self.image_repo.update_status(im.id, ImageStatus.FAILED.value, err or "Failed")
            job.failed_images += 1
            job.processed_images += 1
            diag_counts["errors"].append({"image": im.file_name, "error": err or "Failed"})
            return

        pp_res = self.post_processor.process(preds, im.width, im.height, pp_cfg)
        diag_counts["dropped_low_confidence"] += pp_res.dropped_low_confidence
        diag_counts["dropped_nms"] += pp_res.dropped_nms
        diag_counts["dropped_duplicates"] += pp_res.dropped_duplicates
        diag_counts["dropped_invalid"] += pp_res.dropped_invalid

        if not pp_res.accepted:
            self.job_repo.mark_item(job.id, im.id, "empty", 0)
            self.image_repo.update_status(im.id, ImageStatus.EMPTY.value)
            job.empty_images += 1
            job.processed_images += 1
            return

        ann_records = self._to_annotation_records(
            predictions=pp_res.accepted,
            image=im,
            job_id=job.id,
            auto_register_classes=auto_register_classes,
        )
        self.ann_repo.bulk_insert(ann_records)
        self.image_repo.update_status(im.id, ImageStatus.AI_PENDING.value)
        item_status = "inferred" if refinement_model_id else "done"
        self.job_repo.mark_item(job.id, im.id, item_status, len(ann_records))
        job.annotations_created += len(ann_records)
        job.processed_images += 1

    def _to_annotation_records(
        self,
        predictions: list[NormalizedAnnotation],
        image: ImageRecord,
        job_id: str,
        auto_register_classes: bool,
    ) -> list[AnnotationRecord]:
        existing_classes = {c.name.lower(): c for c in self.cls_repo.list_by_project(image.project_id)}
        out: list[AnnotationRecord] = []

        for pred in predictions:
            cname = pred.class_name.strip() or f"class_{pred.class_id}"
            cls_def = existing_classes.get(cname.lower())
            if cls_def is None:
                if not auto_register_classes:
                    continue
                cls_def = self.class_manager.add_class(image.project_id, cname)
                existing_classes[cname.lower()] = cls_def

            out.append(
                AnnotationRecord(
                    image_id=image.id,
                    project_id=image.project_id,
                    job_id=job_id,
                    class_id=cls_def.id if cls_def else None,
                    class_index=cls_def.class_index if cls_def else pred.class_id,
                    class_name=cls_def.name if cls_def else cname,
                    task_type=pred.task_type.value,
                    confidence=pred.confidence,
                    bbox=pred.bbox,
                    polygon=pred.polygon,
                    mask_path=pred.mask_ref or "",
                    keypoints=pred.keypoints,
                    obb=pred.obb,
                    model_source=pred.model_source,
                    source=pred.source.value,
                    provider_type=pred.provider_type,
                    review_status=pred.review_status.value,  # PENDING_REVIEW for GPT, AI_GENERATED for YOLO
                    metadata=dict(pred.metadata or {}),
                    predicted_at=pred.predicted_at,
                )
            )
        return out

    def _build_report(self, job: AnnotationJob, diag: dict[str, Any], duration_sec: float) -> dict[str, Any]:
        api_totals = self.gpt_cost_tracker.get_job_totals(job.id)
        report = {
            "job_id": job.id,
            "status": job.status,
            "total_images": job.total_images,
            "processed_images": job.processed_images,
            "empty_images": job.empty_images,
            "failed_images": job.failed_images,
            "annotations_created": job.annotations_created,
            "refined_annotations": diag["refined_annotations"],
            "dropped_low_confidence": diag["dropped_low_confidence"],
            "dropped_nms": diag["dropped_nms"],
            "dropped_duplicates": diag["dropped_duplicates"],
            "dropped_invalid": diag["dropped_invalid"],
            "duration_seconds": duration_sec,
            "errors": diag["errors"][:100],
        }
        if api_totals.get("requests", 0) > 0:
            report["api_usage"] = api_totals
        return report

    def _save_report_file(self, job: AnnotationJob) -> None:
        report_path = self.app_config.logs_dir / f"job_{job.id}_report.json"
        atomic_write_text(report_path, json.dumps(job.report, indent=2))
