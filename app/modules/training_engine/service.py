"""Training dataset preparation, YOLO training/validation, experiment comparison, and active learning."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from app.core.annotation_types import (
    ImageStatus,
    new_uuid,
    ReviewStatus,
    TaskType,
    utc_now_iso,
)
from app.core.config import AppConfig
from app.core.exceptions import AutoAnnotationsError, JobCancelledError, ValidationError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import TrainingRun
from app.database.repositories import (
    AnnotationRepository,
    DatasetRepository,
    ImageRepository,
    TrainingRunRepository,
)
from app.modules.annotation_engine.service import AnnotationEngine
from app.modules.export_engine.service import ExportEngine
from app.modules.model_adapters.ultralytics_adapter import resolve_torch_device
from app.modules.training_engine.augmenter import AugmentationConfig, augment_yolo_split_directory
from app.workers.base_worker import CancellationToken

logger = get_logger("modules.training_engine")


@dataclass(slots=True)
class UncertainSample:
    """Image scored for active learning prioritization."""

    image_id: str
    file_name: str
    annotation_status: str
    uncertainty_score: float
    min_confidence: float | None
    annotation_count: int
    reason: str


class TrainingEngine:
    """Independent training preparation, experiment tracking, active learning & pseudo-labeling engine."""

    def __init__(
        self,
        db: DatabaseManager,
        app_config: AppConfig,
        export_engine: ExportEngine,
        annotation_engine: AnnotationEngine | None = None,
    ) -> None:
        self.db = db
        self.app_config = app_config
        self.export_engine = export_engine
        self.annotation_engine = annotation_engine
        self.run_repo = TrainingRunRepository(db)
        self.dataset_repo = DatasetRepository(db)
        self.image_repo = ImageRepository(db)
        self.ann_repo = AnnotationRepository(db)

    def prepare_training_dataset(
        self,
        project_id: str,
        dataset_id: str,
        task_type: str = TaskType.DETECTION.value,
        trusted_statuses: list[str] | None = None,
        augment_cfg: AugmentationConfig | None = None,
        split_ratios: tuple[float, float, float] = (0.8, 0.2, 0.0),
        only_verified_reference: bool = False,
    ) -> tuple[Path, dict[str, Any]]:
        """Build a clean training-ready YOLO dataset from human-approved annotations (or verified reference GT only)."""
        ds = self.dataset_repo.get(dataset_id)
        if ds is None:
            raise ValidationError(f"Dataset '{dataset_id}' not found.")

        fmt = "yolo_segmentation" if task_type == TaskType.SEGMENTATION.value else "yolo_detection"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = self.app_config.exports_dir / "training_datasets" / f"{ds.name}_{stamp}_{new_uuid()}"

        image_ids: set[str] | None = None
        if only_verified_reference:
            ref_imgs = self.image_repo.list_reference_images(dataset_id, verified_only=True)
            if not ref_imgs:
                raise ValidationError(
                    "No Verified Ground Truth reference images found. Mark completed reference images as Verified Ground Truth first."
                )
            image_ids = {im.id for im in ref_imgs}
            statuses = [ReviewStatus.VERIFIED_GROUND_TRUTH.value]
        else:
            statuses = trusted_statuses or [
                ReviewStatus.APPROVED.value,
                ReviewStatus.CORRECTED.value,
                ReviewStatus.MANUAL.value,
                ReviewStatus.VERIFIED_GROUND_TRUTH.value,
            ]

        _rec, report = self.export_engine.export_dataset(
            project_id=project_id,
            dataset_id=dataset_id,
            format_name=fmt,
            output_dir=out_dir,
            trusted_statuses=statuses,
            create_zip=False,
            split_ratios=split_ratios,
            image_ids=image_ids,
            only_ground_truth=only_verified_reference,
        )

        augmented_count = 0
        if augment_cfg is not None:
            augmented_count = augment_yolo_split_directory(
                out_dir,
                split="train",
                task_type=task_type,
                cfg=augment_cfg,
            )

        info = {
            "data_yaml": str(out_dir / "data.yaml"),
            "output_dir": str(out_dir),
            "exported_images": report.exported_images,
            "exported_annotations": report.exported_annotations,
            "augmented_train_images": augmented_count,
            "trusted_statuses": statuses,
        }
        return out_dir / "data.yaml", info

    def start_yolo_training(
        self,
        project_id: str,
        dataset_id: str,
        run_name: str,
        base_model_path: Path,
        task_type: str = TaskType.DETECTION.value,
        epochs: int = 10,
        imgsz: int = 640,
        batch: int = 4,
        device: str = "auto",
        augment_cfg: AugmentationConfig | None = None,
        only_verified_reference: bool = False,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
        data_yaml: Path | None = None,
        workers: int = 0,
        learning_rate: float = 0.01,
        optimizer: str = "auto",
        patience: int = 50,
        save_period: int = -1,
        copy_paste: float = 0.0,
    ) -> TrainingRun:
        """Prepare trusted dataset and run Ultralytics YOLO training with experiment tracking."""
        if not Path(base_model_path).exists():
            raise ValidationError(f"Base model weights not found: {base_model_path}")

        ds = self.dataset_repo.get(dataset_id)
        if ds is None or ds.project_id != project_id:
            raise ValidationError(f"Dataset '{dataset_id}' not found.")

        token = token or CancellationToken()
        token.check_point()
        prep_info = {}
        if data_yaml is None:
            data_yaml, prep_info = self.prepare_training_dataset(
                project_id=project_id,
                dataset_id=dataset_id,
                task_type=task_type,
                augment_cfg=augment_cfg,
                only_verified_reference=only_verified_reference,
            )
        elif not Path(data_yaml).is_file():
            raise ValidationError(f"Dataset YAML unavailable: {data_yaml}")
        if prep_info.get("exported_annotations") == 0:
            raise ValidationError(
                "No human-approved, corrected, or manual annotations exist for training. "
                "Approve annotations in Annotation Studio before training."
            )

        run = TrainingRun(
            project_id=project_id,
            dataset_id=dataset_id,
            name=run_name.strip() or f"run_{datetime.now().strftime('%H%M%S')}",
            dataset_version=ds.version,
            base_model_path=str(Path(base_model_path).resolve()),
            task_type=task_type,
            status="running",
            params={
                "epochs": epochs,
                "imgsz": imgsz,
                "batch": batch,
                "device": device,
                "data_yaml": str(data_yaml),
                "prep_info": prep_info,
                "workers": workers, "lr0": learning_rate, "optimizer": optimizer,
                "patience": patience, "save_period": save_period, "copy_paste": copy_paste,
            },
            started_at=utc_now_iso(),
        )
        self.run_repo.create(run)

        try:
            import gc
            from ultralytics import YOLO  # type: ignore

            eff_device = resolve_torch_device(device)
            model = YOLO(str(base_model_path))
            expected_yolo_task = "segment" if task_type == TaskType.SEGMENTATION.value else "detect"
            actual_yolo_task = str(getattr(model, "task", expected_yolo_task)).lower()
            if actual_yolo_task != expected_yolo_task:
                raise ValidationError(
                    f"Base weights '{Path(base_model_path).name}' have task '{actual_yolo_task}', "
                    f"which does not match selected training task '{task_type}'."
                )

            out_proj_dir = self.app_config.projects_dir / project_id / "training_runs"
            out_proj_dir.mkdir(parents=True, exist_ok=True)

            if progress_cb:
                progress_cb(0, epochs, f"Training '{run.name}' on {eff_device}...")

            def epoch_end(trainer):
                if progress_cb:
                    progress_cb(trainer.epoch + 1, epochs,
                                f"Epoch {trainer.epoch + 1}/{epochs} | {trainer.metrics}")
                token.check_point()

            model.add_callback("on_fit_epoch_end", epoch_end)
            model.add_callback("on_train_batch_end", lambda _trainer: token.check_point())
            results = model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                device=eff_device,
                project=str(out_proj_dir),
                name=run.id,
                exist_ok=False,
                workers=workers,
                lr0=learning_rate,
                optimizer=optimizer,
                patience=patience,
                save_period=save_period,
                copy_paste=copy_paste,
                verbose=False,
            )

            metrics = _extract_ultralytics_metrics(results)
            save_dir = Path(getattr(results, "save_dir", out_proj_dir / run.id))
            best_pt = save_dir / "weights" / "best.pt"
            last_pt = save_dir / "weights" / "last.pt"
            artifact = best_pt if best_pt.exists() else last_pt
            if not artifact.is_file():
                raise ValidationError("Training did not produce a checkpoint.")

            run.status = "completed"
            run.metrics = metrics
            run.params.update(save_dir=str(save_dir), best_checkpoint=str(best_pt),
                              last_checkpoint=str(last_pt), results_csv=str(save_dir / "results.csv"))
            run.artifact_path = str(artifact)
            run.finished_at = utc_now_iso()
            self.run_repo.update(run)
            del model
            gc.collect()
            if progress_cb:
                progress_cb(epochs, epochs, f"Training '{run.name}' completed")
            return run
        except Exception as exc:
            run.status = "cancelled" if isinstance(exc, JobCancelledError) else "failed"
            run.notes = str(exc)
            run.finished_at = utc_now_iso()
            self.run_repo.update(run)
            raise

    def validate_model_on_dataset(
        self,
        project_id: str,
        dataset_id: str,
        weights_path: Path,
        task_type: str = TaskType.DETECTION.value,
        imgsz: int = 640,
        device: str = "auto",
        data_yaml: Path | None = None,
        token: CancellationToken | None = None,
    ) -> TrainingRun:
        """Run Ultralytics model validation on trusted dataset and record comparison metrics."""
        if not Path(weights_path).exists():
            raise ValidationError(f"Model weights not found: {weights_path}")

        ds = self.dataset_repo.get(dataset_id)
        if ds is None or ds.project_id != project_id:
            raise ValidationError(f"Dataset '{dataset_id}' not found.")

        token = token or CancellationToken()
        token.check_point()
        prep_info = {}
        if data_yaml is None:
            data_yaml, prep_info = self.prepare_training_dataset(
                project_id=project_id,
                dataset_id=dataset_id,
                task_type=task_type,
            )
        if prep_info.get("exported_annotations") == 0:
            raise ValidationError("No approved/corrected annotations available for validation.")

        run = TrainingRun(
            project_id=project_id,
            dataset_id=dataset_id,
            name=f"val_{Path(weights_path).stem}_{datetime.now().strftime('%H%M%S')}",
            dataset_version=ds.version,
            base_model_path=str(Path(weights_path).resolve()),
            task_type=task_type,
            status="running",
            params={"mode": "validation", "imgsz": imgsz, "data_yaml": str(data_yaml)},
            started_at=utc_now_iso(),
        )
        self.run_repo.create(run)

        try:
            import gc
            from ultralytics import YOLO  # type: ignore

            eff_device = resolve_torch_device(device)
            model = YOLO(str(weights_path))
            expected_yolo_task = "segment" if task_type == TaskType.SEGMENTATION.value else "detect"
            actual_yolo_task = str(getattr(model, "task", expected_yolo_task)).lower()
            if actual_yolo_task != expected_yolo_task:
                raise ValidationError(
                    f"Weights '{Path(weights_path).name}' have task '{actual_yolo_task}', "
                    f"which does not match selected task '{task_type}'."
                )
            model.add_callback("on_val_batch_end", lambda _validator: token.check_point())
            output = self.app_config.projects_dir / project_id / "evaluations" / run.id
            val_res = model.val(
                data=str(data_yaml),
                imgsz=imgsz,
                device=eff_device,
                workers=0,
                verbose=False,
                plots=True,
                project=str(output.parent),
                name=output.name,
                exist_ok=False,
            )
            run.metrics = _extract_ultralytics_metrics(val_res)
            run.params["save_dir"] = str(getattr(val_res, "save_dir", output))
            run.params["speed_ms"] = getattr(val_res, "speed", {})
            for attribute in ("box", "seg"):
                metric = getattr(val_res, attribute, None)
                if metric is not None and hasattr(metric, "class_result"):
                    run.params[f"{attribute}_per_class"] = {
                        str(int(class_id)): [float(value) for value in metric.class_result(index)]
                        for index, class_id in enumerate(metric.ap_class_index)
                    }
            run.status = "validated"
            run.artifact_path = str(Path(weights_path).resolve())
            run.finished_at = utc_now_iso()
            self.run_repo.update(run)
            del model
            gc.collect()
            return run
        except Exception as exc:
            run.status = "cancelled" if isinstance(exc, JobCancelledError) else "failed"
            run.notes = str(exc)
            run.finished_at = utc_now_iso()
            self.run_repo.update(run)
            raise

    def list_experiments(self, project_id: str) -> list[TrainingRun]:
        return self.run_repo.list_by_project(project_id)

    # ── Active Learning & Iterative Pseudo-Labeling Foundations ─────────────────
    def select_uncertain_images(self, dataset_id: str, top_k: int = 25) -> list[UncertainSample]:
        """Rank images by uncertainty (low prediction confidence, ambiguous margins, or unannotated)."""
        images = [im for im in self.image_repo.list_by_dataset(dataset_id) if not im.is_corrupt]
        scored: list[UncertainSample] = []

        for im in images:
            if im.annotation_status == ImageStatus.APPROVED.value:
                continue
            anns = self.ann_repo.list_by_image(im.id, include_deleted=False)
            ai_confs = [
                float(a.confidence)
                for a in anns
                if a.confidence is not None
                and a.review_status in {ReviewStatus.AI_GENERATED.value, ReviewStatus.PENDING_REVIEW.value}
            ]

            if not anns and im.annotation_status == ImageStatus.EMPTY.value:
                scored.append(
                    UncertainSample(
                        image_id=im.id,
                        file_name=im.file_name,
                        annotation_status=im.annotation_status,
                        uncertainty_score=0.95,
                        min_confidence=None,
                        annotation_count=0,
                        reason="Zero detections (potential false negative)",
                    )
                )
            elif ai_confs:
                min_c = min(ai_confs)
                mean_c = sum(ai_confs) / len(ai_confs)
                # Highest uncertainty near 0.5 confidence or low minimum confidence
                uncertainty = round(max(1.0 - min_c, 1.0 - abs(mean_c - 0.5) * 2.0), 4)
                scored.append(
                    UncertainSample(
                        image_id=im.id,
                        file_name=im.file_name,
                        annotation_status=im.annotation_status,
                        uncertainty_score=uncertainty,
                        min_confidence=round(min_c, 4),
                        annotation_count=len(anns),
                        reason=f"Low/ambiguous AI confidence (min={min_c:.2f})",
                    )
                )
            elif im.annotation_status == ImageStatus.UNANNOTATED.value:
                scored.append(
                    UncertainSample(
                        image_id=im.id,
                        file_name=im.file_name,
                        annotation_status=im.annotation_status,
                        uncertainty_score=0.80,
                        min_confidence=None,
                        annotation_count=0,
                        reason="Unannotated sample",
                    )
                )

        scored.sort(key=lambda s: s.uncertainty_score, reverse=True)
        return scored[:top_k]

    def run_pseudo_labeling_round(
        self,
        project_id: str,
        dataset_id: str,
        model_id: str,
        task_type: str = TaskType.DETECTION.value,
        high_confidence_threshold: float = 0.75,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> dict[str, Any]:
        """Run high-confidence pseudo-labeling on unapproved images, keeping predictions AI_GENERATED for review."""
        if self.annotation_engine is None:
            raise AutoAnnotationsError("AnnotationEngine is required for pseudo-labeling.")

        job = self.annotation_engine.create_job(
            project_id=project_id,
            dataset_id=dataset_id,
            model_id=model_id,
            task_type=task_type,
            config_snapshot={
                "task_type": task_type,
                "skip_existing_approved": True,
                "confidence_thresholds": {"default": high_confidence_threshold, "per_class": {}},
                "post_processing": {"nms_enabled": True, "nms_iou_threshold": 0.45},
            },
        )
        completed = self.annotation_engine.run_job(job.id, progress_cb=progress_cb, token=token)
        return {
            "job_id": completed.id,
            "processed_images": completed.processed_images,
            "pseudo_annotations_created": completed.annotations_created,
            "confidence_threshold": high_confidence_threshold,
            "review_required": True,
        }


def _extract_ultralytics_metrics(results: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    res_dict = getattr(results, "results_dict", None)
    if isinstance(res_dict, dict):
        for k, v in res_dict.items():
            try:
                out[str(k)] = round(float(v), 5)
            except Exception:
                pass
    box = getattr(results, "box", None)
    if box is not None:
        for attr, name in (("map50", "mAP50"), ("map", "mAP50-95"), ("mp", "precision"), ("mr", "recall")):
            val = getattr(box, attr, None)
            if val is not None:
                try:
                    out.setdefault(name, round(float(val), 5))
                except Exception:
                    pass
    return out
