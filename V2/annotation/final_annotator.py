"""Resumable Final Auto-Annotation batch runner with per-image failure tracking for V2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

from annotation.intelligence import AnnotationIntelligenceEngine, AnnotationPipelineConfig
from config.settings import V2Config
from core.database import V2Database
from core.exceptions import JobCancelledError, ValidationError
from core.image_io import atomic_write_json
from core.types import ImageStatus, JobStatus, new_uuid, utc_now_iso
from core.workers import CancellationToken
from dataset.importer import DatasetManager


@dataclass(slots=True)
class FinalAnnotationJobSummary:
    job_id: str
    status: str
    total_images: int
    completed_images: int
    failed_images: int
    annotations_created: int
    failures: dict[str, str] = field(default_factory=dict)
    checkpoint_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FinalAutoAnnotator:
    """Runs YOLO + SAM on remaining unannotated/pending images with crash/cancel resume."""

    def __init__(
        self,
        db: V2Database,
        config: V2Config,
        intelligence: AnnotationIntelligenceEngine,
    ) -> None:
        self.db = db
        self.config = config
        self.intelligence = intelligence
        self.datasets = DatasetManager(db, config)

    def create_or_run(
        self,
        *,
        project_id: str,
        dataset_id: str,
        yolo_weights: Path,
        sam_weights: Path | None = None,
        pipeline_cfg: AnnotationPipelineConfig | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> FinalAnnotationJobSummary:
        cfg = pipeline_cfg or AnnotationPipelineConfig()
        images = self.datasets.list_images(dataset_id, include_corrupt=False)
        eligible = [
            im for im in images
            if im.annotation_status not in {ImageStatus.APPROVED.value, ImageStatus.CORRECTED.value, ImageStatus.REJECTED.value}
        ]
        job_id = new_uuid()
        now = utc_now_iso()
        ckpt_path = self.config.projects_dir / project_id / "jobs" / f"final_{job_id[:8]}.checkpoint.json"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_payload = {
            "yolo_weights": str(Path(yolo_weights).resolve()),
            "sam_weights": str(Path(sam_weights).resolve()) if sam_weights else "",
            "task_type": cfg.task_type,
            "conf_threshold": cfg.conf_threshold,
            "iou_threshold": cfg.iou_threshold,
            "imgsz": cfg.imgsz,
            "device": cfg.device,
            "batch_size": cfg.batch_size,
            "auto_approve_high_confidence": cfg.auto_approve_high_confidence,
        }
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, project_id, dataset_id, job_type, status, total_items,
                    completed_items, failed_items, config_json, checkpoint_path, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?)
                """,
                (
                    job_id, project_id, dataset_id, "final_auto_annotate", JobStatus.QUEUED.value,
                    len(eligible), json.dumps(cfg_payload), str(ckpt_path), now, now,
                ),
            )
            conn.executemany(
                "INSERT INTO job_items (id, job_id, image_id, status, detections_count, error_message, updated_at) VALUES (?, ?, ?, 'pending', 0, '', ?)",
                [(new_uuid(), job_id, im.id, now) for im in eligible],
            )
        return self.resume_job(job_id, pipeline_cfg=cfg, progress_cb=progress_cb, token=token)

    def resume_job(
        self,
        job_id: str,
        *,
        pipeline_cfg: AnnotationPipelineConfig | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> FinalAnnotationJobSummary:
        row = self.db.query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            raise ValidationError(f"Job '{job_id}' not found.")

        project_id = str(row["project_id"])
        dataset_id = str(row["dataset_id"])
        ckpt_path = Path(str(row["checkpoint_path"]))
        cfg_raw = json.loads(str(row["config_json"] or "{}"))
        yolo_weights = Path(cfg_raw["yolo_weights"])
        sam_weights = Path(cfg_raw["sam_weights"]) if cfg_raw.get("sam_weights") else None
        cfg = pipeline_cfg or AnnotationPipelineConfig(
            task_type=cfg_raw.get("task_type", "segmentation"),
            conf_threshold=float(cfg_raw.get("conf_threshold", 0.25)),
            iou_threshold=float(cfg_raw.get("iou_threshold", 0.45)),
            imgsz=int(cfg_raw.get("imgsz", 640)),
            device=str(cfg_raw.get("device", "auto")),
            batch_size=int(cfg_raw.get("batch_size", 4)),
            auto_approve_high_confidence=bool(cfg_raw.get("auto_approve_high_confidence", False)),
        )

        token = token or CancellationToken()
        self.db.execute("UPDATE jobs SET status = ?, updated_at = ? WHERE id = ?", (JobStatus.RUNNING.value, utc_now_iso(), job_id))

        pending_rows = self.db.query_all(
            "SELECT image_id FROM job_items WHERE job_id = ? AND status != 'completed'",
            (job_id,),
        )
        pending_ids = [str(r["image_id"]) for r in pending_rows]

        completed_rows = self.db.query_all(
            "SELECT image_id, detections_count FROM job_items WHERE job_id = ? AND status = 'completed'",
            (job_id,),
        )
        completed_count = len(completed_rows)
        total_created = sum(int(r["detections_count"]) for r in completed_rows)
        failures: dict[str, str] = {}
        total_items = int(row["total_items"])
        batch_size = max(1, int(cfg.batch_size))

        try:
            for idx in range(0, len(pending_ids), batch_size):
                token.check_point()
                chunk = pending_ids[idx : idx + batch_size]
                batch_rep = self.intelligence.annotate_images(
                    project_id=project_id,
                    dataset_id=dataset_id,
                    yolo_weights=yolo_weights,
                    sam_weights=sam_weights,
                    image_ids=chunk,
                    pipeline_cfg=cfg,
                    job_id=job_id,
                    token=token,
                )
                now = utc_now_iso()
                with self.db.transaction() as conn:
                    for item in batch_rep.image_summaries:
                        if item.error:
                            failures[item.image_id] = item.error
                            conn.execute(
                                "UPDATE job_items SET status = 'failed', error_message = ?, updated_at = ? WHERE job_id = ? AND image_id = ?",
                                (item.error, now, job_id, item.image_id),
                            )
                        else:
                            completed_count += 1
                            total_created += item.saved_annotations
                            conn.execute(
                                "UPDATE job_items SET status = 'completed', detections_count = ?, error_message = '', updated_at = ? WHERE job_id = ? AND image_id = ?",
                                (item.saved_annotations, now, job_id, item.image_id),
                            )
                atomic_write_json(
                    ckpt_path,
                    {
                        "job_id": job_id,
                        "completed_items": completed_count,
                        "failed_items": len(failures),
                        "failures": failures,
                        "updated_at": now,
                    },
                )
                self.db.execute(
                    "UPDATE jobs SET completed_items = ?, failed_items = ?, updated_at = ? WHERE id = ?",
                    (completed_count, len(failures), now, job_id),
                )
                if progress_cb:
                    progress_cb(completed_count + len(failures), total_items, f"Final annotation {completed_count}/{total_items}")

            final_status = JobStatus.FAILED.value if failures else JobStatus.COMPLETED.value
            summary = FinalAnnotationJobSummary(
                job_id=job_id,
                status=final_status,
                total_images=total_items,
                completed_images=completed_count,
                failed_images=len(failures),
                annotations_created=total_created,
                failures=failures,
                checkpoint_path=str(ckpt_path),
            )
            self.db.execute(
                "UPDATE jobs SET status = ?, report_json = ?, updated_at = ? WHERE id = ?",
                (final_status, json.dumps(summary.to_dict()), utc_now_iso(), job_id),
            )
            return summary
        except JobCancelledError:
            self.db.execute(
                "UPDATE jobs SET status = ?, updated_at = ? WHERE id = ?",
                (JobStatus.CANCELLED.value, utc_now_iso(), job_id),
            )
            raise
        except Exception as exc:
            self.db.execute(
                "UPDATE jobs SET status = ?, error_message = ?, updated_at = ? WHERE id = ?",
                (JobStatus.FAILED.value, str(exc), utc_now_iso(), job_id),
            )
            raise

    def list_jobs(self, project_id: str) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT * FROM jobs WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        )
        return [
            {
                "id": str(r["id"]),
                "dataset_id": str(r["dataset_id"]),
                "job_type": str(r["job_type"]),
                "status": str(r["status"]),
                "total_items": int(r["total_items"]),
                "completed_items": int(r["completed_items"]),
                "failed_items": int(r["failed_items"]),
                "checkpoint_path": str(r["checkpoint_path"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]
