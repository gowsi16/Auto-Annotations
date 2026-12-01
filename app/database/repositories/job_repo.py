"""Repositories for annotation jobs, training runs, and export history."""

from __future__ import annotations

import json

from app.core.annotation_types import utc_now_iso
from app.database.connection import DatabaseManager
from app.database.models import AnnotationJob, ExportRecord, JobItem, TrainingRun


class JobRepository:
    """CRUD and checkpoint tracking for batch annotation jobs."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(self, job: AnnotationJob) -> AnnotationJob:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO annotation_jobs (
                    id, project_id, dataset_id, reference_dataset_id, pipeline_id, model_id, status,
                    total_images, processed_images, empty_images, failed_images,
                    annotations_created, config_snapshot_json, report_json,
                    error_message, created_at, started_at, finished_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    job.id,
                    job.project_id,
                    job.dataset_id,
                    job.reference_dataset_id,
                    job.pipeline_id,
                    job.model_id,
                    job.status,
                    job.total_images,
                    job.processed_images,
                    job.empty_images,
                    job.failed_images,
                    job.annotations_created,
                    json.dumps(job.config_snapshot),
                    json.dumps(job.report),
                    job.error_message,
                    job.created_at,
                    job.started_at,
                    job.finished_at,
                    job.updated_at,
                ),
            )
        return job

    def get(self, job_id: str) -> AnnotationJob | None:
        row = self.db.query_one("SELECT * FROM annotation_jobs WHERE id = ?;", (job_id,))
        return AnnotationJob.from_row(row) if row else None

    def list_recent(self, limit: int = 20, project_id: str | None = None) -> list[AnnotationJob]:
        if project_id:
            rows = self.db.query_all(
                "SELECT * FROM annotation_jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT ?;",
                (project_id, limit),
            )
        else:
            rows = self.db.query_all(
                "SELECT * FROM annotation_jobs ORDER BY created_at DESC LIMIT ?;",
                (limit,),
            )
        return [AnnotationJob.from_row(r) for r in rows]

    def count_active(self) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) AS c FROM annotation_jobs WHERE status IN ('queued', 'running', 'paused');"
        )
        return int(row["c"]) if row else 0

    def update(self, job: AnnotationJob) -> AnnotationJob:
        job.updated_at = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE annotation_jobs
                SET status = ?, total_images = ?, processed_images = ?, empty_images = ?,
                    failed_images = ?, annotations_created = ?, report_json = ?,
                    error_message = ?, started_at = ?, finished_at = ?, updated_at = ?
                WHERE id = ?;
                """,
                (
                    job.status,
                    job.total_images,
                    job.processed_images,
                    job.empty_images,
                    job.failed_images,
                    job.annotations_created,
                    json.dumps(job.report),
                    job.error_message,
                    job.started_at,
                    job.finished_at,
                    job.updated_at,
                    job.id,
                ),
            )
        return job

    def create_items(self, items: list[JobItem]) -> None:
        if not items:
            return
        with self.db.transaction() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO job_items (id, job_id, image_id, status, detections_count, error_message, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (it.id, it.job_id, it.image_id, it.status, it.detections_count, it.error_message, it.updated_at)
                    for it in items
                ],
            )

    def list_pending_items(self, job_id: str) -> list[JobItem]:
        rows = self.db.query_all(
            "SELECT * FROM job_items WHERE job_id = ? AND status = 'pending' ORDER BY rowid ASC;",
            (job_id,),
        )
        return [JobItem.from_row(r) for r in rows]

    def list_items(self, job_id: str) -> list[JobItem]:
        rows = self.db.query_all(
            "SELECT * FROM job_items WHERE job_id = ? ORDER BY rowid ASC;",
            (job_id,),
        )
        return [JobItem.from_row(r) for r in rows]

    def mark_item(self, job_id: str, image_id: str, status: str, detections_count: int = 0, error_message: str = "") -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE job_items
                SET status = ?, detections_count = ?, error_message = ?, updated_at = ?
                WHERE job_id = ? AND image_id = ?;
                """,
                (status, detections_count, error_message, utc_now_iso(), job_id, image_id),
            )


class TrainingRunRepository:
    """CRUD operations for training and experiment tracking runs."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(self, run: TrainingRun) -> TrainingRun:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO training_runs (
                    id, project_id, dataset_id, name, dataset_version, base_model_path,
                    task_type, status, params_json, metrics_json, artifact_path,
                    notes, created_at, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run.id,
                    run.project_id,
                    run.dataset_id,
                    run.name,
                    run.dataset_version,
                    run.base_model_path,
                    run.task_type,
                    run.status,
                    json.dumps(run.params),
                    json.dumps(run.metrics),
                    run.artifact_path,
                    run.notes,
                    run.created_at,
                    run.started_at,
                    run.finished_at,
                ),
            )
        return run

    def get(self, run_id: str) -> TrainingRun | None:
        row = self.db.query_one("SELECT * FROM training_runs WHERE id = ?;", (run_id,))
        return TrainingRun.from_row(row) if row else None

    def list_by_project(self, project_id: str) -> list[TrainingRun]:
        rows = self.db.query_all(
            "SELECT * FROM training_runs WHERE project_id = ? ORDER BY created_at DESC;",
            (project_id,),
        )
        return [TrainingRun.from_row(r) for r in rows]

    def update(self, run: TrainingRun) -> TrainingRun:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE training_runs
                SET status = ?, metrics_json = ?, artifact_path = ?, notes = ?,
                    started_at = ?, finished_at = ?
                WHERE id = ?;
                """,
                (
                    run.status,
                    json.dumps(run.metrics),
                    run.artifact_path,
                    run.notes,
                    run.started_at,
                    run.finished_at,
                    run.id,
                ),
            )
        return run


class ExportRepository:
    """Persistence for dataset export records and validation reports."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(self, export: ExportRecord) -> ExportRecord:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO exports (
                    id, project_id, dataset_id, format_name, output_path,
                    archive_path, split_config_json, report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    export.id,
                    export.project_id,
                    export.dataset_id,
                    export.format_name,
                    export.output_path,
                    export.archive_path,
                    json.dumps(export.split_config),
                    json.dumps(export.report),
                    export.created_at,
                ),
            )
        return export

    def list_by_project(self, project_id: str) -> list[ExportRecord]:
        rows = self.db.query_all(
            "SELECT * FROM exports WHERE project_id = ? ORDER BY created_at DESC;",
            (project_id,),
        )
        return [ExportRecord.from_row(r) for r in rows]
