"""Repositories for annotation records and review audit history."""

from __future__ import annotations

import json
from contextlib import nullcontext
from sqlite3 import Connection

from app.core.annotation_types import utc_now_iso
from app.database.connection import DatabaseManager
from app.database.models import AnnotationRecord, ReviewAction


class AnnotationRepository:
    """CRUD operations for persisted annotations."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(self, annotation: AnnotationRecord) -> AnnotationRecord:
        self.bulk_insert([annotation])
        return annotation

    def bulk_insert(self, annotations: list[AnnotationRecord], connection: Connection | None = None) -> None:
        if not annotations:
            return
        with (self.db.transaction() if connection is None else nullcontext(connection)) as conn:
            conn.executemany(
                """
                INSERT INTO annotations (
                    id, image_id, project_id, job_id, class_id, class_index, class_name,
                    task_type, confidence, bbox_json, polygon_json, mask_path,
                    keypoints_json, obb_json, model_source, source, provider_type, review_status,
                    is_ground_truth, is_deleted, version, metadata_json, predicted_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        a.id,
                        a.image_id,
                        a.project_id,
                        a.job_id,
                        a.class_id,
                        a.class_index,
                        a.class_name,
                        a.task_type,
                        a.confidence,
                        json.dumps(a.bbox) if a.bbox is not None else None,
                        json.dumps(a.polygon) if a.polygon is not None else None,
                        a.mask_path,
                        json.dumps(a.keypoints) if a.keypoints is not None else None,
                        json.dumps(a.obb) if a.obb is not None else None,
                        a.model_source,
                        a.source,
                        a.provider_type,
                        a.review_status,
                        int(a.is_ground_truth),
                        int(a.is_deleted),
                        a.version,
                        json.dumps(a.metadata),
                        a.predicted_at,
                        a.created_at,
                        a.updated_at,
                    )
                    for a in annotations
                ],
            )

    def replace_ai_predictions(self, image_id, annotations, *, replace_unreviewed):
        """Persist a prediction batch and image status atomically, preserving review decisions."""
        now = utc_now_iso()
        with self.db.transaction() as conn:
            image = conn.execute(
                "SELECT annotation_status,is_verified_ground_truth FROM images WHERE id=?", (image_id,)
            ).fetchone()
            if image is None or image["is_verified_ground_truth"] or image["annotation_status"] in {"approved", "rejected"}:
                return False
            if replace_unreviewed:
                conn.execute(
                    """UPDATE annotations SET is_deleted=1, updated_at=? WHERE image_id=?
                       AND is_deleted=0 AND source='ai' AND review_status IN ('pending_review','ai_generated')""",
                    (now, image_id),
                )
            self.bulk_insert(annotations, connection=conn)
            decisions = {row[0] for row in conn.execute(
                "SELECT DISTINCT review_status FROM annotations WHERE image_id=? AND is_deleted=0", (image_id,)
            )}
            pending = decisions.intersection({"pending_review", "ai_generated"})
            if pending:
                status = "in_review" if decisions - pending else "ai_pending"
            elif decisions:
                status = "rejected" if decisions == {"rejected"} else "approved"
            else:
                status = "empty"
            conn.execute(
                "UPDATE images SET annotation_status=?, error_message='', updated_at=? WHERE id=?",
                (status, now, image_id),
            )
            return True

    def get(self, annotation_id: str) -> AnnotationRecord | None:
        row = self.db.query_one("SELECT * FROM annotations WHERE id = ?;", (annotation_id,))
        return AnnotationRecord.from_row(row) if row else None

    def list_by_image(self, image_id: str, include_deleted: bool = False) -> list[AnnotationRecord]:
        sql = "SELECT * FROM annotations WHERE image_id = ?"
        if not include_deleted:
            sql += " AND is_deleted = 0"
        sql += " ORDER BY created_at ASC;"
        return [AnnotationRecord.from_row(r) for r in self.db.query_all(sql, (image_id,))]

    def list_by_project(
        self,
        project_id: str,
        review_statuses: list[str] | None = None,
        include_deleted: bool = False,
    ) -> list[AnnotationRecord]:
        sql = "SELECT * FROM annotations WHERE project_id = ?"
        params: list[object] = [project_id]
        if not include_deleted:
            sql += " AND is_deleted = 0"
        if review_statuses:
            placeholders = ",".join("?" for _ in review_statuses)
            sql += f" AND review_status IN ({placeholders})"
            params.extend(review_statuses)
        sql += " ORDER BY created_at ASC;"
        return [AnnotationRecord.from_row(r) for r in self.db.query_all(sql, tuple(params))]

    def update(self, annotation: AnnotationRecord) -> AnnotationRecord:
        annotation.updated_at = utc_now_iso()
        annotation.version += 1
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE annotations
                SET class_id = ?, class_index = ?, class_name = ?, task_type = ?,
                    confidence = ?, bbox_json = ?, polygon_json = ?, mask_path = ?,
                    keypoints_json = ?, obb_json = ?, provider_type = ?, review_status = ?, is_ground_truth = ?, is_deleted = ?,
                    version = ?, metadata_json = ?, updated_at = ?
                WHERE id = ?;
                """,
                (
                    annotation.class_id,
                    annotation.class_index,
                    annotation.class_name,
                    annotation.task_type,
                    annotation.confidence,
                    json.dumps(annotation.bbox) if annotation.bbox is not None else None,
                    json.dumps(annotation.polygon) if annotation.polygon is not None else None,
                    annotation.mask_path,
                    json.dumps(annotation.keypoints) if annotation.keypoints is not None else None,
                    json.dumps(annotation.obb) if annotation.obb is not None else None,
                    annotation.provider_type,
                    annotation.review_status,
                    int(annotation.is_ground_truth),
                    int(annotation.is_deleted),
                    annotation.version,
                    json.dumps(annotation.metadata),
                    annotation.updated_at,
                    annotation.id,
                ),
            )
        return annotation

    def soft_delete(self, annotation_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE annotations SET is_deleted = 1, updated_at = ? WHERE id = ?;",
                (utc_now_iso(), annotation_id),
            )

    def restore(self, annotation_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE annotations SET is_deleted = 0, updated_at = ? WHERE id = ?;",
                (utc_now_iso(), annotation_id),
            )


class ReviewActionRepository:
    """Immutable audit log of human review actions."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def record(self, action: ReviewAction) -> ReviewAction:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO review_actions (
                    id, annotation_id, image_id, project_id, action_type,
                    previous_state_json, new_state_json, actor, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    action.id,
                    action.annotation_id,
                    action.image_id,
                    action.project_id,
                    action.action_type,
                    json.dumps(action.previous_state),
                    json.dumps(action.new_state),
                    action.actor,
                    action.created_at,
                ),
            )
        return action

    def list_by_image(self, image_id: str, limit: int = 100) -> list[ReviewAction]:
        rows = self.db.query_all(
            "SELECT * FROM review_actions WHERE image_id = ? ORDER BY created_at DESC LIMIT ?;",
            (image_id, limit),
        )
        return [ReviewAction.from_row(r) for r in rows]

    def list_by_annotation(self, annotation_id: str) -> list[ReviewAction]:
        rows = self.db.query_all(
            "SELECT * FROM review_actions WHERE annotation_id = ? ORDER BY created_at DESC;",
            (annotation_id,),
        )
        return [ReviewAction.from_row(r) for r in rows]
