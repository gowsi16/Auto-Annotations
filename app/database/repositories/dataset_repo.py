"""Repositories for datasets and image records."""

from __future__ import annotations

import json

from app.core.annotation_types import utc_now_iso
from app.database.connection import DatabaseManager
from app.database.models import Dataset, ImageRecord


class DatasetRepository:
    """CRUD operations for imported dataset versions."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(self, dataset: Dataset) -> Dataset:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    id, project_id, name, source_path, managed_path, source_type,
                    role, version, image_count, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    dataset.id,
                    dataset.project_id,
                    dataset.name,
                    dataset.source_path,
                    dataset.managed_path,
                    dataset.source_type,
                    dataset.role,
                    dataset.version,
                    dataset.image_count,
                    json.dumps(dataset.metadata),
                    dataset.created_at,
                    dataset.updated_at,
                ),
            )
        return dataset

    def get(self, dataset_id: str) -> Dataset | None:
        row = self.db.query_one("SELECT * FROM datasets WHERE id = ?;", (dataset_id,))
        return Dataset.from_row(row) if row else None

    def list_by_project(self, project_id: str, role: str | None = None) -> list[Dataset]:
        if role:
            rows = self.db.query_all(
                "SELECT * FROM datasets WHERE project_id = ? AND role = ? ORDER BY created_at DESC;",
                (project_id, role),
            )
        else:
            rows = self.db.query_all(
                "SELECT * FROM datasets WHERE project_id = ? ORDER BY created_at DESC;",
                (project_id,),
            )
        return [Dataset.from_row(r) for r in rows]

    def update(self, dataset: Dataset) -> Dataset:
        dataset.updated_at = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE datasets
                SET name = ?, source_path = ?, managed_path = ?, source_type = ?,
                    role = ?, version = ?, image_count = ?, metadata_json = ?, updated_at = ?
                WHERE id = ?;
                """,
                (
                    dataset.name,
                    dataset.source_path,
                    dataset.managed_path,
                    dataset.source_type,
                    dataset.role,
                    dataset.version,
                    dataset.image_count,
                    json.dumps(dataset.metadata),
                    dataset.updated_at,
                    dataset.id,
                ),
            )
        return dataset

    def update_role(self, dataset_id: str, role: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE datasets SET role = ?, updated_at = ? WHERE id = ?;",
                (role, utc_now_iso(), dataset_id),
            )

    def annotation_count(self, dataset_id: str) -> int:
        row = self.db.query_one(
            """
            SELECT COUNT(*) AS c
            FROM annotations a
            JOIN images i ON i.id = a.image_id
            WHERE i.dataset_id = ? AND a.is_deleted = 0 AND a.review_status != 'rejected';
            """,
            (dataset_id,),
        )
        return int(row["c"]) if row else 0

    def class_count(self, dataset_id: str) -> int:
        row = self.db.query_one(
            """
            SELECT COUNT(DISTINCT LOWER(a.class_name)) AS c
            FROM annotations a
            JOIN images i ON i.id = a.image_id
            WHERE i.dataset_id = ? AND a.is_deleted = 0 AND a.review_status != 'rejected' AND a.class_name != '';
            """,
            (dataset_id,),
        )
        return int(row["c"]) if row else 0

    def delete(self, dataset_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM datasets WHERE id = ?;", (dataset_id,))

    def next_version(self, project_id: str) -> int:
        row = self.db.query_one(
            "SELECT COALESCE(MAX(version), 0) + 1 AS nxt FROM datasets WHERE project_id = ?;",
            (project_id,),
        )
        return int(row["nxt"]) if row else 1


class ImageRepository:
    """CRUD and batch queries for dataset images."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def bulk_insert(self, images: list[ImageRecord]) -> None:
        if not images:
            return
        with self.db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO images (
                    id, dataset_id, project_id, file_name, file_path, relative_path,
                    width, height, channels, sha256, dhash, split, annotation_status,
                    is_corrupt, is_reference, is_verified_ground_truth,
                    error_message, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        im.id,
                        im.dataset_id,
                        im.project_id,
                        im.file_name,
                        im.file_path,
                        im.relative_path,
                        im.width,
                        im.height,
                        im.channels,
                        im.sha256,
                        im.dhash,
                        im.split,
                        im.annotation_status,
                        int(im.is_corrupt),
                        int(im.is_reference),
                        int(im.is_verified_ground_truth),
                        im.error_message,
                        json.dumps(im.metadata),
                        im.created_at,
                        im.updated_at,
                    )
                    for im in images
                ],
            )

    def get(self, image_id: str) -> ImageRecord | None:
        row = self.db.query_one("SELECT * FROM images WHERE id = ?;", (image_id,))
        return ImageRecord.from_row(row) if row else None

    def list_by_dataset(
        self,
        dataset_id: str,
        status: str | None = None,
        split: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ImageRecord]:
        sql = "SELECT * FROM images WHERE dataset_id = ?"
        params: list[object] = [dataset_id]
        if status:
            sql += " AND annotation_status = ?"
            params.append(status)
        if split:
            sql += " AND split = ?"
            params.append(split)
        sql += " ORDER BY relative_path ASC, file_name ASC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        sql += ";"
        return [ImageRecord.from_row(r) for r in self.db.query_all(sql, tuple(params))]

    def list_by_project(self, project_id: str, status: str | None = None) -> list[ImageRecord]:
        sql = "SELECT * FROM images WHERE project_id = ?"
        params: list[object] = [project_id]
        if status:
            sql += " AND annotation_status = ?"
            params.append(status)
        sql += " ORDER BY created_at ASC, file_name ASC;"
        return [ImageRecord.from_row(r) for r in self.db.query_all(sql, tuple(params))]

    def update_status(self, image_id: str, status: str, error_message: str = "") -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE images SET annotation_status = ?, error_message = ?, updated_at = ? WHERE id = ?;",
                (status, error_message, utc_now_iso(), image_id),
            )

    def update_metadata(self, image_id: str, metadata: dict[str, object]) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE images SET metadata_json = ?, updated_at = ? WHERE id = ?;",
                (json.dumps(metadata), utc_now_iso(), image_id),
            )

    def set_reference_flags(self, image_ids: list[str], is_reference: bool) -> None:
        if not image_ids:
            return
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.executemany(
                "UPDATE images SET is_reference = ?, updated_at = ? WHERE id = ?;",
                [(int(is_reference), now, iid) for iid in image_ids],
            )

    def set_verified_ground_truth(self, image_id: str, is_verified: bool, annotation_status: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE images
                SET is_verified_ground_truth = ?, is_reference = CASE WHEN ? = 1 THEN 1 ELSE is_reference END,
                    annotation_status = ?, updated_at = ?
                WHERE id = ?;
                """,
                (int(is_verified), int(is_verified), annotation_status, utc_now_iso(), image_id),
            )

    def list_reference_images(self, dataset_id: str, verified_only: bool = False) -> list[ImageRecord]:
        sql = "SELECT * FROM images WHERE dataset_id = ? AND is_reference = 1"
        if verified_only:
            sql += " AND is_verified_ground_truth = 1"
        sql += " ORDER BY relative_path ASC, file_name ASC;"
        return [ImageRecord.from_row(r) for r in self.db.query_all(sql, (dataset_id,))]

    def update_splits(self, image_splits: list[tuple[str, str]]) -> None:
        """Batch update image split assignments as [(split, image_id), ...]."""
        if not image_splits:
            return
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.executemany(
                "UPDATE images SET split = ?, updated_at = ? WHERE id = ?;",
                [(split, now, image_id) for split, image_id in image_splits],
            )

    def count_all(self) -> int:
        row = self.db.query_one("SELECT COUNT(*) AS c FROM images;")
        return int(row["c"]) if row else 0

    def count_reference_images(self, project_id: str | None = None) -> int:
        if project_id:
            row = self.db.query_one(
                """
                SELECT COUNT(DISTINCT i.id) AS c
                FROM images i
                LEFT JOIN datasets d ON d.id = i.dataset_id
                WHERE i.project_id = ? AND (i.is_reference = 1 OR d.role = 'reference');
                """,
                (project_id,),
            )
        else:
            row = self.db.query_one(
                """
                SELECT COUNT(DISTINCT i.id) AS c
                FROM images i
                LEFT JOIN datasets d ON d.id = i.dataset_id
                WHERE i.is_reference = 1 OR d.role = 'reference';
                """
            )
        return int(row["c"]) if row else 0

    def count_target_images(self, project_id: str | None = None) -> int:
        if project_id:
            row = self.db.query_one(
                """
                SELECT COUNT(DISTINCT i.id) AS c
                FROM images i
                LEFT JOIN datasets d ON d.id = i.dataset_id
                WHERE i.project_id = ? AND i.is_reference = 0 AND COALESCE(d.role, 'target') = 'target';
                """,
                (project_id,),
            )
        else:
            row = self.db.query_one(
                """
                SELECT COUNT(DISTINCT i.id) AS c
                FROM images i
                LEFT JOIN datasets d ON d.id = i.dataset_id
                WHERE i.is_reference = 0 AND COALESCE(d.role, 'target') = 'target';
                """
            )
        return int(row["c"]) if row else 0

    def count_annotated(self) -> int:
        row = self.db.query_one(
            """
            SELECT COUNT(DISTINCT image_id) AS c
            FROM annotations
            WHERE is_deleted = 0 AND review_status != 'rejected';
            """
        )
        return int(row["c"]) if row else 0

    def count_pending_review(self) -> int:
        row = self.db.query_one(
            """
            SELECT COUNT(DISTINCT image_id) AS c
            FROM annotations
            WHERE is_deleted = 0 AND review_status IN ('ai_generated', 'pending_review');
            """
        )
        return int(row["c"]) if row else 0
