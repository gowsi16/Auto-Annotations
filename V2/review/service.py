"""Human Review Studio state transitions, polygon corrections, and audit history for V2."""

from __future__ import annotations

import json
from typing import Any

from core.database import V2Database
from core.exceptions import ValidationError
from core.geometry import bbox_from_polygon, clip_bbox, clip_polygon
from core.project_service import ProjectService
from core.types import (
    AnnotationRecord,
    ConfidenceCategory,
    ImageStatus,
    ReviewStatus,
    TaskType,
    new_uuid,
    utc_now_iso,
)
from training.seed_preparer import load_annotations_by_image


class ReviewService:
    """Manages human approval, polygon/class correction, rejection, and annotation audit history."""

    def __init__(self, db: V2Database) -> None:
        self.db = db
        self.projects = ProjectService(db)

    def get_image_annotations(self, image_id: str, include_deleted: bool = False) -> list[AnnotationRecord]:
        if not include_deleted:
            return load_annotations_by_image(self.db, [image_id]).get(image_id, [])
        rows = self.db.query_all("SELECT * FROM annotations WHERE image_id = ? ORDER BY created_at ASC", (image_id,))
        return [self._row_to_ann(r) for r in rows]

    def get_annotation_history(self, image_id: str) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT * FROM annotation_history WHERE image_id = ? ORDER BY created_at DESC",
            (image_id,),
        )
        return [
            {
                "id": str(r["id"]),
                "annotation_id": str(r["annotation_id"]),
                "action_type": str(r["action_type"]),
                "previous_state": json.loads(str(r["previous_state_json"] or "{}")),
                "new_state": json.loads(str(r["new_state_json"] or "{}")),
                "actor": str(r["actor"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def approve_annotation(self, annotation_id: str, actor: str = "human") -> AnnotationRecord:
        ann = self._get_ann(annotation_id)
        prev = self._snapshot(ann)
        now = utc_now_iso()
        ann.review_status = ReviewStatus.APPROVED.value
        ann.is_ground_truth = True
        ann.updated_at = now
        self.db.execute(
            "UPDATE annotations SET review_status = ?, is_ground_truth = 1, updated_at = ? WHERE id = ?",
            (ann.review_status, now, ann.id),
        )
        self._record_history(ann.id, ann.image_id, ann.project_id, "approved", prev, self._snapshot(ann), actor)
        self._sync_image_status(ann.image_id)
        return ann

    def reject_annotation(self, annotation_id: str, actor: str = "human") -> AnnotationRecord:
        ann = self._get_ann(annotation_id)
        prev = self._snapshot(ann)
        now = utc_now_iso()
        ann.review_status = ReviewStatus.REJECTED.value
        ann.is_ground_truth = False
        ann.updated_at = now
        self.db.execute(
            "UPDATE annotations SET review_status = ?, is_ground_truth = 0, updated_at = ? WHERE id = ?",
            (ann.review_status, now, ann.id),
        )
        self._record_history(ann.id, ann.image_id, ann.project_id, "rejected", prev, self._snapshot(ann), actor)
        self._sync_image_status(ann.image_id)
        return ann

    def correct_annotation(
        self,
        annotation_id: str,
        *,
        class_name: str | None = None,
        bbox: list[float] | None = None,
        polygon: list[list[list[float]]] | None = None,
        actor: str = "human",
    ) -> AnnotationRecord:
        ann = self._get_ann(annotation_id)
        prev = self._snapshot(ann)
        img_row = self.db.query_one("SELECT width, height FROM images WHERE id = ?", (ann.image_id,))
        if img_row is None:
            raise ValidationError("Image not found for annotation.")
        w, h = int(img_row["width"]), int(img_row["height"])

        if class_name is not None and class_name.strip():
            cls_def = self.projects.add_class(ann.project_id, class_name.strip())
            ann.class_name = cls_def.name
            ann.class_index = cls_def.class_index

        if polygon is not None:
            clipped_poly = clip_polygon(polygon, w, h)
            if clipped_poly is None:
                raise ValidationError("Corrected polygon is empty or out of bounds.")
            ann.polygon = clipped_poly
            ann.bbox = bbox_from_polygon(clipped_poly)
            ann.task_type = TaskType.SEGMENTATION.value
        elif bbox is not None:
            clipped_box = clip_bbox(bbox, w, h)
            if clipped_box is None:
                raise ValidationError("Corrected bounding box is invalid.")
            ann.bbox = clipped_box

        now = utc_now_iso()
        ann.review_status = ReviewStatus.CORRECTED.value
        ann.is_ground_truth = True
        ann.updated_at = now
        self.db.execute(
            """
            UPDATE annotations
            SET class_index = ?, class_name = ?, task_type = ?, bbox_json = ?, polygon_json = ?,
                review_status = ?, is_ground_truth = 1, updated_at = ?
            WHERE id = ?
            """,
            (
                ann.class_index, ann.class_name, ann.task_type,
                json.dumps(ann.bbox) if ann.bbox else None,
                json.dumps(ann.polygon) if ann.polygon else None,
                ann.review_status, now, ann.id,
            ),
        )
        self._record_history(ann.id, ann.image_id, ann.project_id, "corrected", prev, self._snapshot(ann), actor)
        self._sync_image_status(ann.image_id)
        return ann

    def add_manual_annotation(
        self,
        *,
        image_id: str,
        class_name: str,
        bbox: list[float] | None = None,
        polygon: list[list[list[float]]] | None = None,
        mask_path: str = "",
        source: str = "human_manual",
        actor: str = "human",
    ) -> AnnotationRecord:
        img_row = self.db.query_one("SELECT project_id, width, height FROM images WHERE id = ?", (image_id,))
        if img_row is None:
            raise ValidationError(f"Image '{image_id}' not found.")
        pid, w, h = str(img_row["project_id"]), int(img_row["width"]), int(img_row["height"])
        cls_def = self.projects.add_class(pid, class_name.strip())

        clipped_poly = clip_polygon(polygon, w, h) if polygon else None
        clipped_box = clip_bbox(bbox or bbox_from_polygon(clipped_poly), w, h)
        if clipped_poly is None and clipped_box is None:
            raise ValidationError("Manual annotation must have valid polygon or box geometry.")

        now = utc_now_iso()
        ann = AnnotationRecord(
            id=new_uuid(),
            image_id=image_id,
            project_id=pid,
            class_index=cls_def.class_index,
            class_name=cls_def.name,
            task_type=TaskType.SEGMENTATION.value if clipped_poly else TaskType.DETECTION.value,
            confidence=1.0,
            bbox=clipped_box,
            polygon=clipped_poly,
            mask_path=mask_path,
            review_status=ReviewStatus.CORRECTED.value,
            confidence_category=ConfidenceCategory.HIGH.value,
            review_priority=0.0,
            source=source,
            is_ground_truth=True,
            created_at=now,
            updated_at=now,
        )
        self.db.execute(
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
                1.0, json.dumps(ann.bbox) if ann.bbox else None,
                json.dumps(ann.polygon) if ann.polygon else None,
                ann.mask_path, ann.review_status, ann.confidence_category, 0.0,
                ann.source, "", "", "", "", 1, 0, "{}", now, now,
            ),
        )
        self._record_history(ann.id, ann.image_id, ann.project_id, "added_manual", {}, self._snapshot(ann), actor)
        self._sync_image_status(ann.image_id)
        return ann

    def delete_annotation(self, annotation_id: str, actor: str = "human") -> None:
        ann = self._get_ann(annotation_id)
        prev = self._snapshot(ann)
        now = utc_now_iso()
        self.db.execute(
            "UPDATE annotations SET is_deleted = 1, is_ground_truth = 0, updated_at = ? WHERE id = ?",
            (now, ann.id),
        )
        self._record_history(ann.id, ann.image_id, ann.project_id, "deleted", prev, {"is_deleted": True}, actor)
        self._sync_image_status(ann.image_id)

    def approve_all_pending_on_image(self, image_id: str, actor: str = "human") -> int:
        anns = self.get_image_annotations(image_id)
        count = 0
        for ann in anns:
            if ann.review_status == ReviewStatus.PENDING.value:
                self.approve_annotation(ann.id, actor=actor)
                count += 1
        return count

    def mark_image_empty_confirmed(self, image_id: str, actor: str = "human", notes: str = "") -> None:
        row = self.db.query_one("SELECT project_id FROM images WHERE id = ?", (image_id,))
        if row is None:
            raise ValidationError(f"Image '{image_id}' not found.")
        pid = str(row["project_id"])
        now = utc_now_iso()
        self.db.execute(
            "INSERT INTO review_decisions (id, image_id, project_id, decision, actor, notes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (new_uuid(), image_id, pid, "empty", actor, notes, now),
        )
        self.db.execute(
            "UPDATE images SET annotation_status = ?, updated_at = ? WHERE id = ?",
            (ImageStatus.APPROVED.value, now, image_id),
        )

    def mark_image_rejected(self, image_id: str, actor: str = "human", notes: str = "") -> None:
        row = self.db.query_one("SELECT project_id FROM images WHERE id = ?", (image_id,))
        if row is None:
            raise ValidationError(f"Image '{image_id}' not found.")
        pid = str(row["project_id"])
        now = utc_now_iso()
        self.db.execute(
            "INSERT INTO review_decisions (id, image_id, project_id, decision, actor, notes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (new_uuid(), image_id, pid, "rejected", actor, notes, now),
        )
        self.db.execute(
            "UPDATE images SET annotation_status = ?, updated_at = ? WHERE id = ?",
            (ImageStatus.REJECTED.value, now, image_id),
        )

    def _sync_image_status(self, image_id: str) -> None:
        anns = self.get_image_annotations(image_id)
        now = utc_now_iso()
        if not anns:
            empty_ok = self.db.query_one(
                "SELECT 1 FROM review_decisions WHERE image_id = ? AND decision = 'empty'",
                (image_id,),
            )
            status = ImageStatus.APPROVED.value if empty_ok else ImageStatus.IN_REVIEW.value
        elif any(a.review_status == ReviewStatus.PENDING.value for a in anns):
            status = ImageStatus.IN_REVIEW.value
        elif any(a.review_status == ReviewStatus.CORRECTED.value for a in anns):
            status = ImageStatus.CORRECTED.value
        elif any(a.review_status == ReviewStatus.APPROVED.value for a in anns):
            status = ImageStatus.APPROVED.value
        else:
            status = ImageStatus.REJECTED.value
        self.db.execute("UPDATE images SET annotation_status = ?, updated_at = ? WHERE id = ?", (status, now, image_id))

    def _get_ann(self, annotation_id: str) -> AnnotationRecord:
        row = self.db.query_one("SELECT * FROM annotations WHERE id = ? AND is_deleted = 0", (annotation_id,))
        if row is None:
            raise ValidationError(f"Annotation '{annotation_id}' not found.")
        return self._row_to_ann(row)

    def _record_history(
        self,
        ann_id: str,
        image_id: str,
        project_id: str,
        action_type: str,
        prev_state: dict[str, Any],
        new_state: dict[str, Any],
        actor: str,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO annotation_history (
                id, annotation_id, image_id, project_id, action_type,
                previous_state_json, new_state_json, actor, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_uuid(), ann_id, image_id, project_id, action_type,
                json.dumps(prev_state), json.dumps(new_state), actor, utc_now_iso(),
            ),
        )

    def _snapshot(self, ann: AnnotationRecord) -> dict[str, Any]:
        return {
            "class_name": ann.class_name,
            "class_index": ann.class_index,
            "bbox": ann.bbox,
            "polygon": ann.polygon,
            "review_status": ann.review_status,
            "is_ground_truth": ann.is_ground_truth,
        }

    def _row_to_ann(self, r: Any) -> AnnotationRecord:
        return AnnotationRecord(
            id=str(r["id"]),
            image_id=str(r["image_id"]),
            project_id=str(r["project_id"]),
            class_index=int(r["class_index"]),
            class_name=str(r["class_name"]),
            task_type=str(r["task_type"]),
            confidence=float(r["confidence"]),
            bbox=json.loads(r["bbox_json"]) if r["bbox_json"] else None,
            polygon=json.loads(r["polygon_json"]) if r["polygon_json"] else None,
            mask_path=str(r["mask_path"]),
            review_status=str(r["review_status"]),
            confidence_category=str(r["confidence_category"]),
            review_priority=float(r["review_priority"]),
            source=str(r["source"]),
            model_name=str(r["model_name"]),
            model_version=str(r["model_version"]),
            raw_yolo_id=str(r["raw_yolo_id"]),
            sam_proposal_id=str(r["sam_proposal_id"]),
            is_ground_truth=bool(r["is_ground_truth"]),
            is_deleted=bool(r["is_deleted"]),
            metadata=json.loads(str(r["metadata_json"] or "{}")),
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )
