"""Human review orchestration, status state transitions, queue filtering, and audit trail."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from app.core.annotation_types import (
    AnnotationSource,
    ImageStatus,
    ReviewStatus,
    TaskType,
    new_uuid,
    utc_now_iso,
)
from app.core.exceptions import ValidationError
from app.database.connection import DatabaseManager
from app.database.models import AnnotationRecord, ImageRecord, ReviewAction
from app.database.repositories import (
    AnnotationRepository,
    ClassRepository,
    ImageRepository,
    ReviewActionRepository,
)


def snapshot_annotation(ann: AnnotationRecord) -> dict[str, Any]:
    """Capture serializable annotation geometry, class, and review state for history/undo."""
    return {
        "class_id": ann.class_id,
        "class_index": ann.class_index,
        "class_name": ann.class_name,
        "task_type": ann.task_type,
        "bbox": deepcopy(ann.bbox),
        "polygon": deepcopy(ann.polygon),
        "mask_path": ann.mask_path,
        "review_status": ann.review_status,
        "is_ground_truth": ann.is_ground_truth,
        "is_deleted": ann.is_deleted,
        "model_source": ann.model_source,
        "provider_type": ann.provider_type,
        "source": ann.source,
        "confidence": ann.confidence,
        "metadata": deepcopy(ann.metadata),
    }


class ReviewEngine:
    """Manages semi-automatic human review, edits, queue filtering, and audit history."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.ann_repo = AnnotationRepository(db)
        self.img_repo = ImageRepository(db)
        self.cls_repo = ClassRepository(db)
        self.action_repo = ReviewActionRepository(db)

    def get_review_queue(
        self,
        dataset_id: str,
        status_filter: str = "all",
    ) -> list[ImageRecord]:
        """Return images in dataset filtered by annotation or review queue status."""
        images = self.img_repo.list_by_dataset(dataset_id)
        if status_filter == "all":
            return images

        if status_filter in {s.value for s in ImageStatus}:
            if status_filter == ImageStatus.AI_PENDING.value:
                return [
                    im
                    for im in images
                    if im.annotation_status == ImageStatus.AI_PENDING.value
                    or self._has_annotation_status(im.id, ReviewStatus.AI_GENERATED.value)
                    or self._has_annotation_status(im.id, ReviewStatus.PENDING_REVIEW.value)
                ]
            return [im for im in images if im.annotation_status == status_filter]

        if status_filter in {s.value for s in ReviewStatus}:
            return [im for im in images if self._has_annotation_status(im.id, status_filter)]

        if status_filter == "unreviewed":
            return [
                im
                for im in images
                if self._has_annotation_status(im.id, ReviewStatus.AI_GENERATED.value)
                or self._has_annotation_status(im.id, ReviewStatus.PENDING_REVIEW.value)
                or im.annotation_status in {ImageStatus.AI_PENDING.value, ImageStatus.IN_REVIEW.value}
            ]

        return images

    def _has_annotation_status(self, image_id: str, review_status: str) -> bool:
        row = self.db.query_one(
            """
            SELECT 1 FROM annotations
            WHERE image_id = ? AND is_deleted = 0 AND review_status = ?
            LIMIT 1;
            """,
            (image_id, review_status),
        )
        return row is not None

    def get_image_annotations(self, image_id: str, include_rejected: bool = True) -> list[AnnotationRecord]:
        anns = self.ann_repo.list_by_image(image_id, include_deleted=False)
        if not include_rejected:
            anns = [a for a in anns if a.review_status != ReviewStatus.REJECTED.value]
        return anns

    def annotation_counts_by_image(self, dataset_id: str) -> dict[str, int]:
        rows = self.db.query_all(
            """
            SELECT a.image_id, COUNT(*) AS cnt
            FROM annotations a
            JOIN images i ON i.id = a.image_id
            WHERE i.dataset_id = ? AND a.is_deleted = 0 AND a.review_status != 'rejected'
            GROUP BY a.image_id;
            """,
            (dataset_id,),
        )
        return {str(r["image_id"]): int(r["cnt"]) for r in rows}

    def create_manual_annotation(
        self,
        image_id: str,
        project_id: str,
        class_id: str | None,
        class_index: int,
        class_name: str,
        bbox: list[float] | None,
        polygon: list[list[list[float]]] | None = None,
        task_type: str | None = None,
        is_ground_truth: bool = False,
    ) -> AnnotationRecord:
        """Create a new human-drawn annotation (immediately recorded with audit history)."""
        eff_task = task_type or (TaskType.SEGMENTATION.value if polygon else TaskType.DETECTION.value)
        if bbox is None and polygon:
            bbox = _bbox_from_polygon(polygon)
        if bbox is not None and (bbox[2] <= bbox[0] or bbox[3] <= bbox[1]):
            raise ValidationError(f"Invalid bounding box geometry: {bbox}")

        ann = AnnotationRecord(
            image_id=image_id,
            project_id=project_id,
            class_id=class_id,
            class_index=class_index,
            class_name=class_name,
            task_type=eff_task,
            confidence=None,
            bbox=[round(float(v), 2) for v in bbox] if bbox else None,
            polygon=polygon,
            model_source="human",
            source=AnnotationSource.HUMAN.value,
            review_status=ReviewStatus.MANUAL.value,
            is_ground_truth=is_ground_truth,
        )
        self.ann_repo.create(ann)
        self.action_repo.record(
            ReviewAction(
                annotation_id=ann.id,
                image_id=image_id,
                project_id=project_id,
                action_type="create_manual",
                previous_state={},
                new_state=snapshot_annotation(ann),
            )
        )
        self.sync_image_status(image_id)
        return ann

    def approve_annotation(self, annotation_id: str) -> AnnotationRecord:
        ann = self._require_ann(annotation_id)
        prev = snapshot_annotation(ann)
        ann.review_status = ReviewStatus.APPROVED.value
        self.ann_repo.update(ann)
        self._log_action(ann, "approve", prev)
        self.sync_image_status(ann.image_id)
        return ann

    def reject_annotation(self, annotation_id: str) -> AnnotationRecord:
        ann = self._require_ann(annotation_id)
        prev = snapshot_annotation(ann)
        ann.review_status = ReviewStatus.REJECTED.value
        self.ann_repo.update(ann)
        self._log_action(ann, "reject", prev)
        self.sync_image_status(ann.image_id)
        return ann

    def approve_all_pending_for_image(self, image_id: str) -> int:
        """Explicitly approve all AI-generated annotations on an image upon human request."""
        anns = self.ann_repo.list_by_image(image_id, include_deleted=False)
        count = 0
        for ann in anns:
            if ann.review_status in {ReviewStatus.AI_GENERATED.value, ReviewStatus.PENDING_REVIEW.value}:
                prev = snapshot_annotation(ann)
                ann.review_status = ReviewStatus.APPROVED.value
                self.ann_repo.update(ann)
                self._log_action(ann, "approve_batch_image", prev)
                count += 1
        if count > 0:
            self.sync_image_status(image_id)
        return count

    def update_annotation(
        self,
        annotation_id: str,
        bbox: list[float] | None = None,
        polygon: list[list[list[float]]] | None = None,
        class_id: str | None = None,
        class_index: int | None = None,
        class_name: str | None = None,
        mask_path: str | None = None,
        action_type: str = "correct_geometry",
    ) -> AnnotationRecord:
        """Apply human geometry or class correction, transitioning AI annotations to CORRECTED."""
        ann = self._require_ann(annotation_id)
        prev = snapshot_annotation(ann)

        if bbox is not None:
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                raise ValidationError(f"Degenerate bounding box: {bbox}")
            ann.bbox = [round(float(v), 2) for v in bbox]
        if polygon is not None:
            ann.polygon = polygon
            if bbox is None:
                ann.bbox = _bbox_from_polygon(polygon)
            if ann.task_type == TaskType.DETECTION.value:
                ann.task_type = TaskType.SEGMENTATION.value
        if mask_path is not None:
            ann.mask_path = mask_path
        if class_name is not None:
            ann.class_name = class_name
        if class_index is not None:
            ann.class_index = int(class_index)
        if class_id is not None:
            ann.class_id = class_id

        if ann.source == AnnotationSource.AI.value or ann.review_status in {
            ReviewStatus.AI_GENERATED.value,
            ReviewStatus.PENDING_REVIEW.value,
            ReviewStatus.APPROVED.value,
            ReviewStatus.REJECTED.value,
        }:
            ann.review_status = ReviewStatus.CORRECTED.value

        self.ann_repo.update(ann)
        self._log_action(ann, action_type, prev)
        self.sync_image_status(ann.image_id)
        return ann

    def delete_annotation(self, annotation_id: str) -> AnnotationRecord:
        ann = self._require_ann(annotation_id)
        prev = snapshot_annotation(ann)
        self.ann_repo.soft_delete(annotation_id)
        ann.is_deleted = True
        self._log_action(ann, "delete", prev)
        self.sync_image_status(ann.image_id)
        return ann

    def restore_annotation(self, annotation_id: str) -> AnnotationRecord:
        ann = self.ann_repo.get(annotation_id)
        if ann is None:
            raise ValidationError(f"Annotation '{annotation_id}' not found.")
        prev = snapshot_annotation(ann)
        self.ann_repo.restore(annotation_id)
        ann.is_deleted = False
        self._log_action(ann, "restore", prev)
        self.sync_image_status(ann.image_id)
        return ann

    def apply_snapshot(self, annotation_id: str, state: dict[str, Any], action_type: str = "undo_redo") -> AnnotationRecord:
        """Restore exact annotation state snapshot (used by QUndoStack undo/redo)."""
        ann = self.ann_repo.get(annotation_id)
        if ann is None:
            raise ValidationError(f"Annotation '{annotation_id}' not found.")
        prev = snapshot_annotation(ann)
        ann.class_id = state.get("class_id")
        ann.class_index = int(state.get("class_index", ann.class_index))
        ann.class_name = str(state.get("class_name", ann.class_name))
        ann.task_type = str(state.get("task_type", ann.task_type))
        ann.bbox = deepcopy(state.get("bbox"))
        ann.polygon = deepcopy(state.get("polygon"))
        ann.mask_path = str(state.get("mask_path", ""))
        ann.review_status = str(state.get("review_status", ann.review_status))
        ann.is_ground_truth = bool(state.get("is_ground_truth", ann.is_ground_truth))
        ann.is_deleted = bool(state.get("is_deleted", False))
        self.ann_repo.update(ann)
        self._log_action(ann, action_type, prev)
        self.sync_image_status(ann.image_id)
        return ann

    def get_image_history(self, image_id: str, limit: int = 100) -> list[ReviewAction]:
        return self.action_repo.list_by_image(image_id, limit=limit)

    def approve_empty_image(self, image_id: str) -> None:
        """Record a human-confirmed negative after any detections have been rejected."""
        image = self.img_repo.get(image_id)
        if image is None or image.is_corrupt:
            raise ValidationError("Select a readable image.")
        with self.db.transaction() as conn:
            if conn.execute(
                "SELECT 1 FROM annotations WHERE image_id=? AND is_deleted=0 AND review_status!='rejected'",
                (image_id,),
            ).fetchone():
                raise ValidationError("Reject any remaining objects before approving an empty image.")
            now = utc_now_iso()
            conn.execute(
                "INSERT INTO image_review_decisions(id,image_id,decision,created_at) VALUES(?,?,'empty',?)",
                (new_uuid(), image_id, now),
            )
            conn.execute("UPDATE images SET annotation_status='approved', updated_at=? WHERE id=?",
                         (now, image_id))

    def sync_image_status(self, image_id: str) -> str:
        """Recompute parent image annotation_status from its active annotations."""
        img = self.img_repo.get(image_id)
        if img is None:
            return ""
        if img.is_corrupt:
            return img.annotation_status

        anns = self.ann_repo.list_by_image(image_id, include_deleted=False)
        if not anns or all(a.review_status == ReviewStatus.REJECTED.value for a in anns):
            approved_empty = self.db.query_one(
                "SELECT 1 FROM image_review_decisions WHERE image_id=? AND decision='empty'", (image_id,)
            )
            if approved_empty:
                new_status = ImageStatus.APPROVED.value
            elif anns:
                new_status = ImageStatus.REJECTED.value
            else:
                new_status = ImageStatus.UNANNOTATED.value
        else:
            statuses = {a.review_status for a in anns}
            if ReviewStatus.AI_GENERATED.value in statuses or ReviewStatus.PENDING_REVIEW.value in statuses:
                new_status = ImageStatus.IN_REVIEW.value if len(statuses) > 1 else ImageStatus.AI_PENDING.value
            else:
                # All non-rejected annotations are approved, corrected, manual, or verified GT
                new_status = ImageStatus.APPROVED.value

        # Keep Ground Truth invariant consistent if annotations were modified or deleted
        if img.is_verified_ground_truth:
            active_non_rej = [a for a in anns if a.review_status != ReviewStatus.REJECTED.value]
            if not active_non_rej and img.annotation_status != ImageStatus.EMPTY.value:
                self.img_repo.set_verified_ground_truth(image_id, False, new_status)
                return new_status
            if any(a.review_status != ReviewStatus.VERIFIED_GROUND_TRUTH.value for a in active_non_rej):
                self.img_repo.set_verified_ground_truth(image_id, False, new_status)
                return new_status

        if new_status != img.annotation_status:
            self.img_repo.update_status(image_id, new_status)
        return new_status

    def _require_ann(self, annotation_id: str) -> AnnotationRecord:
        ann = self.ann_repo.get(annotation_id)
        if ann is None or ann.is_deleted:
            raise ValidationError(f"Annotation '{annotation_id}' not found.")
        return ann

    def _log_action(self, ann: AnnotationRecord, action_type: str, prev_state: dict[str, Any]) -> None:
        self.action_repo.record(
            ReviewAction(
                annotation_id=ann.id,
                image_id=ann.image_id,
                project_id=ann.project_id,
                action_type=action_type,
                previous_state=prev_state,
                new_state=snapshot_annotation(ann),
            )
        )


def _bbox_from_polygon(polygon: list[list[list[float]]]) -> list[float]:
    xs = [pt[0] for ring in polygon for pt in ring]
    ys = [pt[1] for ring in polygon for pt in ring]
    return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]
