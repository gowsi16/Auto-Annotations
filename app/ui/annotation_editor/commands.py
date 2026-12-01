"""QUndoStack commands backing Annotation Studio edits and review actions in SQLite."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

from PySide6.QtGui import QUndoCommand

from app.modules.review_engine.service import ReviewEngine, snapshot_annotation


class CreateAnnotationCommand(QUndoCommand):
    """Undoable manual annotation creation."""

    def __init__(
        self,
        review_engine: ReviewEngine,
        image_id: str,
        project_id: str,
        class_id: str | None,
        class_index: int,
        class_name: str,
        bbox: list[float] | None,
        polygon: list[list[list[float]]] | None,
        on_sync: Callable[[str | None], None],
        is_ground_truth: bool = False,
    ) -> None:
        super().__init__(f"Create {class_name}")
        self.review_engine = review_engine
        self.image_id = image_id
        self.project_id = project_id
        self.class_id = class_id
        self.class_index = class_index
        self.class_name = class_name
        self.bbox = deepcopy(bbox)
        self.polygon = deepcopy(polygon)
        self.on_sync = on_sync
        self.is_ground_truth = is_ground_truth
        self.created_id: str | None = None

    def redo(self) -> None:
        if self.created_id is None:
            ann = self.review_engine.create_manual_annotation(
                image_id=self.image_id,
                project_id=self.project_id,
                class_id=self.class_id,
                class_index=self.class_index,
                class_name=self.class_name,
                bbox=self.bbox,
                polygon=self.polygon,
                is_ground_truth=self.is_ground_truth,
            )
            self.created_id = ann.id
        else:
            self.review_engine.restore_annotation(self.created_id)
        self.on_sync(self.created_id)

    def undo(self) -> None:
        if self.created_id:
            self.review_engine.delete_annotation(self.created_id)
            self.on_sync(None)


class DeleteAnnotationCommand(QUndoCommand):
    """Undoable soft deletion of an annotation."""

    def __init__(
        self,
        review_engine: ReviewEngine,
        annotation_id: str,
        on_sync: Callable[[str | None], None],
    ) -> None:
        super().__init__("Delete Annotation")
        self.review_engine = review_engine
        self.annotation_id = annotation_id
        self.on_sync = on_sync

    def redo(self) -> None:
        self.review_engine.delete_annotation(self.annotation_id)
        self.on_sync(None)

    def undo(self) -> None:
        self.review_engine.restore_annotation(self.annotation_id)
        self.on_sync(self.annotation_id)


class StateChangeAnnotationCommand(QUndoCommand):
    """Undoable state/geometry/class/review-status change on an existing annotation."""

    def __init__(
        self,
        review_engine: ReviewEngine,
        annotation_id: str,
        before_state: dict[str, Any],
        after_state: dict[str, Any],
        description: str,
        on_sync: Callable[[str | None], None],
    ) -> None:
        super().__init__(description)
        self.review_engine = review_engine
        self.annotation_id = annotation_id
        self.before_state = deepcopy(before_state)
        self.after_state = deepcopy(after_state)
        self.on_sync = on_sync

    @classmethod
    def from_record(
        cls,
        review_engine: ReviewEngine,
        ann: Any,
        after_patch: dict[str, Any],
        description: str,
        on_sync: Callable[[str | None], None],
    ) -> StateChangeAnnotationCommand:
        before = snapshot_annotation(ann)
        after = deepcopy(before)
        after.update(after_patch)
        return cls(review_engine, ann.id, before, after, description, on_sync)

    def redo(self) -> None:
        self.review_engine.apply_snapshot(self.annotation_id, self.after_state, action_type=self.text().lower().replace(" ", "_"))
        self.on_sync(self.annotation_id)

    def undo(self) -> None:
        self.review_engine.apply_snapshot(self.annotation_id, self.before_state, action_type=f"undo_{self.text().lower().replace(' ', '_')}")
        self.on_sync(self.annotation_id)
