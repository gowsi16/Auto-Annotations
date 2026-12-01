"""Unit tests for Phase 3 ReviewEngine state transitions, audit history, and queue filters."""

from __future__ import annotations

from pathlib import Path

from app.core.annotation_types import ImageStatus, ReviewStatus, TaskType
from app.core.context import AppContext
from app.database.models import AnnotationRecord
from tests.conftest import make_synthetic_image


def test_ai_predictions_never_auto_approve_and_review_audit_trail(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project(
        "Review Rules",
        task_type=TaskType.DETECTION.value,
        class_names=["cap", "label"],
    )
    classes = {c.name: c for c in app_ctx.class_manager.list_classes(proj.id)}
    img_dir = tmp_path / "imgs"
    make_synthetic_image(img_dir / "img1.jpg", 300, 200)
    make_synthetic_image(img_dir / "img2.jpg", 300, 200)
    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [img_dir])
    imgs = app_ctx.dataset_manager.list_images(ds_sum.dataset.id)

    # Simulate very high confidence AI predictions (0.99)
    ann1 = AnnotationRecord(
        image_id=imgs[0].id,
        project_id=proj.id,
        class_id=classes["cap"].id,
        class_index=classes["cap"].class_index,
        class_name="cap",
        confidence=0.99,
        bbox=[10.0, 20.0, 100.0, 120.0],
        model_source="yolo_test",
        review_status=ReviewStatus.AI_GENERATED.value,
    )
    ann2 = AnnotationRecord(
        image_id=imgs[0].id,
        project_id=proj.id,
        class_id=classes["cap"].id,
        class_index=classes["cap"].class_index,
        class_name="cap",
        confidence=0.95,
        bbox=[140.0, 20.0, 220.0, 110.0],
        model_source="yolo_test",
        review_status=ReviewStatus.AI_GENERATED.value,
    )
    app_ctx.review_engine.ann_repo.bulk_insert([ann1, ann2])
    status = app_ctx.review_engine.sync_image_status(imgs[0].id)
    assert status == ImageStatus.AI_PENDING.value

    # Queue filter finds unreviewed image
    unrev = app_ctx.review_engine.get_review_queue(ds_sum.dataset.id, status_filter="unreviewed")
    assert [im.id for im in unrev] == [imgs[0].id]

    # Correct class + bbox -> transitions to CORRECTED, image status becomes IN_REVIEW (ann2 still pending)
    app_ctx.review_engine.update_annotation(
        ann1.id,
        bbox=[12.0, 22.0, 105.0, 125.0],
        class_id=classes["label"].id,
        class_index=classes["label"].class_index,
        class_name="label",
    )
    assert app_ctx.review_engine.ann_repo.get(ann1.id).review_status == ReviewStatus.CORRECTED.value
    assert app_ctx.dataset_manager.image_repo.get(imgs[0].id).annotation_status == ImageStatus.IN_REVIEW.value

    # Reject ann2 -> all remaining items reviewed -> image status becomes APPROVED
    app_ctx.review_engine.reject_annotation(ann2.id)
    assert app_ctx.review_engine.ann_repo.get(ann2.id).review_status == ReviewStatus.REJECTED.value
    assert app_ctx.dataset_manager.image_repo.get(imgs[0].id).annotation_status == ImageStatus.APPROVED.value

    history = app_ctx.review_engine.get_image_history(imgs[0].id)
    assert len(history) == 2
    assert {h.action_type for h in history} == {"correct_geometry", "reject"}
