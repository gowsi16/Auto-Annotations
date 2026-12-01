"""Unit tests for Manual Reference Annotation Engine, validation, GT separation, and progress tracking."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.annotation_types import (
    AnnotationSource,
    ReviewStatus,
    TaskType,
    WorkflowMode,
)
from app.core.context import AppContext
from app.core.exceptions import ValidationError
from app.database.models import AnnotationRecord
from tests.conftest import make_synthetic_image


def test_configurable_reference_count_selection_validation_and_progress(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project(
        "Configurable Reference Project",
        task_type=TaskType.SEGMENTATION.value,
    )
    # Non-hardcoded reference target count (e.g., 17 instead of 10 or 100)
    settings = app_ctx.reference_engine.update_reference_settings(
        proj.id,
        target_reference_count=17,
        workflow_mode=WorkflowMode.TRAIN_FROM_REFERENCE.value,
    )
    assert settings["target_reference_count"] == 17
    assert settings["workflow_mode"] == WorkflowMode.TRAIN_FROM_REFERENCE.value

    img_dir = tmp_path / "ds"
    for i in range(6):
        make_synthetic_image(img_dir / f"frame_{i:02d}.jpg", 200, 150)
    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [img_dir])

    # Validation fails cleanly when no classes and no reference images exist
    rep_empty = app_ctx.reference_engine.validate_reference_dataset(proj.id, ds_sum.dataset.id)
    assert rep_empty.is_valid is False
    assert rep_empty.missing_project_classes is True
    assert rep_empty.no_reference_images is True

    # Add classes & auto-select 3 reference images evenly spaced
    cls_part = app_ctx.class_manager.add_class(proj.id, "housing")
    refs = app_ctx.reference_engine.auto_select_reference_images(ds_sum.dataset.id, count=3, strategy="evenly_spaced")
    assert len(refs) == 3

    # Marking unannotated image as Verified Ground Truth must fail validation
    with pytest.raises(ValidationError):
        app_ctx.reference_engine.mark_verified_ground_truth(proj.id, refs[0].id)

    # Box-only annotation on a SEGMENTATION project fails segmentation geometry validation
    box_only = app_ctx.review_engine.create_manual_annotation(
        image_id=refs[0].id,
        project_id=proj.id,
        class_id=cls_part.id,
        class_index=cls_part.class_index,
        class_name=cls_part.name,
        bbox=[10.0, 10.0, 80.0, 80.0],
        is_ground_truth=True,
    )
    with pytest.raises(ValidationError):
        app_ctx.reference_engine.mark_verified_ground_truth(proj.id, refs[0].id)

    # Add valid polygon & delete missing-class check after verifying
    app_ctx.review_engine.update_annotation(
        box_only.id,
        polygon=[[[10.0, 10.0], [80.0, 10.0], [80.0, 80.0], [10.0, 80.0]]],
    )
    verified_img = app_ctx.reference_engine.mark_verified_ground_truth(proj.id, refs[0].id)
    assert verified_img.is_verified_ground_truth is True

    # Missing/deleted class detection on refs[1]
    app_ctx.review_engine.create_manual_annotation(
        image_id=refs[1].id,
        project_id=proj.id,
        class_id=None,
        class_index=99,
        class_name="nonexistent_class",
        bbox=[20.0, 20.0, 90.0, 90.0],
        polygon=[[[20.0, 20.0], [90.0, 20.0], [90.0, 90.0], [20.0, 90.0]]],
        is_ground_truth=True,
    )
    rep_invalid = app_ctx.reference_engine.validate_reference_dataset(proj.id, ds_sum.dataset.id)
    assert rep_invalid.is_valid is False
    assert len(rep_invalid.missing_class_issues) == 1
    assert refs[2].file_name in rep_invalid.unannotated_images

    prog = app_ctx.reference_engine.get_progress(proj.id, ds_sum.dataset.id)
    assert prog.target_count == 17
    assert prog.selected_count == 3
    assert prog.verified_count == 1
    assert prog.remaining_non_reference_count == 3


def test_verified_ground_truth_strictly_separated_from_ai_pseudo_labels(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project(
        "GT vs AI Separation",
        task_type=TaskType.DETECTION.value,
        class_names=["connector"],
    )
    cls_conn = app_ctx.class_manager.list_classes(proj.id)[0]
    img_dir = tmp_path / "imgs"
    for i in range(4):
        make_synthetic_image(img_dir / f"im_{i}.jpg", 200, 200)
    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [img_dir])
    imgs = app_ctx.dataset_manager.list_images(ds_sum.dataset.id)

    # Mark imgs[0] and imgs[1] as Verified Ground Truth reference images
    app_ctx.reference_engine.set_reference_images([imgs[0].id, imgs[1].id], is_reference=True)
    for ref_im in imgs[:2]:
        app_ctx.review_engine.create_manual_annotation(
            image_id=ref_im.id,
            project_id=proj.id,
            class_id=cls_conn.id,
            class_index=cls_conn.class_index,
            class_name=cls_conn.name,
            bbox=[20.0, 20.0, 100.0, 100.0],
            is_ground_truth=True,
        )
        app_ctx.reference_engine.mark_verified_ground_truth(proj.id, ref_im.id)

    # Inject AI pseudo-label on imgs[2] (non-reference) AND even stray AI label on imgs[0]
    app_ctx.review_engine.ann_repo.bulk_insert(
        [
            AnnotationRecord(
                image_id=imgs[2].id,
                project_id=proj.id,
                class_id=cls_conn.id,
                class_index=0,
                class_name="connector",
                confidence=0.91,
                bbox=[30.0, 30.0, 120.0, 120.0],
                source=AnnotationSource.AI.value,
                review_status=ReviewStatus.AI_GENERATED.value,
                is_ground_truth=False,
            ),
            AnnotationRecord(
                image_id=imgs[0].id,
                project_id=proj.id,
                class_id=cls_conn.id,
                class_index=0,
                class_name="connector",
                confidence=0.88,
                bbox=[110.0, 110.0, 150.0, 150.0],
                source=AnnotationSource.AI.value,
                review_status=ReviewStatus.APPROVED.value,
                is_ground_truth=False,
            ),
        ]
    )

    # Export Reference Annotations -> strictly 2 reference images and 2 human GT annotations (excludes AI!)
    ref_export = tmp_path / "ref_export"
    _rec, rep = app_ctx.reference_engine.export_reference_annotations(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="yolo_detection",
        output_dir=ref_export,
        verified_only=True,
    )
    assert rep.exported_images == 2
    assert rep.exported_annotations == 2

    # Training dataset with only_verified_reference=True uses ONLY the 2 verified reference images
    _yaml_path, prep_info = app_ctx.training_engine.prepare_training_dataset(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        task_type=TaskType.DETECTION.value,
        only_verified_reference=True,
    )
    assert prep_info["exported_images"] == 2
    assert prep_info["exported_annotations"] == 2

    # Editing a verified annotation invalidates verified GT flag until re-verified
    gt_anns = app_ctx.review_engine.get_image_annotations(imgs[0].id)
    gt_manual = [a for a in gt_anns if a.is_ground_truth][0]
    app_ctx.review_engine.update_annotation(gt_manual.id, bbox=[25.0, 25.0, 105.0, 105.0])
    assert app_ctx.dataset_manager.image_repo.get(imgs[0].id).is_verified_ground_truth is False
    # Re-verify succeeds cleanly
    re_verified = app_ctx.reference_engine.mark_verified_ground_truth(proj.id, imgs[0].id)
    assert re_verified.is_verified_ground_truth is True
