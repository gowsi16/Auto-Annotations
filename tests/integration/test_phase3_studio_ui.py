"""Integration tests for Phase 3 Annotation Studio canvas, tools, undo/redo, and auto-save persistence."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF

from app.core.annotation_types import ReviewStatus, TaskType
from app.core.context import AppContext
from app.database.models import AnnotationRecord
from app.ui.main_window import MainWindow
from tests.conftest import make_synthetic_image


def test_annotation_studio_drawing_editing_undo_redo_and_persistence(qtbot, storage_dir: Path, tmp_path: Path) -> None:
    ctx1 = AppContext(storage_root=storage_dir, persist_bootstrap=False)
    proj = ctx1.project_manager.create_project(
        "Studio Test",
        task_type=TaskType.SEGMENTATION.value,
        class_names=["bolt", "nut"],
    )
    classes = {c.name: c for c in ctx1.class_manager.list_classes(proj.id)}
    img_dir = tmp_path / "imgs"
    make_synthetic_image(img_dir / "s1.jpg", 400, 300)
    make_synthetic_image(img_dir / "s2.jpg", 400, 300, (120, 40, 90))
    ds_sum = ctx1.dataset_manager.import_images(proj.id, [img_dir])
    imgs = ctx1.dataset_manager.list_images(ds_sum.dataset.id)

    # Seed one AI prediction on s1
    ai_ann = AnnotationRecord(
        image_id=imgs[0].id,
        project_id=proj.id,
        class_id=classes["bolt"].id,
        class_index=classes["bolt"].class_index,
        class_name="bolt",
        confidence=0.88,
        bbox=[40.0, 50.0, 140.0, 150.0],
        model_source="yolo_det",
        review_status=ReviewStatus.AI_GENERATED.value,
    )
    ctx1.review_engine.ann_repo.create(ai_ann)
    ctx1.review_engine.sync_image_status(imgs[0].id)
    ctx1.set_active_project(proj.id)

    win1 = MainWindow(ctx1)
    qtbot.addWidget(win1)
    win1.navigate_to("studio")
    studio = win1._pages["studio"]

    assert studio.queue_list.count() == 2
    assert len(studio._current_annotations) == 1
    assert studio.canvas._items_by_id[ai_ann.id].record.review_status == ReviewStatus.AI_GENERATED.value

    # Select AI annotation and accept it -> undo -> redo
    studio.canvas.select_annotation(ai_ann.id)
    studio._selected_annotation_id = ai_ann.id
    studio.accept_selected()
    assert ctx1.review_engine.ann_repo.get(ai_ann.id).review_status == ReviewStatus.APPROVED.value

    studio.undo_stack.undo()
    assert ctx1.review_engine.ann_repo.get(ai_ann.id).review_status == ReviewStatus.AI_GENERATED.value

    studio.undo_stack.redo()
    assert ctx1.review_engine.ann_repo.get(ai_ann.id).review_status == ReviewStatus.APPROVED.value

    # Draw a manual bbox and a manual polygon
    studio._on_bbox_drawn([200.0, 60.0, 300.0, 160.0])
    studio._on_polygon_drawn([[[20.0, 20.0], [80.0, 20.0], [80.0, 70.0], [20.0, 70.0]]])
    assert len(studio._current_annotations) == 3

    # Resize handle drag on the AI bbox item
    item = studio.canvas._items_by_id[ai_ann.id]
    item.begin_handle_drag()
    item.drag_resize_handle("se", QPointF(160.0, 170.0))
    item.finish_geometry_drag("Resize bounding box")
    updated = ctx1.review_engine.ann_repo.get(ai_ann.id)
    assert updated.bbox == [40.0, 50.0, 160.0, 170.0]
    assert updated.review_status == ReviewStatus.CORRECTED.value

    # Reassign class to "nut"
    studio._selected_annotation_id = ai_ann.id
    nut_idx = studio.class_combo.findText("[1] nut")
    assert nut_idx >= 0
    studio.class_combo.setCurrentIndex(nut_idx)
    studio._assign_class_to_selected()
    assert ctx1.review_engine.ann_repo.get(ai_ann.id).class_name == "nut"

    # Navigate to next image and back
    studio._step_image(1)
    assert studio._current_image_id == imgs[1].id
    studio._step_image(-1)
    assert studio._current_image_id == imgs[0].id
    win1.close()

    # Reopen in fresh context and verify auto-saved annotations and audit history
    ctx2 = AppContext(storage_root=storage_dir, persist_bootstrap=False)
    try:
        reloaded = ctx2.review_engine.get_image_annotations(imgs[0].id)
        assert len(reloaded) == 3
        persisted_ai = ctx2.review_engine.ann_repo.get(ai_ann.id)
        assert persisted_ai.class_name == "nut"
        assert persisted_ai.bbox == [40.0, 50.0, 160.0, 170.0]
        assert persisted_ai.review_status == ReviewStatus.CORRECTED.value
        assert len(ctx2.review_engine.get_image_history(imgs[0].id)) >= 4
    finally:
        ctx2.shutdown()
