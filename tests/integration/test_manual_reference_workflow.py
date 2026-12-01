"""Integration test for complete Manual Reference Studio -> Training -> Remaining Auto-Annotation workflow."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.annotation_types import JobStatus, ReviewStatus, TaskType, WorkflowMode
from app.core.context import AppContext
from app.ui.main_window import MainWindow
from tests.conftest import make_synthetic_image

WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "model-weights"


def test_manual_reference_studio_ui_train_and_auto_annotate_remaining(
    qtbot,
    storage_dir: Path,
    tmp_path: Path,
) -> None:
    det_pt = WEIGHTS_DIR / "packet_cut_detect_3class_yolov8n_960.pt"
    if not det_pt.exists():
        pytest.skip(f"Local YOLO detection weights not found: {det_pt}")

    ctx = AppContext(storage_root=storage_dir, persist_bootstrap=False)
    proj = ctx.project_manager.create_project(
        "Reference Workflow E2E",
        task_type=TaskType.DETECTION.value,
    )
    img_dir = tmp_path / "dataset_imgs"
    for i in range(5):
        make_synthetic_image(img_dir / f"sample_{i}.jpg", 160, 160, (30 + i * 10, 100, 180))
    ds_sum = ctx.dataset_manager.import_images(proj.id, [img_dir])
    ctx.set_active_project(proj.id)

    win = MainWindow(ctx)
    qtbot.addWidget(win)
    win.navigate_to("reference")
    ref_page = win._pages["reference"]

    # Configure custom target count = 2 (non-hardcoded) and add class inline
    ref_page.target_spin.setValue(2)
    ref_page.new_class_edit.setText("target_part")
    ref_page._quick_add_class()
    assert len(ctx.class_manager.list_classes(proj.id)) == 1

    # Select 2 reference images, draw boxes manually, undo/redo, and mark Verified Ground Truth
    ref_imgs = ctx.reference_engine.auto_select_reference_images(ds_sum.dataset.id, count=2)
    assert len(ref_imgs) == 2
    ref_page.refresh()

    for idx in range(2):
        ref_page.image_list.setCurrentRow(idx)
        ref_page._on_bbox_drawn([25.0, 20.0, 95.0, 75.0])
        assert len(ref_page._current_annotations) == 1
        ref_page.undo_stack.undo()
        assert len(ref_page._current_annotations) == 0
        ref_page.undo_stack.redo()
        assert len(ref_page._current_annotations) == 1
        ref_page.mark_current_verified()

    prog = ctx.reference_engine.get_progress(proj.id, ds_sum.dataset.id)
    assert prog.verified_count == 2
    assert prog.remaining_non_reference_count == 3

    # Validate reference set in UI
    ref_page.run_validation()
    assert "PASSED" in ref_page.validation_txt.toPlainText()

    # Export reference annotations in COCO JSON format
    ref_coco_dir = tmp_path / "ref_coco"
    _rec, rep = ctx.reference_engine.export_reference_annotations(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="coco_json",
        output_dir=ref_coco_dir,
        verified_only=True,
    )
    assert rep.exported_images == 2
    assert rep.exported_annotations == 2

    # Workflow Choice: Train / Fine-tune strictly on Verified Reference Ground Truth
    ref_page._proceed_next_workflow()
    assert win.stack.currentWidget() is win._pages["training"]
    assert win._pages["training"].chk_ref_gt_only.isChecked() is True

    run = ctx.training_engine.start_yolo_training(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        run_name="ref_gt_1epoch",
        base_model_path=det_pt,
        task_type=TaskType.DETECTION.value,
        epochs=1,
        imgsz=64,
        batch=2,
        device="cpu",
        only_verified_reference=True,
    )
    # Register trained model directly from TrainingPage Experiment Comparison tab
    train_page = win._pages["training"]
    train_page.refresh()
    assert train_page.exp_table.rowCount() >= 1
    train_page.exp_table.selectRow(0)
    train_page._register_selected_run_model(show_dialog=False)
    trained_models = [m for m in ctx.model_registry.list_models() if m.name == "ref_gt_1epoch_trained"]
    assert len(trained_models) == 1
    trained_model = trained_models[0]

    # Now run AI Auto-Annotation on REMAINING 3 images only (skip_verified_reference=True)
    job = ctx.annotation_engine.create_job(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        model_id=trained_model.id,
        task_type=TaskType.DETECTION.value,
        config_snapshot={"skip_verified_reference": True, "confidence_thresholds": {"default": 0.1}},
    )
    assert job.total_images == 3  # Strictly skips the 2 Verified Ground Truth reference images!
    done_job = ctx.annotation_engine.run_job(job.id)
    assert done_job.status == JobStatus.COMPLETED.value

    # Verify the 2 Verified Reference images retained their pure VERIFIED_GROUND_TRUTH manual labels
    for ref_im in ctx.reference_engine.list_reference_images(ds_sum.dataset.id):
        anns = ctx.review_engine.get_image_annotations(ref_im.id)
        assert len(anns) == 1
        assert anns[0].review_status == ReviewStatus.VERIFIED_GROUND_TRUTH.value
        assert anns[0].is_ground_truth is True

    # Approve one non-reference image manually via ReviewEngine and export full dataset from ExportsPage
    non_refs = ctx.reference_engine.list_non_reference_images(ds_sum.dataset.id)
    ctx.review_engine.create_manual_annotation(
        image_id=non_refs[0].id,
        project_id=proj.id,
        class_id=ctx.class_manager.list_classes(proj.id)[0].id,
        class_index=0,
        class_name="target_part",
        bbox=[10.0, 10.0, 60.0, 60.0],
    )
    win.navigate_to("exports")
    exp_page = win._pages["exports"]
    assert exp_page.chk_include_gt.isChecked() is True
    final_out = tmp_path / "final_merged_export"
    _frec, frep = ctx.export_engine.export_dataset(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="yolo_detection",
        output_dir=final_out,
    )
    assert frep.exported_images == 5
    assert frep.exported_annotations == 3  # 2 Verified GT + 1 approved/manual

    win.close()


def test_manual_reference_segmentation_polygon_and_pretrained_workflow(
    qtbot,
    storage_dir: Path,
    tmp_path: Path,
) -> None:
    ctx = AppContext(storage_root=storage_dir, persist_bootstrap=False)
    proj = ctx.project_manager.create_project(
        "Reference Seg Workflow",
        task_type=TaskType.SEGMENTATION.value,
        class_names=["gasket"],
    )
    img_dir = tmp_path / "seg_imgs"
    for i in range(3):
        make_synthetic_image(img_dir / f"seg_{i}.png", 200, 180)
    ds_sum = ctx.dataset_manager.import_images(proj.id, [img_dir])
    ctx.set_active_project(proj.id)

    win = MainWindow(ctx)
    qtbot.addWidget(win)
    win.navigate_to("reference")
    ref_page = win._pages["reference"]

    # Choose Pretrained-Only workflow mode
    pre_idx = ref_page.workflow_combo.findData(WorkflowMode.PRETRAINED_ONLY.value)
    assert pre_idx >= 0
    ref_page.workflow_combo.setCurrentIndex(pre_idx)

    # Mark first image manually in UI, draw polygon, verify GT, export YOLO Segmentation
    ref_page.filter_combo.setCurrentIndex(ref_page.filter_combo.findData("all"))
    ref_page.image_list.setCurrentRow(0)
    ref_page._mark_selected_as_reference(True)
    ref_page.filter_combo.setCurrentIndex(ref_page.filter_combo.findData("reference"))
    ref_page.image_list.setCurrentRow(0)

    poly = [[[30.0, 25.0], [140.0, 25.0], [140.0, 120.0], [30.0, 120.0]]]
    ref_page._on_polygon_drawn(poly)
    ref_page.mark_current_verified()

    seg_export = tmp_path / "ref_yolo_seg"
    _rec, rep = ctx.reference_engine.export_reference_annotations(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="yolo_segmentation",
        output_dir=seg_export,
        verified_only=True,
    )
    assert rep.exported_images == 1
    assert rep.exported_annotations == 1

    # Inline class management test (add -> rename -> verify hotkey selection)
    ref_page.new_class_edit.setText("temp_cls")
    ref_page._quick_add_class()
    assert len(ctx.class_manager.list_classes(proj.id)) == 2
    ref_page._select_class_by_hotkey(1)
    assert ref_page.class_combo.currentData().name == "temp_cls"

    # Proceeding in PRETRAINED_ONLY mode navigates directly to Pipelines
    ref_page._proceed_next_workflow()
    assert win.stack.currentWidget() is win._pages["pipelines"]

    # Choosing CUSTOM_MODEL navigates to Models
    custom_idx = ref_page.workflow_combo.findData(WorkflowMode.CUSTOM_MODEL.value)
    assert custom_idx >= 0
    ref_page.workflow_combo.setCurrentIndex(custom_idx)
    ref_page._proceed_next_workflow()
    assert win.stack.currentWidget() is win._pages["models"]
    win.close()
