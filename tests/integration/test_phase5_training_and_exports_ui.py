"""Integration tests for Phase 5 Training preparation, real YOLO validation/training, and Exports/Training UI."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.annotation_types import TaskType
from app.core.context import AppContext
from app.core.exceptions import ValidationError
from app.modules.training_engine.augmenter import AugmentationConfig
from app.ui.main_window import MainWindow
from tests.conftest import make_synthetic_image

WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "model-weights"


def test_real_yolo_training_preparation_and_validation_and_ui(qtbot, app_ctx: AppContext, tmp_path: Path) -> None:
    base_pt = WEIGHTS_DIR / "packet_cut_detect_3class_yolov8n_960.pt"
    seg_pt = WEIGHTS_DIR / "03_yolo11n_v2_fast_best2.pt"
    if not base_pt.exists():
        pytest.skip(f"Local YOLO detection weights not found: {base_pt}")

    proj = app_ctx.project_manager.create_project(
        "Train & Export Integration",
        task_type=TaskType.DETECTION.value,
        class_names=["object_a"],
    )
    cls_a = app_ctx.class_manager.list_classes(proj.id)[0]

    img_dir = tmp_path / "train_src"
    for i in range(4):
        make_synthetic_image(img_dir / f"img_{i}.jpg", 160, 160)
    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [img_dir])
    imgs = app_ctx.dataset_manager.list_images(ds_sum.dataset.id)

    for im in imgs:
        app_ctx.review_engine.create_manual_annotation(
            image_id=im.id,
            project_id=proj.id,
            class_id=cls_a.id,
            class_index=cls_a.class_index,
            class_name=cls_a.name,
            bbox=[30.0, 20.0, 90.0, 60.0],
        )

    # Verify dataset preparation with augmentations
    yaml_path, prep_info = app_ctx.training_engine.prepare_training_dataset(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        task_type=TaskType.DETECTION.value,
        augment_cfg=AugmentationConfig(horizontal_flip=True, brightness_contrast=False),
    )
    assert yaml_path.exists()
    assert prep_info["exported_annotations"] == 4
    assert prep_info["augmented_train_images"] >= 2

    # Run real 1-epoch lightweight YOLO training at 64x64 on CPU to verify end-to-end Ultralytics integration
    run = app_ctx.training_engine.start_yolo_training(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        run_name="smoke_1epoch",
        base_model_path=base_pt,
        task_type=TaskType.DETECTION.value,
        epochs=1,
        imgsz=64,
        batch=2,
        device="cpu",
    )
    assert run.status == "completed"
    assert Path(run.artifact_path).exists()

    if seg_pt.exists():
        with pytest.raises(ValidationError):
            app_ctx.training_engine.start_yolo_training(
                project_id=proj.id,
                dataset_id=ds_sum.dataset.id,
                run_name="mismatched_seg",
                base_model_path=seg_pt,
                task_type=TaskType.DETECTION.value,
                epochs=1,
            )

    app_ctx.set_active_project(proj.id)
    win = MainWindow(app_ctx)
    qtbot.addWidget(win)
    win.navigate_to("exports")
    win.navigate_to("training")
    exp_table = win._pages["training"].exp_table
    expected_rows = 2 if seg_pt.exists() else 1
    assert exp_table.rowCount() == expected_rows
    assert exp_table.item(0, 1).text() in {"completed", "failed"}
    win.close()
