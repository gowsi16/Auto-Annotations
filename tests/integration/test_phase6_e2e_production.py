"""Phase 6 comprehensive end-to-end integration tests: batch scale, DB restore, memory bounds, and workflow."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.annotation_types import ImageStatus, JobStatus, ReviewStatus, TaskType
from app.core.context import AppContext
from tests.conftest import make_synthetic_image

WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "model-weights"


def test_database_backup_and_restore_recovery(app_ctx: AppContext, tmp_path: Path) -> None:
    p1 = app_ctx.project_manager.create_project("Before Backup", class_names=["alpha"])
    backup_path = tmp_path / "db_snapshot.sqlite3"
    app_ctx.db.backup_to(backup_path)

    # Mutate database after backup
    app_ctx.project_manager.create_project("After Backup Only", class_names=["beta"])
    assert len(app_ctx.project_manager.list_projects()) == 2

    # Restore snapshot and verify exact pre-mutation state returns
    app_ctx.db.restore_from(backup_path)
    restored = app_ctx.project_manager.list_projects()
    assert [p.name for p in restored] == ["Before Backup"]
    assert restored[0].id == p1.id


def test_e2e_batch_50_images_empty_corrupt_review_export_and_memory_bounds(
    app_ctx: AppContext,
    tmp_path: Path,
) -> None:
    det_weights = WEIGHTS_DIR / "packet_cut_detect_3class_yolov8n_960.pt"
    if not det_weights.exists():
        pytest.skip(f"Local detection weights not found: {det_weights}")

    proj = app_ctx.project_manager.create_project(
        "Production E2E 50-Image Batch",
        task_type=TaskType.DETECTION.value,
    )
    model = app_ctx.model_registry.register_model("E2E YOLOv8n", det_weights)

    batch_dir = tmp_path / "batch_50"
    batch_dir.mkdir(parents=True, exist_ok=True)
    # 48 blank/synthetic images (likely 0 detections -> empty tracking) + 1 textured + 1 corrupt
    for i in range(49):
        make_synthetic_image(batch_dir / f"img_{i:03d}.jpg", 160, 160, (20 + i % 40, 60, 120))
    (batch_dir / "corrupt_049.jpg").write_bytes(b"corrupt-bytes")

    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [batch_dir])
    assert ds_sum.total_files_found == 50
    assert ds_sum.corrupt_images == 1

    job = app_ctx.annotation_engine.create_job(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        model_id=model.id,
        task_type=TaskType.DETECTION.value,
        config_snapshot={
            "batch_size": 10,
            "confidence_thresholds": {"default": 0.25},
            "post_processing": {"nms_enabled": True, "nms_iou_threshold": 0.45},
        },
    )
    completed = app_ctx.annotation_engine.run_job(job.id)
    assert completed.status == JobStatus.COMPLETED.value
    assert completed.processed_images == 50
    assert completed.failed_images == 1
    # Verify model was unloaded cleanly after job
    assert app_ctx.inference_engine.active_model_info() is None

    # Verify memory RSS stayed safe for 8 GB laptop
    rss_mb = app_ctx.hardware_manager.current_process_ram_mb()
    assert rss_mb < 3500.0

    # Add a human-approved annotation, then export and verify trusted-only output
    imgs = [im for im in app_ctx.dataset_manager.list_images(ds_sum.dataset.id) if not im.is_corrupt]
    cls_item = app_ctx.class_manager.ensure_classes(proj.id, ["verified_obj"])[0]
    app_ctx.review_engine.create_manual_annotation(
        image_id=imgs[0].id,
        project_id=proj.id,
        class_id=cls_item.id,
        class_index=cls_item.class_index,
        class_name=cls_item.name,
        bbox=[20.0, 20.0, 100.0, 100.0],
    )
    export_dir = tmp_path / "e2e_export"
    _rec, report = app_ctx.export_engine.export_dataset(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="yolo_detection",
        output_dir=export_dir,
        create_zip=True,
    )
    assert report.exported_images == 49
    assert report.exported_annotations == 1
    assert (export_dir / "data.yaml").exists()
