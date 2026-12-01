"""Integration tests for Phase 4 real MP4 extraction, SAM2/MobileSAM refinement, and batch pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.annotation_types import JobStatus, ReviewStatus, TaskType
from app.core.context import AppContext
from app.modules.model_adapters.base import AdapterType
from app.ui.main_window import MainWindow

WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "model-weights"
SAM_DIR = Path(__file__).resolve().parents[3] / "jewel-segmentation-tests" / "models"
VIDEO_PATH = Path(__file__).resolve().parents[3] / "HL_Mando-Dataset" / "Phase_2.mp4"


def test_real_video_frame_extraction(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project("Video Extraction", task_type=TaskType.DETECTION.value)
    src_video = VIDEO_PATH
    if not src_video.exists():
        # Create valid synthetic MP4 fallback if sample video absent
        src_video = tmp_path / "sample.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(src_video), fourcc, 10.0, (160, 120))
        for i in range(10):
            frame = np.full((120, 160, 3), i * 20, dtype=np.uint8)
            writer.write(frame)
        writer.release()

    summary = app_ctx.dataset_manager.import_video(
        project_id=proj.id,
        video_path=src_video,
        frame_stride=5,
        max_frames=3,
    )
    assert summary.valid_images >= 1
    assert summary.valid_images <= 3
    imgs = app_ctx.dataset_manager.list_images(summary.dataset.id)
    assert all(Path(im.file_path).exists() for im in imgs)


def test_real_sam2_and_mobilesam_refinement_pipeline(qtbot, app_ctx: AppContext, tmp_path: Path) -> None:
    det_weights = WEIGHTS_DIR / "packet_cut_detect_3class_yolov8n_960.pt"
    sam2_weights = SAM_DIR / "sam2_t.pt"
    mobilesam_weights = SAM_DIR / "mobile_sam.pt"
    frames_dir = Path(__file__).resolve().parents[3] / "HL_Mando-Dataset" / "Extracted_Frames"

    if not (det_weights.exists() and (sam2_weights.exists() or mobilesam_weights.exists())):
        pytest.skip("Required local YOLO + SAM2/MobileSAM weights not found.")

    det_rec = app_ctx.model_registry.register_model("YOLO Det", det_weights)
    sam_path = mobilesam_weights if mobilesam_weights.exists() else sam2_weights
    sam_rec = app_ctx.model_registry.register_model("SAM Refiner", sam_path)

    proj = app_ctx.project_manager.create_project("Auto Seg Pipeline", task_type=TaskType.DETECTION.value)
    img_dir = tmp_path / "frames"
    img_dir.mkdir()

    # Copy 2 real frames into temp test dir (never touching originals)
    sample_frames = sorted(frames_dir.glob("*.jpg"))[:2] if frames_dir.exists() else []
    if not sample_frames:
        arr = np.full((320, 320, 3), 40, dtype=np.uint8)
        cv2.rectangle(arr, (60, 60), (240, 240), (220, 180, 90), -1)
        p = img_dir / "f1.jpg"
        cv2.imwrite(str(p), arr)
    else:
        for f in sample_frames:
            (img_dir / f.name).write_bytes(f.read_bytes())

    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [img_dir])
    job = app_ctx.annotation_engine.create_job(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        model_id=det_rec.id,
        refinement_model_id=sam_rec.id,
        task_type=TaskType.DETECTION.value,
        config_snapshot={
            "batch_size": 2,
            "confidence_thresholds": {"default": 0.15},
            "post_processing": {"nms_enabled": True, "nms_iou_threshold": 0.45},
        },
    )

    completed = app_ctx.annotation_engine.run_job(job.id)
    assert completed.status == JobStatus.COMPLETED.value
    assert completed.processed_images == ds_sum.valid_images
    assert completed.report["duration_seconds"] >= 0.0

    # Also directly verify Sam2Adapter + MobileSamAdapter interactive refinement if present
    imgs = app_ctx.dataset_manager.list_images(ds_sum.dataset.id)
    bgr = cv2.imread(imgs[0].file_path)
    assert bgr is not None

    if sam2_weights.exists():
        sam2_m = app_ctx.model_registry.register_model("SAM2 Test", sam2_weights)
        assert sam2_m.adapter_type == AdapterType.SAM2.value
        res = app_ctx.refinement_engine.segment_from_point(imgs[0], (bgr.shape[1] / 2.0, bgr.shape[0] / 2.0), sam2_m.id)
        assert res is not None and len(res[1][0]) >= 3
        assert Path(res[2]).exists()

    app_ctx.set_active_project(proj.id)
    win = MainWindow(app_ctx)
    qtbot.addWidget(win)
    win.navigate_to("pipelines")
    win.navigate_to("jobs")
    assert win._pages["jobs"].jobs_table.rowCount() >= 1
    win.close()
