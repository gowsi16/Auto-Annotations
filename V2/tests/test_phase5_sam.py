"""Phase 5 tests: SAM2/MobileSAM refinement, quality gating, and YOLO fallback preservation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from config.settings import get_v1_shared_models_dir
from core.types import ModelPrediction, TaskType
from engines.sam.engine import SamEngine, SamRefinementCriteria


def test_real_sam2_box_and_point_refinement(tmp_path: Path) -> None:
    shared = get_v1_shared_models_dir()
    if not shared or not (shared / "sam2.1_hiera_tiny.pt").is_file():
        pytest.skip("sam2.1_hiera_tiny.pt not present.")
    sam_pt = shared / "sam2.1_hiera_tiny.pt"

    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(img, (70, 50), (230, 190), (240, 240, 240), -1)

    sam = SamEngine(device="cpu", imgsz=1024)
    raw = sam.predict_raw(sam_pt, img, bboxes=[[65.0, 45.0, 235.0, 195.0]])
    assert len(raw) == 1
    mask, score = raw[0]
    assert mask.shape == (240, 320)
    assert int(mask.sum()) > 5000
    assert 0.0 <= score <= 1.0

    # Refine YOLO detection proposal while preserving class_id and class_name
    yolo_det = ModelPrediction(
        class_id=3,
        class_name="bracket",
        confidence=0.91,
        bbox=[65.0, 45.0, 235.0, 195.0],
        task_type=TaskType.DETECTION,
        model_name="yolo11n",
        model_version="1.0",
    )
    proposals = sam.refine_yolo_proposals(sam_pt, img, [yolo_det])
    assert len(proposals) == 1
    prop = proposals[0]
    assert prop.accepted_over_yolo is True
    assert prop.yolo_prediction.class_id == 3
    assert prop.yolo_prediction.class_name == "bracket"
    assert prop.polygon is not None and len(prop.polygon[0]) >= 3
    assert prop.quality_metrics["area_px"] > 5000

    # Point prompt mode also works
    pt_props = sam.refine_yolo_proposals(
        sam_pt,
        img,
        [yolo_det],
        criteria=SamRefinementCriteria(prompt_mode="point", min_box_iou=0.3),
    )
    assert len(pt_props) == 1 and pt_props[0].polygon is not None
    sam.unload()


def test_sam_preserves_good_yolo_mask_when_sam_degrades(monkeypatch) -> None:
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    good_yolo_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(good_yolo_mask, (40, 40), (140, 140), 1, -1)
    yolo_poly = [[[40.0, 40.0], [140.0, 40.0], [140.0, 140.0], [40.0, 140.0]]]
    yolo_seg = ModelPrediction(
        class_id=1,
        class_name="panel",
        confidence=0.88,
        bbox=[40.0, 40.0, 140.0, 140.0],
        polygon=yolo_poly,
        mask=good_yolo_mask,
        task_type=TaskType.SEGMENTATION,
    )

    sam = SamEngine(device="cpu")
    monkeypatch.setattr(sam, "load", lambda _p: None)
    # Return tiny off-target mask that diverges from YOLO mask
    bad_sam_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(bad_sam_mask, (5, 5), (15, 15), 1, -1)
    monkeypatch.setattr(sam, "predict_raw", lambda *_a, **_kw: [(bad_sam_mask, 0.25)])

    proposals = sam.refine_yolo_proposals(Path("dummy_sam.pt"), img, [yolo_seg])
    assert len(proposals) == 1
    prop = proposals[0]
    assert prop.accepted_over_yolo is False
    assert prop.needs_review is True
    assert prop.polygon == yolo_poly
    assert prop.fallback_reason != ""
