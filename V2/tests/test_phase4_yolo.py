"""Phase 4 tests: YOLO detection & segmentation adapters + local model registry."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from config.settings import ConfigManager, get_v1_shared_models_dir
from core.database import V2Database
from core.exceptions import ModelError
from core.types import TaskType
from engines.registry import ModelRegistry
from engines.yolo.engine import YoloEngine


def test_registry_discovers_only_yolo_and_sam(tmp_path: Path) -> None:
    cfg = ConfigManager(workspace_root=tmp_path).config
    db = V2Database(cfg.database_path)
    reg = ModelRegistry(db, cfg)
    found = reg.discover_local_models(include_shared_models=True)
    shared = get_v1_shared_models_dir()
    if shared and (shared / "yolo11n-seg.pt").is_file():
        yolos = reg.list_yolo_models()
        sams = reg.list_sam_models()
        assert any(m.name == "yolo11n-seg" and m.task_type == TaskType.SEGMENTATION.value for m in yolos)
        assert any(m.name == "yolo11n" and m.task_type == TaskType.DETECTION.value for m in yolos)
        assert any("sam2" in m.name for m in sams)
        assert len(found) >= 3

    bad_file = tmp_path / "not_a_model.txt"
    bad_file.write_text("dummy", encoding="utf-8")
    with pytest.raises(ModelError):
        reg.register_checkpoint(bad_file)
    db.close_all()


def test_real_yolo_detection_and_segmentation_engines() -> None:
    shared = get_v1_shared_models_dir()
    assert shared is not None
    seg_pt = shared / "yolo11n-seg.pt"
    det_pt = shared / "yolo11n.pt"
    if not seg_pt.is_file() or not det_pt.is_file():
        pytest.skip("Local YOLO checkpoints not present.")

    engine = YoloEngine()
    img = np.full((320, 320, 3), 114, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (240, 260), (200, 180, 120), -1)

    det_res = engine.predict_batch(det_pt, [img], task_type="detection", imgsz=320, conf=0.05, device="cpu")
    assert len(det_res) == 1
    assert det_res[0].metadata["task_type"] == "detection"

    seg_res = engine.predict_batch(seg_pt, [img], task_type="segmentation", imgsz=320, conf=0.05, device="cpu")
    assert len(seg_res) == 1
    assert seg_res[0].metadata["task_type"] == "segmentation"
    for pred in seg_res[0].predictions:
        assert pred.bbox is not None
        assert pred.task_type == TaskType.SEGMENTATION
    engine.unload()
