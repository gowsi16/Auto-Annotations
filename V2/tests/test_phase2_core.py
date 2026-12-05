"""Phase 2 unit tests: isolated config, geometry, image IO, DB epochs, and projects."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config.settings import ConfigManager
from core.database import V2Database
from core.geometry import (
    binary_mask_to_polygons,
    bbox_from_polygon,
    compute_iou,
    compute_mask_iou,
    mask_quality_metrics,
    polygon_to_binary_mask,
    validate_geometry,
)
from core.image_io import compute_dhash, compute_sha256, probe_image
from core.project_service import ProjectService


def test_v2_config_isolation_and_dirs(tmp_path: Path) -> None:
    cm = ConfigManager(workspace_root=tmp_path)
    cfg = cm.config
    assert cfg.workspace_root == tmp_path
    assert cfg.database_path == tmp_path / "data" / "v2_annotations.sqlite3"
    assert cfg.exports_dir.is_dir()
    assert cfg.reports_dir.is_dir()
    assert cfg.models_dir.is_dir()
    assert cfg.projects_dir.is_dir()
    cm.save()
    assert cfg.settings_file.is_file()


def test_geometry_and_mask_quality_helpers() -> None:
    assert abs(compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1.0) < 1e-6
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (60, 70), 1, -1)
    polys = binary_mask_to_polygons(mask, simplify_epsilon=1.0)
    assert polys is not None and len(polys) == 1
    box = bbox_from_polygon(polys)
    assert box is not None and box[0] <= 21 and box[2] >= 59
    reconstructed = polygon_to_binary_mask(polys, 100, 100)
    assert compute_mask_iou(mask, reconstructed) > 0.90
    qm = mask_quality_metrics(mask, prompt_bbox=[20, 20, 61, 71])
    assert not qm["is_empty"]
    assert qm["solidity"] > 0.95
    assert qm["quality_score"] > 0.85
    assert validate_geometry(box, polys, 100, 100, require_polygon=True) == []


def test_image_probe_and_db_epoch_safety(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    arr = np.full((64, 80, 3), 128, dtype=np.uint8)
    cv2.rectangle(arr, (10, 10), (40, 40), (255, 255, 255), -1)
    cv2.imwrite(str(img_path), arr)

    probe = probe_image(img_path)
    assert probe.is_valid and (probe.width, probe.height) == (80, 64)
    assert len(compute_sha256(img_path)) == 64
    assert len(compute_dhash(img_path)) == 16

    db = V2Database(tmp_path / "v2.sqlite3")
    ps = ProjectService(db)
    proj = ps.create_project("Test V2", "segmentation")
    cls_a = ps.add_class(proj.id, "part")
    assert cls_a.class_index == 0
    db.close_all()
    assert len(ps.list_projects()) == 1
    db.close_all()
