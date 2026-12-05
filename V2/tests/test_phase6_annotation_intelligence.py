"""Phase 6 tests: Annotation Intelligence Engine (3-layer persistence, tiering, YOLO+SAM)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from annotation.intelligence import AnnotationIntelligenceEngine, AnnotationPipelineConfig
from config.settings import ConfigManager, get_v1_shared_models_dir
from core.database import V2Database
from core.project_service import ProjectService
from core.types import ConfidenceCategory, DatasetRole, ModelPrediction, ReviewStatus, TaskType
from dataset.importer import DatasetManager
from engines.sam.engine import SamEngine
from engines.yolo.engine import YoloEngine, YoloInferenceResult


def test_annotation_intelligence_three_layers_tiering_and_real_sam(tmp_path: Path, monkeypatch) -> None:
    shared = get_v1_shared_models_dir()
    if not shared or not (shared / "sam2.1_hiera_tiny.pt").is_file():
        pytest.skip("sam2.1_hiera_tiny.pt not present.")
    sam_pt = shared / "sam2.1_hiera_tiny.pt"

    cfg = ConfigManager(workspace_root=tmp_path).config
    db = V2Database(cfg.database_path)
    ps = ProjectService(db)
    proj = ps.create_project("Phase6", "segmentation")
    ps.add_class(proj.id, "part")

    dm = DatasetManager(db, cfg)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    im1 = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(im1, (50, 40), (190, 180), (240, 240, 240), -1)
    cv2.imwrite(str(img_dir / "img_high_med.png"), im1)
    im2 = np.full((240, 320, 3), 60, dtype=np.uint8)
    cv2.imwrite(str(img_dir / "img_empty_cand.png"), im2)

    ds_sum = dm.import_folder(proj.id, img_dir, dataset_name="Targets", role=DatasetRole.TARGET.value)
    imgs = {im.file_name: im for im in dm.list_images(ds_sum.dataset.id)}

    yolo = YoloEngine()
    sam = SamEngine(device="cpu")

    def _fake_yolo_batch(_weights, batch_imgs, **_kw):
        outs = []
        for idx, arr in enumerate(batch_imgs):
            if int(arr.max()) > 150:
                outs.append(
                    YoloInferenceResult(
                        image_index=0,
                        predictions=[
                            ModelPrediction(
                                class_id=0, class_name="part", confidence=0.93,
                                bbox=[50.0, 40.0, 190.0, 180.0], task_type=TaskType.DETECTION,
                                model_name="yolo11n-seg", model_version="r1",
                            ),
                            # Near-duplicate lower confidence box (should be suppressed)
                            ModelPrediction(
                                class_id=0, class_name="part", confidence=0.72,
                                bbox=[51.0, 41.0, 189.0, 179.0], task_type=TaskType.DETECTION,
                                model_name="yolo11n-seg", model_version="r1",
                            ),
                        ],
                    )
                )
            else:
                outs.append(YoloInferenceResult(image_index=idx, predictions=[]))
        return outs

    monkeypatch.setattr(yolo, "predict_batch", _fake_yolo_batch)
    intel = AnnotationIntelligenceEngine(db, cfg, yolo, sam)

    # First run with auto_approve_high_confidence=False -> must stay pending
    rep1 = intel.annotate_images(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        yolo_weights=Path("yolo11n-seg.pt"),
        sam_weights=sam_pt,
        pipeline_cfg=AnnotationPipelineConfig(auto_approve_high_confidence=False),
    )
    assert rep1.processed_images == 2
    assert imgs["img_empty_cand.png"].id in rep1.no_detection_queue
    assert imgs["img_high_med.png"].id in rep1.high_confidence_queue
    assert rep1.auto_approved_image_ids == []

    # Verify 3 layers persisted separately
    raw_rows = db.query_all("SELECT * FROM raw_yolo_predictions WHERE image_id = ?", (imgs["img_high_med.png"].id,))
    sam_rows = db.query_all("SELECT * FROM sam_proposals WHERE image_id = ?", (imgs["img_high_med.png"].id,))
    ann_rows = db.query_all("SELECT * FROM annotations WHERE image_id = ? AND is_deleted = 0", (imgs["img_high_med.png"].id,))
    hist_rows = db.query_all("SELECT * FROM annotation_history WHERE image_id = ?", (imgs["img_high_med.png"].id,))
    assert len(raw_rows) == 1
    assert len(sam_rows) == 1 and int(sam_rows[0]["accepted_over_yolo"]) == 1
    assert len(ann_rows) == 1
    assert ann_rows[0]["review_status"] == ReviewStatus.PENDING.value
    assert ann_rows[0]["confidence_category"] == ConfidenceCategory.HIGH.value
    assert Path(str(ann_rows[0]["mask_path"])).is_file()
    assert len(hist_rows) >= 1

    # Second run with explicit auto_approve_high_confidence=True -> auto-approves high confidence
    rep2 = intel.annotate_images(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        yolo_weights=Path("yolo11n-seg.pt"),
        sam_weights=sam_pt,
        pipeline_cfg=AnnotationPipelineConfig(auto_approve_high_confidence=True),
    )
    assert imgs["img_high_med.png"].id in rep2.auto_approved_image_ids
    ann_rows2 = db.query_all("SELECT * FROM annotations WHERE image_id = ? AND is_deleted = 0", (imgs["img_high_med.png"].id,))
    assert ann_rows2[0]["review_status"] == ReviewStatus.APPROVED.value
    db.close_all()
