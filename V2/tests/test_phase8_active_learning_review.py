"""Phase 8 tests: Active Learning strategies, weighting, and Human Review Studio transitions."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from active_learning.sampler import ActiveLearningEngine, SamplingWeights
from config.settings import ConfigManager
from core.database import V2Database
from core.project_service import ProjectService
from core.types import AnnotationRecord, DatasetRole, ImageStatus, ReviewStatus, TaskType, new_uuid
from dataset.importer import DatasetManager
from review.service import ReviewService


def test_active_learning_strategies_and_human_review_workflow(tmp_path: Path) -> None:
    cfg = ConfigManager(workspace_root=tmp_path).config
    db = V2Database(cfg.database_path)
    ps = ProjectService(db)
    proj = ps.create_project("Phase8", "segmentation")
    ps.add_class(proj.id, "bolt")
    ps.add_class(proj.id, "crack")

    dm = DatasetManager(db, cfg)
    img_dir = tmp_path / "target_imgs"
    img_dir.mkdir()
    for idx, name in enumerate(("easy.png", "uncertain.png", "poor_mask.png")):
        arr = np.full((120, 160, 3), 40 + idx * 40, dtype=np.uint8)
        cv2.rectangle(arr, (20 + idx * 10, 20), (80 + idx * 10, 90), (250, 250, 250), -1)
        cv2.imwrite(str(img_dir / name), arr)

    tgt = dm.import_folder(proj.id, img_dir, dataset_name="Targets", role=DatasetRole.TARGET.value)
    imgs = {im.file_name: im for im in dm.list_images(tgt.dataset.id)}

    def _insert_pred(im_id: str, cls_name: str, conf: float, q_score: float, fallback: bool = False) -> str:
        aid = new_uuid()
        dm._insert_annotations([
            AnnotationRecord(
                id=aid,
                image_id=im_id,
                project_id=proj.id,
                class_index=0 if cls_name == "bolt" else 1,
                class_name=cls_name,
                task_type=TaskType.SEGMENTATION.value,
                confidence=conf,
                bbox=[20.0, 20.0, 80.0, 90.0],
                polygon=[[[20.0, 20.0], [80.0, 20.0], [80.0, 90.0], [20.0, 90.0]]],
                review_status=ReviewStatus.PENDING.value,
                metadata={
                    "sam_model": "sam2.1_hiera_tiny",
                    "sam_accepted": not fallback,
                    "quality_metrics": {"quality_score": q_score},
                    "yolo_sam_mask_iou": 0.9 if not fallback else 0.25,
                },
            )
        ])
        return aid

    _insert_pred(imgs["easy.png"].id, "bolt", 0.95, 0.94, fallback=False)
    unc_ann = _insert_pred(imgs["uncertain.png"].id, "crack", 0.48, 0.85, fallback=False)
    _insert_pred(imgs["poor_mask.png"].id, "bolt", 0.72, 0.22, fallback=True)

    al = ActiveLearningEngine(db, cfg)
    for strategy in ("weighted_composite", "least_confidence", "margin", "entropy", "mask_quality", "disagreement", "class_imbalance", "diversity", "random"):
        q = al.select_batch(
            project_id=proj.id,
            target_dataset_id=tgt.dataset.id,
            round_number=1,
            batch_size=3,
            mode=strategy,
            weights=SamplingWeights(),
            model_version="round-1",
        )
        assert len(q.ranked_samples) == 3
        assert Path(q.report_path).is_file()

    q_conf = al.select_batch(
        project_id=proj.id,
        target_dataset_id=tgt.dataset.id,
        mode="least_confidence",
        batch_size=3,
    )
    assert q_conf.ranked_samples[0].file_name == "uncertain.png"

    q_mask = al.select_batch(
        project_id=proj.id,
        target_dataset_id=tgt.dataset.id,
        mode="mask_quality",
        batch_size=3,
    )
    assert q_mask.ranked_samples[0].file_name == "poor_mask.png"

    # Human review workflow + audit history
    rev = ReviewService(db)
    corrected = rev.correct_annotation(
        unc_ann,
        class_name="crack",
        polygon=[[[25.0, 25.0], [85.0, 25.0], [85.0, 95.0], [25.0, 95.0]]],
    )
    assert corrected.review_status == ReviewStatus.CORRECTED.value
    assert corrected.is_ground_truth is True
    assert dm.get_image(imgs["uncertain.png"].id).annotation_status == ImageStatus.CORRECTED.value

    manual = rev.add_manual_annotation(
        image_id=imgs["easy.png"].id,
        class_name="bolt",
        polygon=[[[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]]],
    )
    rev.approve_all_pending_on_image(imgs["easy.png"].id)
    assert dm.get_image(imgs["easy.png"].id).annotation_status == ImageStatus.CORRECTED.value

    rev.reject_annotation(manual.id)
    hist = rev.get_annotation_history(imgs["uncertain.png"].id)
    assert len(hist) >= 1 and hist[0]["action_type"] == "corrected"
    db.close_all()
