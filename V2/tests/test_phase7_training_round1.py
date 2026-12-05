"""Phase 7 tests: Seed preparation (zero leakage) and real Round 1 YOLO segmentation training."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from config.settings import ConfigManager, get_v1_shared_models_dir
from core.database import V2Database
from core.project_service import ProjectService
from core.types import DatasetRole, TaskType
from dataset.importer import DatasetManager
from engines.registry import ModelRegistry
from training.seed_preparer import SeedDatasetPreparer
from training.trainer import TrainingConfig, YoloTrainer


def _write_seg_sample(img_dir: Path, lbl_dir: Path, name: str, x1: int, y1: int, x2: int, y2: int) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    img = np.full((64, 64, 3), 30, dtype=np.uint8)
    cv2.rectangle(img, (x1, y1), (x2, y2), (240, 240, 240), -1)
    cv2.imwrite(str(img_dir / f"{name}.png"), img)
    poly = f"0 {x1/64:.6f} {y1/64:.6f} {x2/64:.6f} {y1/64:.6f} {x2/64:.6f} {y2/64:.6f} {x1/64:.6f} {y2/64:.6f}\n"
    (lbl_dir / f"{name}.txt").write_text(poly, encoding="utf-8")


def test_seed_preparation_and_round1_yolo_seg_training(tmp_path: Path) -> None:
    shared = get_v1_shared_models_dir()
    if not shared or not (shared / "yolo11n-seg.pt").is_file():
        pytest.skip("yolo11n-seg.pt not present.")

    cfg = ConfigManager(workspace_root=tmp_path).config
    db = V2Database(cfg.database_path)
    ps = ProjectService(db)
    proj = ps.create_project("Phase7", "segmentation")
    dm = DatasetManager(db, cfg)
    reg = ModelRegistry(db, cfg)

    seed_src = tmp_path / "seed_yolo"
    for idx, name in enumerate(("obj_alpha", "obj_beta", "obj_gamma", "obj_delta")):
        _write_seg_sample(seed_src / "images", seed_src / "labels", name, 10 + idx * 2, 10, 44 + idx * 2, 46)
    # Near-duplicate stem in same dataset -> must stay in same split as obj_alpha (no leakage)
    _write_seg_sample(seed_src / "images", seed_src / "labels", "obj_alpha_flip", 10, 10, 44, 46)
    (seed_src / "data.yaml").write_text("names:\n  0: part\n", encoding="utf-8")

    ref_sum = dm.import_yolo_folder(proj.id, seed_src, dataset_name="SeedGT", role=DatasetRole.REFERENCE.value)
    preparer = SeedDatasetPreparer(db, cfg)
    prep = preparer.prepare_round_dataset(
        project_id=proj.id,
        dataset_ids=[ref_sum.dataset.id],
        round_number=1,
        task_type=TaskType.SEGMENTATION.value,
        val_ratio=0.25,
        seed=42,
    )
    assert prep.train_images >= 1 and prep.val_images >= 1
    assert Path(prep.data_yaml).is_file()
    assert Path(prep.manifest_path).is_file()

    # Check obj_alpha and obj_alpha_flip didn't split across train and val
    manifest = Path(prep.manifest_path).read_text(encoding="utf-8")
    import json
    members = {m["file_name"]: m["split"] for m in json.loads(manifest)["members"]}
    if "obj_alpha.png" in members and "obj_alpha_flip.png" in members:
        assert members["obj_alpha.png"] == members["obj_alpha_flip.png"]

    trainer = YoloTrainer(db, cfg, reg)
    res = trainer.train_round(
        project_id=proj.id,
        prepared=prep,
        train_cfg=TrainingConfig(
            model_weights=shared / "yolo11n-seg.pt",
            task_type=TaskType.SEGMENTATION.value,
            epochs=1,
            imgsz=64,
            batch=2,
            device="cpu",
            workers=0,
        ),
    )
    assert res.status == "completed"
    assert Path(res.best_checkpoint).is_file()
    assert Path(res.last_checkpoint).is_file()
    assert (Path(res.save_dir) / "metrics.json").is_file()
    assert (Path(res.save_dir) / "train_config.json").is_file()
    assert (Path(res.save_dir) / "training.log").is_file()
    db.close_all()
