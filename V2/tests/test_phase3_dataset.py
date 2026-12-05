"""Phase 3 tests: Dataset Intelligence Engine (import, inspection, duplicates, leakage, reports)."""

from __future__ import annotations

from pathlib import Path
import zipfile

import cv2
import numpy as np

from config.settings import ConfigManager
from core.database import V2Database
from core.project_service import ProjectService
from core.types import DatasetRole
from dataset.importer import DatasetManager
from dataset.inspector import DatasetInspector


def _make_sample_image(path: Path, color: tuple[int, int, int], box: tuple[int, int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((120, 160, 3), 25, dtype=np.uint8)
    cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), color, -1)
    cv2.imwrite(str(path), img)


def test_dataset_import_zip_folder_corrupt_duplicates_and_leakage(tmp_path: Path) -> None:
    cfg = ConfigManager(workspace_root=tmp_path / "v2_ws").config
    db = V2Database(cfg.database_path)
    ps = ProjectService(db)
    proj = ps.create_project("Phase3", "segmentation")
    dm = DatasetManager(db, cfg)
    insp = DatasetInspector(db, dm)

    # Create Reference YOLO segmentation ZIP with train/val leakage + corrupt file
    ref_src = tmp_path / "ref_src"
    _make_sample_image(ref_src / "images" / "train" / "part_a.png", (230, 230, 230), (20, 20, 90, 80))
    # Exact duplicate in val -> split leakage + exact duplicate
    _make_sample_image(ref_src / "images" / "val" / "part_a_copy.png", (230, 230, 230), (20, 20, 90, 80))
    # Corrupt image
    (ref_src / "images" / "train" / "broken.png").write_bytes(b"not-an-image")

    (ref_src / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (ref_src / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (ref_src / "labels" / "train" / "part_a.txt").write_text("0 0.125 0.166 0.5625 0.166 0.5625 0.666 0.125 0.666\n", encoding="utf-8")
    (ref_src / "labels" / "val" / "part_a_copy.txt").write_text("0 0.125 0.166 0.5625 0.166 0.5625 0.666 0.125 0.666\n", encoding="utf-8")
    (ref_src / "labels" / "train" / "broken.txt").write_text("", encoding="utf-8")
    (ref_src / "data.yaml").write_text("names:\n  0: widget\n", encoding="utf-8")

    zip_file = tmp_path / "ref_bundle.zip"
    with zipfile.ZipFile(zip_file, "w") as zf:
        for f in ref_src.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(ref_src))

    ref_sum = dm.import_zip(proj.id, zip_file, dataset_name="RefZip", role=DatasetRole.REFERENCE.value)
    assert ref_sum.dataset.role == "reference"
    assert ref_sum.valid_images == 2
    assert ref_sum.corrupt_images == 1
    assert ref_sum.imported_annotations == 2

    # Create Target folder (preserving original files untouched)
    tgt_src = tmp_path / "tgt_src"
    _make_sample_image(tgt_src / "t1.png", (100, 220, 120), (30, 30, 100, 90))
    orig_bytes = (tgt_src / "t1.png").read_bytes()
    tgt_sum = dm.import_folder(proj.id, tgt_src, dataset_name="TgtFolder", role=DatasetRole.TARGET.value)
    assert tgt_sum.dataset.role == "target"
    assert tgt_sum.valid_images == 1
    assert (tgt_src / "t1.png").read_bytes() == orig_bytes

    # Stable IDs & reports
    report = insp.inspect_dataset(ref_sum.dataset.id, reverify_files=True)
    assert report.corrupt_images == 1
    assert report.total_annotations == 2
    assert report.class_distribution == {"widget": 2}
    assert len(report.exact_duplicate_groups) == 1
    assert len(report.leakage_groups) == 1

    files = insp.write_reports(report, cfg.reports_dir)
    assert files["json"].is_file() and files["classes_csv"].is_file() and files["duplicates_csv"].is_file()
    db.close_all()


def test_roboflow_split_first_yolo_folder_import_and_empty_negatives(tmp_path: Path) -> None:
    cfg = ConfigManager(workspace_root=tmp_path / "v2_rf").config
    db = V2Database(cfg.database_path)
    ps = ProjectService(db)
    proj = ps.create_project("RoboflowLayout", "segmentation")
    dm = DatasetManager(db, cfg)

    rf_root = tmp_path / "rf_ds"
    _make_sample_image(rf_root / "train" / "images" / "a.jpg", (230, 230, 230), (20, 20, 90, 80))
    _make_sample_image(rf_root / "train" / "images" / "neg.jpg", (40, 40, 40), (10, 10, 12, 12))
    _make_sample_image(rf_root / "valid" / "images" / "b.jpg", (80, 200, 240), (40, 30, 130, 100))
    (rf_root / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (rf_root / "valid" / "labels").mkdir(parents=True, exist_ok=True)
    (rf_root / "train" / "labels" / "a.txt").write_text("0 0.125 0.166 0.5625 0.166 0.5625 0.666 0.125 0.666\n", encoding="utf-8")
    (rf_root / "train" / "labels" / "neg.txt").write_text("", encoding="utf-8")
    (rf_root / "valid" / "labels" / "b.txt").write_text("0 0.25 0.25 0.8125 0.25 0.8125 0.833 0.25 0.833\n", encoding="utf-8")
    (rf_root / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\nnames: ['Acid']\n", encoding="utf-8")

    summary = dm.import_folder(proj.id, rf_root, dataset_name="RF", role=DatasetRole.REFERENCE.value)
    assert summary.valid_images == 3
    assert summary.imported_annotations == 2
    assert summary.label_issues == []
    imgs = dm.list_images(summary.dataset.id)
    assert all(im.annotation_status == "approved" for im in imgs)
    db.close_all()
