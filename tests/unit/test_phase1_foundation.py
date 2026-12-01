"""Unit and functional tests for Phase 1 Foundation modules."""

from __future__ import annotations

from pathlib import Path
import zipfile

import pytest

from app.core.annotation_types import TaskType
from app.core.context import AppContext
from app.core.exceptions import DatasetError, ProjectError
from app.modules.project_manager.service import ProjectConfig
from tests.conftest import make_synthetic_image


def test_database_migrations_and_backup(app_ctx: AppContext, tmp_path: Path) -> None:
    ok, msg = app_ctx.db.integrity_check()
    assert ok is True
    assert msg.lower() == "ok"

    tables = {
        str(r["name"])
        for r in app_ctx.db.query_all("SELECT name FROM sqlite_master WHERE type = 'table';")
    }
    expected = {
        "projects",
        "datasets",
        "classes",
        "images",
        "models",
        "pipelines",
        "annotation_jobs",
        "job_items",
        "annotations",
        "review_actions",
        "training_runs",
        "exports",
        "settings",
        "schema_migrations",
    }
    assert expected.issubset(tables)

    backup_file = tmp_path / "backup.sqlite3"
    app_ctx.db.backup_to(backup_file)
    assert backup_file.exists() and backup_file.stat().st_size > 0


def test_project_and_class_isolation_and_config_roundtrip(app_ctx: AppContext, tmp_path: Path) -> None:
    p1 = app_ctx.project_manager.create_project(
        name="Fastener Inspection",
        task_type=TaskType.DETECTION.value,
        class_names=["bolt", "washer"],
    )
    p2 = app_ctx.project_manager.create_project(
        name="Wafer Defect Seg",
        task_type=TaskType.SEGMENTATION.value,
        class_names=["scratch", "pit"],
    )

    assert [c.name for c in app_ctx.class_manager.list_classes(p1.id)] == ["bolt", "washer"]
    assert [c.name for c in app_ctx.class_manager.list_classes(p2.id)] == ["scratch", "pit"]

    with pytest.raises(ProjectError):
        app_ctx.class_manager.add_class(p1.id, "bolt")

    cfg = app_ctx.project_manager.get_project_config(p1.id)
    cfg.confidence_thresholds["default"] = 0.42
    cfg.post_processing["nms_iou_threshold"] = 0.55
    app_ctx.project_manager.update_project_config(p1.id, cfg)

    cfg_path = tmp_path / "exported_cfg.json"
    app_ctx.project_manager.save_config_to_file(p1.id, cfg_path)
    assert cfg_path.exists()

    p3 = app_ctx.project_manager.create_project(name="Reloaded Project", task_type=TaskType.DETECTION.value)
    app_ctx.project_manager.load_config_from_file(p3.id, cfg_path)
    reloaded = app_ctx.project_manager.get_project_config(p3.id)
    assert reloaded.confidence_thresholds["default"] == pytest.approx(0.42)
    assert reloaded.post_processing["nms_iou_threshold"] == pytest.approx(0.55)
    assert [c.name for c in app_ctx.class_manager.list_classes(p3.id)] == ["bolt", "washer"]


def test_dataset_import_corrupt_duplicates_and_inspection(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project("Quality Probe", task_type=TaskType.DETECTION.value)
    src_dir = tmp_path / "raw_imgs"
    img1 = make_synthetic_image(src_dir / "train" / "a.jpg", 200, 150, (30, 80, 160))
    img2 = make_synthetic_image(src_dir / "train" / "a_dup.png", 200, 150, (30, 80, 160))
    # Exact byte duplicate of img1
    img1_copy = src_dir / "val" / "a_exact.jpg"
    img1_copy.parent.mkdir(parents=True, exist_ok=True)
    img1_copy.write_bytes(img1.read_bytes())

    corrupt = src_dir / "test" / "broken.jpg"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"not-a-valid-jpeg")

    summary = app_ctx.dataset_manager.import_images(proj.id, [src_dir], copy_to_workspace=False)
    assert summary.total_files_found == 4
    assert summary.valid_images == 3
    assert summary.corrupt_images == 1
    assert img1.exists() and img2.exists() and corrupt.exists()  # Originals untouched

    report = app_ctx.dataset_inspector.inspect_dataset(summary.dataset.id, reverify_files=True)
    assert report.total_images == 4
    assert report.corrupt_images == 1
    assert len(report.exact_duplicate_groups) == 1
    assert report.split_counts["train"] == 2
    assert report.split_counts["val"] == 1
    assert report.split_counts["test"] == 1


def test_yolo_dataset_import_and_label_validation(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project("YOLO Ingest", task_type=TaskType.SEGMENTATION.value)
    yolo_dir = tmp_path / "yolo_ds"
    (yolo_dir / "images" / "train").mkdir(parents=True)
    (yolo_dir / "labels" / "train").mkdir(parents=True)
    (yolo_dir / "data.yaml").write_text("names:\n  0: gear\n  1: shaft\n", encoding="utf-8")

    make_synthetic_image(yolo_dir / "images" / "train" / "ok_box.jpg", 100, 100)
    (yolo_dir / "labels" / "train" / "ok_box.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    make_synthetic_image(yolo_dir / "images" / "train" / "ok_seg.png", 100, 100)
    (yolo_dir / "labels" / "train" / "ok_seg.txt").write_text("1 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n", encoding="utf-8")

    make_synthetic_image(yolo_dir / "images" / "train" / "empty.jpg", 100, 100)
    (yolo_dir / "labels" / "train" / "empty.txt").write_text("", encoding="utf-8")

    make_synthetic_image(yolo_dir / "images" / "train" / "missing.jpg", 100, 100)

    make_synthetic_image(yolo_dir / "images" / "train" / "bad.jpg", 100, 100)
    (yolo_dir / "labels" / "train" / "bad.txt").write_text("0 1.4 0.5 0.2 0.2\n", encoding="utf-8")

    summary = app_ctx.dataset_manager.import_yolo_dataset(proj.id, yolo_dir)
    assert summary.valid_images == 5
    assert summary.imported_annotations == 2

    report = app_ctx.dataset_inspector.inspect_dataset(summary.dataset.id)
    assert report.class_distribution == {"gear": 1, "shaft": 1}
    assert "missing.jpg" in report.missing_label_images
    assert "empty.jpg" in report.empty_label_images
    assert len(report.invalid_label_issues) == 1


def test_zip_import_and_zip_slip_protection(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project("ZIP Test")
    src = tmp_path / "zip_src"
    img = make_synthetic_image(src / "sample.png", 120, 90)
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.write(img, arcname="sample.png")

    summary = app_ctx.dataset_manager.import_zip(proj.id, good_zip)
    assert summary.valid_images == 1

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escaped.txt", "bad")

    with pytest.raises(DatasetError):
        app_ctx.dataset_manager.import_zip(proj.id, evil_zip)
