"""Phases 9-11 tests: Round 2 retraining/comparison, Final Auto-Annotation resume, Validation & Export."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from annotation.final_annotator import FinalAutoAnnotator
from annotation.intelligence import AnnotationIntelligenceEngine, AnnotationPipelineConfig
from config.settings import ConfigManager, get_v1_shared_models_dir
from core.database import V2Database
from core.exceptions import JobCancelledError
from core.project_service import ProjectService
from core.types import AnnotationRecord, DatasetRole, ImageStatus, ModelPrediction, ReviewStatus, TaskType, new_uuid
from core.workers import CancellationToken
from dataset.importer import DatasetManager
from engines.registry import ModelRegistry
from engines.sam.engine import SamEngine
from engines.yolo.engine import YoloEngine, YoloInferenceResult
from evaluation.comparator import RoundComparator
from evaluation.validator import DatasetValidator
from export.yolo_exporter import YoloDatasetExporter
from review.service import ReviewService
from training.retrainer import ActiveLearningRetrainer
from training.seed_preparer import SeedDatasetPreparer
from training.trainer import TrainingConfig, YoloTrainer


def _write_seg_pair(img_dir: Path, lbl_dir: Path, stem: str, box: tuple[int, int, int, int], pattern_idx: int = 0) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = box
    img = np.full((64, 64, 3), 25 + (pattern_idx * 45) % 150, dtype=np.uint8)
    if pattern_idx % 2 == 0:
        cv2.line(img, (0, 0), (63, 63), (200, 120, 40), 3)
    else:
        cv2.line(img, (63, 0), (0, 63), (40, 200, 120), 3)
    if pattern_idx % 3 == 0:
        cv2.circle(img, (12, 52), 8, (180, 180, 250), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (245, 245, 245), -1)
    cv2.imwrite(str(img_dir / f"{stem}.png"), img)
    (lbl_dir / f"{stem}.txt").write_text(
        f"0 {x1/64:.6f} {y1/64:.6f} {x2/64:.6f} {y1/64:.6f} {x2/64:.6f} {y2/64:.6f} {x1/64:.6f} {y2/64:.6f}\n",
        encoding="utf-8",
    )


def test_round2_retraining_comparison_and_winner_selection(tmp_path: Path) -> None:
    shared = get_v1_shared_models_dir()
    if not shared or not (shared / "yolo11n-seg.pt").is_file():
        pytest.skip("yolo11n-seg.pt not present.")

    cfg = ConfigManager(workspace_root=tmp_path).config
    db = V2Database(cfg.database_path)
    ps = ProjectService(db)
    proj = ps.create_project("Phase9", "segmentation")
    dm = DatasetManager(db, cfg)
    reg = ModelRegistry(db, cfg)
    rev = ReviewService(db)

    ref_src = tmp_path / "seed"
    for i in range(4):
        bx1, by1 = 6 + (i % 2) * 20, 6 + (i // 2) * 20
        _write_seg_pair(ref_src / "images", ref_src / "labels", f"seed_{i}", (bx1, by1, bx1 + 26, by1 + 26), pattern_idx=i)
    (ref_src / "data.yaml").write_text("names:\n  0: part\n", encoding="utf-8")
    ref = dm.import_yolo_folder(proj.id, ref_src, dataset_name="Seed", role=DatasetRole.REFERENCE.value)

    tgt_src = tmp_path / "target"
    tgt_src.mkdir()
    for i in range(2):
        arr = np.full((64, 64, 3), 30, dtype=np.uint8)
        cv2.rectangle(arr, (12, 12), (50, 50), (240, 240, 240), -1)
        cv2.imwrite(str(tgt_src / f"tgt_{i}.png"), arr)
    tgt = dm.import_folder(proj.id, tgt_src, dataset_name="Target", role=DatasetRole.TARGET.value)

    # Human reviews and approves 1 target image (including box-only fallback in segmentation); leaves 1 unreviewed
    tgt_imgs = dm.list_images(tgt.dataset.id)
    rev.add_manual_annotation(
        image_id=tgt_imgs[0].id,
        class_name="part",
        bbox=[12.0, 12.0, 50.0, 50.0],
        polygon=None,
    )

    preparer = SeedDatasetPreparer(db, cfg)
    prep1 = preparer.prepare_round_dataset(
        project_id=proj.id,
        dataset_ids=[ref.dataset.id],
        round_number=1,
        task_type=TaskType.SEGMENTATION.value,
        val_ratio=0.25,
    )
    trainer = YoloTrainer(db, cfg, reg)
    r1 = trainer.train_round(
        project_id=proj.id,
        prepared=prep1,
        train_cfg=TrainingConfig(
            model_weights=shared / "yolo11n-seg.pt",
            task_type=TaskType.SEGMENTATION.value,
            epochs=1,
            imgsz=64,
            batch=2,
            device="cpu",
        ),
    )

    retrainer = ActiveLearningRetrainer(db, cfg, preparer, trainer, RoundComparator(db, cfg, trainer))
    out2 = retrainer.run_round2(
        project_id=proj.id,
        dataset_ids=[ref.dataset.id, tgt.dataset.id],
        round1_prepared=prep1,
        round1_result=r1,
        task_type=TaskType.SEGMENTATION.value,
        epochs=1,
        imgsz=64,
        batch=2,
        device="cpu",
    )
    assert out2.prepared_dataset.round_number == 2
    assert out2.prepared_dataset.validation_digest == prep1.validation_digest
    assert out2.prepared_dataset.train_images == prep1.train_images + 1
    assert out2.comparison.best_round in {1, 2}
    assert Path(out2.comparison.best_checkpoint).is_file()
    assert Path(out2.comparison.report_json_path).is_file()
    assert Path(out2.comparison.report_csv_path).is_file()
    db.close_all()


def test_final_auto_annotation_resume_validation_and_export(tmp_path: Path, monkeypatch) -> None:
    cfg = ConfigManager(workspace_root=tmp_path).config
    db = V2Database(cfg.database_path)
    ps = ProjectService(db)
    proj = ps.create_project("Phase10_11", "segmentation")
    ps.add_class(proj.id, "part")
    dm = DatasetManager(db, cfg)

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in range(4):
        arr = np.full((120, 120, 3), 20 + i * 15, dtype=np.uint8)
        cv2.rectangle(arr, (20, 20), (80, 90), (240, 240, 240), -1)
        cv2.imwrite(str(img_dir / f"item_{i}.png"), arr)
    ds_sum = dm.import_folder(proj.id, img_dir, dataset_name="FinalPool", role=DatasetRole.TARGET.value)

    yolo = YoloEngine()
    sam = SamEngine(device="cpu")

    def _fake_yolo(_w, batch_imgs, **_kw):
        return [
            YoloInferenceResult(
                image_index=idx,
                predictions=[
                    ModelPrediction(
                        class_id=0,
                        class_name="part",
                        confidence=0.92,
                        bbox=[20.0, 20.0, 80.0, 90.0],
                        polygon=[[[20.0, 20.0], [80.0, 20.0], [80.0, 90.0], [20.0, 90.0]]],
                        task_type=TaskType.SEGMENTATION,
                        model_name="yolo11n-seg",
                        model_version="r2",
                    )
                ],
            )
            for idx, _ in enumerate(batch_imgs)
        ]

    monkeypatch.setattr(yolo, "predict_batch", _fake_yolo)
    intel = AnnotationIntelligenceEngine(db, cfg, yolo, sam)
    final_runner = FinalAutoAnnotator(db, cfg, intel)

    # Cancel after 1 batch of 1 image, then resume cleanly without duplicating
    token = CancellationToken()
    call_count = 0

    def _on_prog(cur: int, tot: int, _msg: str) -> None:
        nonlocal call_count
        call_count += 1
        if cur >= 1:
            token.cancel()

    with pytest.raises(JobCancelledError):
        final_runner.create_or_run(
            project_id=proj.id,
            dataset_id=ds_sum.dataset.id,
            yolo_weights=Path("dummy.pt"),
            sam_weights=None,
            pipeline_cfg=AnnotationPipelineConfig(batch_size=1, auto_approve_high_confidence=True),
            progress_cb=_on_prog,
            token=token,
        )

    jobs = final_runner.list_jobs(proj.id)
    assert len(jobs) == 1 and jobs[0]["status"] == "cancelled" and jobs[0]["completed_items"] == 1

    resumed = final_runner.resume_job(
        jobs[0]["id"],
        pipeline_cfg=AnnotationPipelineConfig(batch_size=2, auto_approve_high_confidence=True),
    )
    assert resumed.status == "completed"
    assert resumed.completed_images == 4
    assert resumed.annotations_created == 4

    # Add 1 unreviewed pending image -> must NOT enter final approved export
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    arr = np.full((120, 120, 3), 100, dtype=np.uint8)
    cv2.rectangle(arr, (10, 10), (70, 70), (240, 240, 240), -1)
    cv2.imwrite(str(extra_dir / "pending_only.png"), arr)
    extra_ds = dm.import_folder(proj.id, extra_dir, dataset_name="ExtraUnreviewed", role=DatasetRole.TARGET.value)
    extra_im = dm.list_images(extra_ds.dataset.id)[0]
    dm._insert_annotations([
        AnnotationRecord(
            id=new_uuid(),
            image_id=extra_im.id,
            project_id=proj.id,
            class_index=0,
            class_name="part",
            task_type=TaskType.SEGMENTATION.value,
            confidence=0.60,
            bbox=[10.0, 10.0, 70.0, 70.0],
            polygon=[[[10.0, 10.0], [70.0, 10.0], [70.0, 70.0], [10.0, 70.0]]],
            review_status=ReviewStatus.PENDING.value,
        )
    ])

    exporter = YoloDatasetExporter(db, dm)
    export_dir = cfg.exports_dir / "final_dataset"
    exp_sum = exporter.export_final_dataset(
        project_id=proj.id,
        dataset_ids=[ds_sum.dataset.id, extra_ds.dataset.id],
        output_dir=export_dir,
        task_type=TaskType.SEGMENTATION.value,
        include_approved_only=True,
    )
    assert exp_sum.exported_images == 4  # pending_only.png excluded!
    assert (export_dir / "images" / "train").is_dir()
    assert (export_dir / "images" / "val").is_dir()
    assert (export_dir / "labels" / "train").is_dir()
    assert (export_dir / "labels" / "val").is_dir()
    assert (export_dir / "data.yaml").is_file()
    assert (export_dir / "reports").is_dir()

    validator = DatasetValidator()
    val_res = validator.validate_yolo_export(export_dir, task_type=TaskType.SEGMENTATION.value)
    assert val_res.is_valid is True
    assert val_res.total_images == 4 and val_res.total_labels == 4
    assert (export_dir / "reports" / "validation_report.json").is_file()

    # Corrupt one label file with bad class ID + out of bounds -> validator catches it
    first_lbl = next((export_dir / "labels" / "train").glob("*.txt"))
    first_lbl.write_text("99 1.500000 0.200000 0.400000 0.400000 0.400000 0.600000\n", encoding="utf-8")
    bad_val = validator.validate_yolo_export(export_dir, task_type=TaskType.SEGMENTATION.value, write_report=False)
    assert bad_val.is_valid is False
    assert len(bad_val.invalid_class_ids) == 1
    assert len(bad_val.out_of_bounds_coords) == 1
    db.close_all()
