"""Phase 12 tests: 11-page V2 UI navigation, zero VLM leakage, full E2E pipeline & smoke CLI."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from annotation.intelligence import AnnotationPipelineConfig
from app import V2ApplicationContext
from core.types import DatasetRole, ModelPrediction, TaskType
from engines.yolo.engine import YoloInferenceResult
from ui.main_window import NAV_ITEMS, V2MainWindow


def test_v2_contains_zero_qwen_gemini_openai_references() -> None:
    v2_root = Path(__file__).resolve().parents[1]
    forbidden = ("qwen", "gemini", "openai", "ollama")
    offenders: list[str] = []
    for py_file in v2_root.rglob("*.py"):
        if py_file.name == "test_phase12_ui_and_e2e.py":
            continue
        text = py_file.read_text(encoding="utf-8").lower()
        for tok in forbidden:
            if tok in text:
                offenders.append(f"{py_file}: contains '{tok}'")
    assert offenders == [], f"Forbidden VLM references found in V2: {offenders}"


def test_ui_all_11_pages_and_end_to_end_pipeline(qtbot, tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    def _fail_modal(_parent, title, text, *args, **kwargs):
        raise AssertionError(f"Unexpected modal dialog '{title}': {text}")

    monkeypatch.setattr(QMessageBox, "warning", _fail_modal)
    monkeypatch.setattr(QMessageBox, "critical", _fail_modal)

    ctx = V2ApplicationContext(workspace_root=tmp_path, auto_discover_models=True)
    proj = ctx.projects.create_project("V2 E2E", TaskType.SEGMENTATION.value)
    ctx.set_active_project(proj.id)

    # Create Reference seed YOLO dataset + Target dataset
    seed_dir = tmp_path / "seed_ds"
    (seed_dir / "images").mkdir(parents=True)
    (seed_dir / "labels").mkdir(parents=True)
    for idx in range(3):
        img = np.full((64, 64, 3), 25 + idx * 40, dtype=np.uint8)
        if idx % 2 == 0:
            cv2.line(img, (0, 0), (63, 63), (200, 120, 40), 3)
        else:
            cv2.line(img, (63, 0), (0, 63), (40, 200, 120), 3)
        cv2.rectangle(img, (12 + idx * 4, 12), (48, 48), (245, 245, 245), -1)
        cv2.imwrite(str(seed_dir / "images" / f"seed_{idx}.png"), img)
        x1, y1, x2, y2 = (12 + idx * 4) / 64.0, 12 / 64.0, 48 / 64.0, 48 / 64.0
        (seed_dir / "labels" / f"seed_{idx}.txt").write_text(
            f"0 {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}\n",
            encoding="utf-8",
        )
    (seed_dir / "data.yaml").write_text("names:\n  0: widget\n", encoding="utf-8")
    ref = ctx.datasets.import_yolo_folder(proj.id, seed_dir, dataset_name="Seed", role=DatasetRole.REFERENCE.value)

    tgt_dir = tmp_path / "tgt_ds"
    tgt_dir.mkdir()
    for idx in range(2):
        arr = np.full((64, 64, 3), 40 + idx * 50, dtype=np.uint8)
        cv2.rectangle(arr, (14, 14), (50, 50), (240, 240, 240), -1)
        cv2.imwrite(str(tgt_dir / f"t_{idx}.png"), arr)
    tgt = ctx.datasets.import_folder(proj.id, tgt_dir, dataset_name="Target", role=DatasetRole.TARGET.value)
    ctx.set_active_project(proj.id)

    # Open MainWindow and visit all 11 pages cleanly
    win = V2MainWindow(ctx)
    qtbot.addWidget(win)
    assert len(NAV_ITEMS) == 11
    for key, _lbl in NAV_ITEMS:
        win.navigate_to(key)
        assert win._stack.currentWidget() is win._pages[key]

    # Exercise Seed Prep page UI
    win.navigate_to("seed_prep")
    win._pages["seed_prep"]._build()
    assert ctx.active_round1_prepared is not None

    # Exercise Annotation Engine + Active Learning + Review Studio + Final Export via context
    monkeypatch.setattr(
        ctx.yolo_engine,
        "predict_batch",
        lambda _w, imgs, **_kw: [
            YoloInferenceResult(
                image_index=i,
                predictions=[
                    ModelPrediction(
                        class_id=0,
                        class_name="widget",
                        confidence=0.80,
                        bbox=[14.0, 14.0, 50.0, 50.0],
                        polygon=[[[14.0, 14.0], [50.0, 14.0], [50.0, 50.0], [14.0, 50.0]]],
                        task_type=TaskType.SEGMENTATION,
                    )
                ],
            )
            for i, _ in enumerate(imgs)
        ],
    )
    rep = ctx.intelligence.annotate_images(
        project_id=proj.id,
        dataset_id=tgt.dataset.id,
        yolo_weights=Path("dummy.pt"),
        sam_weights=None,
        pipeline_cfg=AnnotationPipelineConfig(auto_approve_high_confidence=False),
    )
    assert rep.processed_images == 2

    win.navigate_to("active_learning")
    win._pages["active_learning"]._rank()
    assert len(ctx.active_review_queue_ids) == 2

    win.navigate_to("review")
    review_pg = win._pages["review"]
    review_pg.refresh()
    review_pg._approve_all()
    assert ctx.review.get_image_annotations(ctx.datasets.list_images(tgt.dataset.id)[0].id)[0].review_status == "approved"

    # Approve remaining target image and export + validate via ValidationReportsPage
    for im in ctx.datasets.list_images(tgt.dataset.id):
        ctx.review.approve_all_pending_on_image(im.id)

    win.navigate_to("reports")
    win._pages["reports"]._export_and_validate()
    final_dir = ctx.config.exports_dir / "final_dataset"
    assert (final_dir / "data.yaml").is_file()
    assert (final_dir / "reports" / "validation_report.json").is_file()
    win.close()


def test_v2_main_cli_smoke_test(tmp_path: Path) -> None:
    v2_main = Path(__file__).resolve().parents[1] / "main.py"
    env = dict(**__import__("os").environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [sys.executable, str(v2_main), "--data-dir", str(tmp_path), "--smoke-test"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, f"V2 smoke-test failed:\n{proc.stdout}\n{proc.stderr}"
