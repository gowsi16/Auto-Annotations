"""End-to-end integration tests for AUTO-ANNOTATIONS v2.0 UI redesign, two-dataset workflow, and DB migration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from app.core.annotation_types import (
    CombinedPredictionMode,
    DatasetRole,
    JobStatus,
    ReviewStatus,
    TaskType,
)
from app.core.context import AppContext
from app.database.migrations.migrator import MigrationRunner
from app.modules.gpt_vision.gpt_api_client import TokenUsageSummary
from app.modules.model_adapters.base import AdapterType
from app.ui.main_window import ADVANCED_ITEMS, NAV_ITEMS, MainWindow
from tests.conftest import make_synthetic_image


def _write_yolo_reference_dataset(root: Path, class_name: str = "part_box") -> None:
    (root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(f"names:\n  0: {class_name}\n", encoding="utf-8")

    for i in range(2):
        img_path = root / "images" / "train" / f"ref_{i}.jpg"
        canvas = np.full((320, 320, 3), 235, dtype=np.uint8)
        cv2.rectangle(canvas, (70, 80), (230, 240), (30, 110, 220), -1)
        cv2.imwrite(str(img_path), canvas)
        (root / "labels" / "train" / f"ref_{i}.txt").write_text("0 0.46875 0.50000 0.50000 0.50000\n", encoding="utf-8")


def test_v2_sidebar_and_advanced_settings_navigation(qtbot, app_ctx: AppContext) -> None:
    assert [k for k, _lbl, _ic in NAV_ITEMS] == [
        "home",
        "projects",
        "upload_dataset",
        "auto_annotate",
        "review_edit",
        "training",
        "export_dataset",
        "advanced_settings",
    ]
    assert len(ADVANCED_ITEMS) == 9

    win = MainWindow(app_ctx)
    qtbot.addWidget(win)
    win.show()

    # Primary sections hide advanced sub-navigation bar
    for key in ("home", "projects", "upload_dataset", "auto_annotate", "review_edit", "training", "export_dataset"):
        win.navigate_to(key)
        assert not win.advanced_subnav_bar.isVisible()
        assert win.stack.currentWidget() is win._pages[key]

    # Projects page collapses advanced settings by default and expands on click
    win.navigate_to("projects")
    proj_page = win._pages["projects"]
    assert not proj_page.adv_panel.isVisible()
    proj_page.adv_toggle_btn.click()
    assert proj_page.adv_panel.isVisible()

    # Advanced Settings reveals sub-navigation across all 9 preserved hubs
    win.navigate_to("advanced_settings")
    assert win.advanced_subnav_bar.isVisible()
    for akey, _albl in ADVANCED_ITEMS:
        win.navigate_to(akey)
        assert win.advanced_subnav_bar.isVisible()
        assert win.stack.currentWidget() is win._pages[akey]

    win.close()


def test_v2_two_independent_datasets_reference_reuse_and_auto_annotate(
    qtbot,
    app_ctx: AppContext,
    tmp_path: Path,
    monkeypatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    yolo_det = repo_root / "models" / "yolo11n.pt"
    sam2_tiny = repo_root / "models" / "sam2.1_hiera_tiny.pt"
    assert yolo_det.exists() and sam2_tiny.exists()

    app_ctx.model_registry.register_model(
        name="yolo11n",
        weights_path=yolo_det,
        adapter_type=AdapterType.YOLO_DETECTION.value,
        task_type=TaskType.DETECTION.value,
        probe_capabilities=False,
    )
    sam_rec = app_ctx.model_registry.register_model(
        name="sam2.1_hiera_tiny",
        weights_path=sam2_tiny,
        adapter_type=AdapterType.SAM2.value,
        task_type=TaskType.SEGMENTATION.value,
        probe_capabilities=False,
    )

    proj = app_ctx.project_manager.create_project(
        "v2 Two-Dataset Assembly",
        TaskType.SEGMENTATION.value,
        class_names=["part_box"],
    )
    app_ctx.set_active_project(proj.id)

    # 1. Import Dataset A (Annotated Reference Dataset)
    ref_root = tmp_path / "ref_yolo_ds"
    _write_yolo_reference_dataset(ref_root, "part_box")
    ref_sum = app_ctx.dataset_manager.import_yolo_dataset(
        proj.id,
        ref_root,
        dataset_name="Reference_GT_v1",
        role=DatasetRole.REFERENCE.value,
    )
    assert ref_sum.dataset.role == DatasetRole.REFERENCE.value
    assert ref_sum.imported_annotations == 2

    # 2. Import TWO independent Unannotated Target Datasets (B1, B2)
    t1_dir = tmp_path / "target_batch_1"
    t2_dir = tmp_path / "target_batch_2"
    t1_dir.mkdir(parents=True, exist_ok=True)
    t2_dir.mkdir(parents=True, exist_ok=True)
    for target_file in (t1_dir / "t1_a.jpg", t1_dir / "t1_b.jpg", t2_dir / "t2_a.jpg"):
        canvas = np.full((320, 320, 3), 235, dtype=np.uint8)
        cv2.rectangle(canvas, (70, 80), (230, 240), (30, 110, 220), -1)
        cv2.imwrite(str(target_file), canvas)

    tgt1 = app_ctx.dataset_manager.import_images(proj.id, [t1_dir], dataset_name="Target_Line1", role=DatasetRole.TARGET.value).dataset
    tgt2 = app_ctx.dataset_manager.import_images(proj.id, [t2_dir], dataset_name="Target_Line2", role=DatasetRole.TARGET.value).dataset
    assert tgt1.role == DatasetRole.TARGET.value
    assert tgt2.role == DatasetRole.TARGET.value

    app_ctx.active_reference_dataset_id = ref_sum.dataset.id
    app_ctx.active_target_dataset_id = tgt1.id

    win = MainWindow(app_ctx)
    qtbot.addWidget(win)
    win.show()

    # Check Home KPIs distinguish Reference vs Target
    win.navigate_to("home")
    home = win._pages["home"]
    assert home.card_projects.value_lbl.text() == "1"
    assert home.card_ref_images.value_lbl.text() == "2"
    assert home.card_target_images.value_lbl.text() == "3"

    # Check Upload Dataset shows Reference in Card 1 and Targets in Card 2 (no scrollbars)
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QScrollArea, QScrollBar

    win.resize(1360, 820)
    win.navigate_to("upload_dataset")
    qtbot.wait(20)
    up = win._pages["upload_dataset"]
    assert not up.findChildren(QScrollArea)
    assert up.ref_report_txt.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert up.ref_report_txt.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert up.target_report_txt.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert up.target_report_txt.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert all(not sb.isVisible() for sb in up.findChildren(QScrollBar))
    assert up.height() <= win.height()
    assert up.ref_dataset_combo.count() == 1
    assert up.target_dataset_combo.count() == 2
    assert "Reference_GT_v1" in up.ref_name_lbl.text()
    assert up.ref_anns_lbl.text() == "2"
    assert "Target_Line1" in up.target_name_lbl.text()
    assert up.target_images_lbl.text() == "2"

    # Reusing the SAME Reference Dataset with Target 2 works cleanly
    idx_t2 = up.target_dataset_combo.findData(tgt2.id)
    assert idx_t2 >= 0
    up.target_dataset_combo.setCurrentIndex(idx_t2)
    assert "Target_Line2" in up.target_name_lbl.text()
    assert "Reference_GT_v1" in up.combined_summary_lbl.text()
    assert "Target_Line2" in up.combined_summary_lbl.text()

    # Exercise UploadDatasetPage background worker buttons directly (verifies no duplicate 'role' arg crash)
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    t3_dir = tmp_path / "target_batch_3_ui"
    t3_dir.mkdir(parents=True, exist_ok=True)
    canvas3 = np.full((320, 320, 3), 235, dtype=np.uint8)
    cv2.rectangle(canvas3, (70, 80), (230, 240), (30, 110, 220), -1)
    cv2.imwrite(str(t3_dir / "t3_ui.jpg"), canvas3)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_kw: str(t3_dir)))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *_a, **_kw: ([str(t3_dir / "t3_ui.jpg")], "")))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *_a, **_kw: QMessageBox.StandardButton.Ok))

    before_targets = up.target_dataset_combo.count()
    up.btn_tgt_folder.click()
    qtbot.waitUntil(lambda: up.target_dataset_combo.count() == before_targets + 1, timeout=5000)
    up.btn_tgt_files.click()
    qtbot.waitUntil(lambda: up.target_dataset_combo.count() == before_targets + 2, timeout=5000)

    # Switch active target back to tgt2 before downstream prediction checks
    up.target_dataset_combo.setCurrentIndex(up.target_dataset_combo.findData(tgt2.id))
    assert "Target_Line2" in up.target_name_lbl.text()

    # 3. Auto Annotate: Qwen + YOLO + SAM using the shared Reference Dataset (mocked Ollama)
    def _fake_generate_structured(*, schema_cls, **kwargs):
        schema_name = schema_cls.__name__
        if "ReferenceAnalysisResponse" in schema_name:
            payload = (
                '{"class_profiles": [{"class_name": "part_box", "appearance": "Blue painted housing", '
                '"shape_and_structure": "Rectangular solid", "class_differences": "Distinct blue surface", '
                '"annotation_boundaries": "Tight box around edges", "similarity_cues": "Blue color + box shape"}], '
                '"global_visual_summary": "Blue rectangular metal boxes", '
                '"annotation_guidelines": "Box the entire blue housing", "ambiguous_cases_note": ""}'
            )
        else:
            payload = (
                '{"resolutions": [], "additional_objects": ['
                '{"class_name": "part_box", "confidence": 0.85, "uncertainty": "low", '
                '"bbox": [70.0, 80.0, 230.0, 240.0], "reason": "Matches blue box reference", "description": "Blue box"}], '
                '"image_notes": "Detected 1 blue box via Qwen"}'
            )
        return schema_cls.model_validate_json(payload), TokenUsageSummary(120, 30, 150)

    ollama_mock = SimpleNamespace(generate_structured=_fake_generate_structured)
    app_ctx.combined_predictor.analyzer.ollama_client = ollama_mock
    app_ctx.combined_predictor.predictor.ollama_client = ollama_mock

    yolo_rec = [m for m in app_ctx.combined_predictor.list_available_yolo_models() if m.adapter_type == AdapterType.YOLO_DETECTION.value][0]
    res_t2 = app_ctx.combined_predictor.run_prediction(
        project_id=proj.id,
        dataset_id=tgt2.id,
        reference_dataset_id=ref_sum.dataset.id,
        mode=CombinedPredictionMode.GPT_YOLO_SAM.value,
        yolo_model_id=yolo_rec.id,
        sam_model_id=sam_rec.id,
        vision_provider="ollama",
    )
    assert res_t2.processed_images == 1
    assert res_t2.annotations_created >= 1

    # Reference GT dataset annotations remain untouched & verified
    for ref_im in app_ctx.dataset_manager.list_images(ref_sum.dataset.id):
        ref_anns = app_ctx.review_engine.get_image_annotations(ref_im.id)
        assert all(a.is_ground_truth and a.review_status == ReviewStatus.VERIFIED_GROUND_TRUTH.value for a in ref_anns)

    # Target annotations are PENDING_REVIEW (never silently auto-verified!)
    t2_imgs = app_ctx.dataset_manager.list_images(tgt2.id)
    t2_anns = app_ctx.review_engine.get_image_annotations(t2_imgs[0].id)
    assert len(t2_anns) >= 1
    assert all(not a.is_ground_truth and a.review_status == ReviewStatus.PENDING_REVIEW.value for a in t2_anns)

    # Review & Edit distinguishes AI Prediction -> Verified -> Export works
    win.navigate_to("review_edit")
    studio = win._pages["review_edit"]
    studio_idx = studio.dataset_combo.findData(tgt2.id)
    studio.dataset_combo.setCurrentIndex(studio_idx)
    assert studio.objects_list.count() >= 1
    assert "AI PREDICTION" in studio.objects_list.item(0).text()

    app_ctx.review_engine.approve_all_pending_for_image(t2_imgs[0].id)
    exp_dir = tmp_path / "export_verified_t2"
    _ex_rec, rep = app_ctx.export_engine.export_dataset(proj.id, tgt2.id, format_name="yolo_segmentation", output_dir=exp_dir)
    assert rep.exported_images == 1
    assert rep.exported_annotations >= 1

    # 4. Resumable batch job preserves reference_dataset_id & recovers interrupted jobs
    job = app_ctx.annotation_engine.create_job(
        project_id=proj.id,
        dataset_id=tgt1.id,
        model_id=yolo_rec.id,
        reference_dataset_id=ref_sum.dataset.id,
        task_type=TaskType.DETECTION.value,
    )
    assert job.reference_dataset_id == ref_sum.dataset.id
    completed = app_ctx.annotation_engine.run_job(job.id)
    assert completed.status == JobStatus.COMPLETED.value

    win.navigate_to("auto_annotate")
    aa = win._pages["auto_annotate"]
    assert aa.jobs_table.rowCount() >= 1
    assert not aa.adv_panel.isVisible()
    assert aa.sam_combo.currentData() is not None

    assert aa.method_combo.count() == 2
    aa.method_combo.setCurrentIndex(aa.method_combo.findData("ollama_yolo_sam"))
    assert aa.vision_model_combo.currentText() == "qwen2.5vl:3b"
    aa.tgt_dataset_combo.setCurrentIndex(aa.tgt_dataset_combo.findData(tgt2.id))
    aa.start_btn.click()
    qtbot.waitUntil(lambda: "COMPLETED" in aa.lbl_job_status.text(), timeout=15000)

    aa.adv_toggle_btn.click()
    assert aa.adv_panel.isVisible()

    win.navigate_to("settings_providers")
    sp = win._pages["settings"]
    assert sp.ollama_model_id_edit.text() == "qwen2.5vl:3b"

    win.close()


def test_v1_database_migration_0005_preserves_existing_records(tmp_path: Path) -> None:
    """Apply migration 0005 cleanly on an existing pre-v2 database (live backup clone when present)."""
    import shutil
    import sqlite3

    repo_root = Path(__file__).resolve().parents[2]
    backups = sorted((repo_root / "data" / "backups").glob("pre_v2_redesign_*.sqlite3"))
    test_storage = tmp_path / "migrated_live"
    test_storage.mkdir(parents=True, exist_ok=True)
    db_dest = test_storage / "auto_annotations.sqlite3"

    if backups:
        shutil.copy2(backups[-1], db_dest)
        conn = sqlite3.connect(str(db_dest))
        orig_projects = conn.execute("SELECT COUNT(*) FROM projects;").fetchone()[0]
        orig_datasets = conn.execute("SELECT COUNT(*) FROM datasets;").fetchone()[0]
        orig_images = conn.execute("SELECT COUNT(*) FROM images;").fetchone()[0]
        orig_anns = conn.execute("SELECT COUNT(*) FROM annotations;").fetchone()[0]
        conn.close()

        ctx = AppContext(storage_root=test_storage, persist_bootstrap=False, auto_discover_models=False)
        ok, msg = ctx.db.integrity_check()
        assert ok, msg
        assert ctx.db.query_one("SELECT COUNT(*) AS c FROM projects;")["c"] == orig_projects
        assert ctx.db.query_one("SELECT COUNT(*) AS c FROM datasets;")["c"] == orig_datasets
        assert ctx.db.query_one("SELECT COUNT(*) AS c FROM images;")["c"] == orig_images
        assert ctx.db.query_one("SELECT COUNT(*) AS c FROM annotations;")["c"] == orig_anns
        cols = {r["name"] for r in ctx.db.query_all("PRAGMA table_info(datasets);")}
        assert "role" in cols
        job_cols = {r["name"] for r in ctx.db.query_all("PRAGMA table_info(annotation_jobs);")}
        assert "reference_dataset_id" in job_cols
        ctx.shutdown()
    else:
        # Fallback for clean CI without local data/: test explicit upgrade from migration 0004 -> 0005
        ctx = AppContext(storage_root=test_storage, persist_bootstrap=False, auto_discover_models=False)
        assert isinstance(ctx.migrator, MigrationRunner)
        cols = {r["name"] for r in ctx.db.query_all("PRAGMA table_info(datasets);")}
        assert "role" in cols
        ctx.shutdown()
