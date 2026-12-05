"""End-to-end integration tests for GPT + YOLO + SAM Reference-Based AI Prediction & UI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PySide6.QtWidgets import QDialog

import pytest

from app.core.annotation_types import (
    CombinedPredictionMode,
    ProviderType,
    ReviewStatus,
    TaskType,
)
from app.core.context import AppContext
from app.modules.gpt_vision.gpt_api_client import GptApiClient
from app.modules.gpt_vision.gpt_reference_analyzer import (
    ReferenceAnalysisResponse,
    ReferenceClassKnowledge,
)
from app.modules.gpt_vision.gpt_reference_predictor import (
    CandidateResolution,
    RefDetectedObject,
    RefTargetDetectionResponse,
    RefYoloResolutionResponse,
)
from app.modules.gpt_vision.gpt_settings import GptSettingsManager
from app.modules.model_adapters.base import AdapterType
from app.ui.main_window import MainWindow


def _draw_scene(path: Path, shape: str = "car_like") -> None:
    img = np.full((240, 320, 3), 22, dtype=np.uint8)
    if shape == "car_like":
        cv2.rectangle(img, (40, 60), (180, 175), (30, 190, 230), -1)
        cv2.circle(img, (240, 130), 32, (200, 140, 250), -1)
    else:
        cv2.rectangle(img, (80, 45), (220, 180), (40, 210, 120), -1)
    cv2.imwrite(str(path), img)


def test_gpt_api_key_file_reading_and_sanitization(app_ctx: AppContext, tmp_path: Path) -> None:
    key_file = tmp_path / "gpt-api-key.txt"
    fake_secret = "sk-proj-TempKeyFromFile99887766"
    key_file.write_text(f"# API key file\n{fake_secret}\n", encoding="utf-8")

    mgr = GptSettingsManager(app_ctx.settings_repo, api_key_file=key_file)
    key, src = mgr.get_api_key_with_source()
    assert key == fake_secret
    assert src == "file"

    summary = mgr.key_source_summary()
    assert fake_secret not in summary
    assert "gpt-api-key.txt" in summary
    assert "sk-pr...7766" in summary


@pytest.mark.skip(reason="The GPT and GPT + SAM modes were replaced by local Qwen + YOLO + SAM.")
def test_annotated_reference_upload_gpt_analysis_caching_and_three_modes(app_ctx: AppContext, tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    yolo_pt = repo_root / "models" / "yolo11n.pt"
    sam_pt = repo_root / "models" / "sam2.1_hiera_tiny.pt"
    assert yolo_pt.exists() and sam_pt.exists()

    # Configure isolated key file so external network is never touched during deterministic CI test
    key_file = tmp_path / "gpt-api-key.txt"
    key_file.write_text("sk-proj-CombinedFlowTestKey112233", encoding="utf-8")
    app_ctx.gpt_settings_manager.api_key_file = key_file

    proj = app_ctx.project_manager.create_project("Hybrid GPT YOLO SAM", TaskType.SEGMENTATION.value)
    app_ctx.class_manager.add_class(proj.id, "vehicle")
    app_ctx.class_manager.add_class(proj.id, "marker")

    # 1) Create 12 annotated reference images (YOLO .txt + JSON + _mask.png + _annotated overlay)
    ref_dir = tmp_path / "ref_upload"
    ref_dir.mkdir()
    (ref_dir / "classes.txt").write_text("vehicle\nmarker\n", encoding="utf-8")
    for idx in range(12):
        stem = f"ref_{idx:02d}"
        im_p = ref_dir / f"{stem}.jpg"
        _draw_scene(im_p, "car_like")
        if idx % 3 == 0:
            # Sidecar JSON with polygon/bbox
            (ref_dir / f"{stem}.json").write_text(
                json.dumps(
                    {
                        "objects": [
                            {
                                "class_name": "vehicle",
                                "bbox": [38, 58, 182, 177],
                                "polygon": [[[38, 58], [182, 58], [182, 177], [38, 177]]],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            mask = np.zeros((240, 320), dtype=np.uint8)
            cv2.rectangle(mask, (40, 60), (180, 175), 255, -1)
            cv2.imwrite(str(ref_dir / f"{stem}_mask.png"), mask)
        else:
            # YOLO normalized detection label
            (ref_dir / f"{stem}.txt").write_text("0 0.34375 0.48958 0.4375 0.47917\n1 0.75 0.54167 0.2 0.26667\n", encoding="utf-8")

    # Also drop target images in a target dataset
    tgt_dir = tmp_path / "targets"
    tgt_dir.mkdir()
    _draw_scene(tgt_dir / "target_01.jpg", "car_like")
    _draw_scene(tgt_dir / "target_02.jpg", "other")
    target_ds = app_ctx.dataset_manager.import_images(proj.id, [tgt_dir], dataset_name="target_ds").dataset

    up_summary = app_ctx.reference_engine.import_annotated_references(
        project_id=proj.id,
        source_paths=[ref_dir],
        mark_verified_gt=True,
    )
    assert up_summary["uploaded_count"] == 12
    assert up_summary["annotations_imported"] >= 16

    # Inject deterministic GPT Responses client tracking call counts for Ref Analysis + Target Prediction
    call_log = {"ref_analysis": 0, "target_calls": 0}

    def _fake_parse(**kwargs):
        schema_cls = kwargs.get("text_format")
        if schema_cls is ReferenceAnalysisResponse:
            call_log["ref_analysis"] += 1
            parsed = ReferenceAnalysisResponse(
                class_profiles=[
                    ReferenceClassKnowledge(
                        class_name="vehicle",
                        appearance="Rectangular metallic/cyan block",
                        shape_and_structure="Wide rectangular body",
                        class_differences="Larger than circular marker",
                        annotation_boundaries="Tight perimeter bbox",
                        similarity_cues="Horizontal cyan rectangle on dark background",
                    ),
                    ReferenceClassKnowledge(
                        class_name="marker",
                        appearance="Circular purple marker",
                        shape_and_structure="Round disc",
                        class_differences="Circular vs rectangular vehicle",
                        annotation_boundaries="Circumscribed square",
                        similarity_cues="Circular disc at right",
                    ),
                ],
                global_visual_summary="Industrial synthetic bench scenes",
            )
        elif schema_cls is RefYoloResolutionResponse:
            call_log["target_calls"] += 1
            parsed = RefYoloResolutionResponse(
                resolutions=[
                    CandidateResolution(
                        candidate_index=0,
                        keep=True,
                        resolved_class_name="vehicle",
                        confidence=0.91,
                        uncertainty="low",
                        reason="YOLO candidate aligns with rectangular reference shape",
                    )
                ],
                additional_objects=[
                    RefDetectedObject(
                        class_name="marker",
                        confidence=0.84,
                        uncertainty="medium",
                        bbox=[205, 95, 275, 165],
                        reason="Matches circular reference marker appearance",
                    )
                ],
            )
        else:
            call_log["target_calls"] += 1
            parsed = RefTargetDetectionResponse(
                objects=[
                    RefDetectedObject(
                        class_name="vehicle",
                        confidence=0.92,
                        uncertainty="low",
                        bbox=[36, 56, 184, 178],
                        reason="Matches reference vehicle color and proportions",
                    )
                ]
            )
        return SimpleNamespace(
            id="resp_hybrid",
            model=kwargs.get("model", "gpt-6-luna"),
            output_parsed=parsed,
            usage=SimpleNamespace(input_tokens=250, output_tokens=75, total_tokens=325),
        )

    app_ctx.combined_predictor.set_client_factory(lambda _k, _t: SimpleNamespace(responses=SimpleNamespace(parse=_fake_parse)))

    yolo_rec = app_ctx.model_registry.register_model(
        name="yolo11n",
        weights_path=yolo_pt,
        adapter_type=AdapterType.YOLO_DETECTION.value,
        task_type=TaskType.DETECTION.value,
        probe_capabilities=False,
    )
    sam_rec = app_ctx.model_registry.register_model(
        name="sam2.1_hiera_tiny",
        weights_path=sam_pt,
        adapter_type=AdapterType.SAM2.value,
        task_type=TaskType.SEGMENTATION.value,
        probe_capabilities=False,
    )

    # Mode C: GPT + SAM (initial run analyzes references ONCE + 2 target images -> 1 call/image)
    sum_c = app_ctx.combined_predictor.run_prediction(
        project_id=proj.id,
        dataset_id=target_ds.id,
        mode=CombinedPredictionMode.GPT_SAM.value,
        sam_model_id=sam_rec.id,
        confidence_threshold=0.2,
    )
    assert sum_c.processed_images == 2
    assert sum_c.annotations_created == 2
    assert sum_c.sam_masks_generated >= 2
    assert sum_c.used_cached_reference is False
    assert call_log["ref_analysis"] == 1
    assert call_log["target_calls"] == 2  # Exactly 1 GPT call per target image!

    # Mode A: GPT + YOLO + SAM -> MUST reuse cached reference knowledge (ref_analysis stays 1!)
    sum_a = app_ctx.combined_predictor.run_prediction(
        project_id=proj.id,
        dataset_id=target_ds.id,
        mode=CombinedPredictionMode.GPT_YOLO_SAM.value,
        yolo_model_id=yolo_rec.id,
        sam_model_id=sam_rec.id,
        confidence_threshold=0.2,
    )
    assert sum_a.used_cached_reference is True
    assert call_log["ref_analysis"] == 1  # Zero duplicate reference uploads!
    assert call_log["target_calls"] == 4  # Only 2 more image-level calls
    assert sum_a.annotations_created >= 2

    # Check stored annotations have segmentation polygons, PNG masks, reasons, and PENDING_REVIEW status
    t1_anns = app_ctx.review_engine.get_image_annotations(
        app_ctx.dataset_manager.list_images(target_ds.id)[0].id
    )
    assert any(a.provider_type == ProviderType.GPT_YOLO_SAM.value and a.polygon and Path(a.mask_path).exists() for a in t1_anns)

    # Mode B: YOLO + SAM -> Zero additional GPT API calls!
    sum_b = app_ctx.combined_predictor.run_prediction(
        project_id=proj.id,
        dataset_id=target_ds.id,
        mode=CombinedPredictionMode.YOLO_SAM.value,
        yolo_model_id=yolo_rec.id,
        sam_model_id=sam_rec.id,
        match_yolo_to_reference_classes=False,  # allow COCO YOLO predictions directly through SAM
        confidence_threshold=0.2,
    )
    assert sum_b.processed_images == 2
    assert call_log["target_calls"] == 4  # Strictly 0 GPT calls in YOLO+SAM mode!


@pytest.mark.skip(reason="The GPT and GPT + SAM modes were replaced by local Qwen + YOLO + SAM.")
def test_reference_prediction_ui_review_edit_export_and_reload(qtbot, app_ctx: AppContext, tmp_path: Path, monkeypatch) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    yolo_pt = repo_root / "models" / "yolo11n.pt"
    sam_pt = repo_root / "models" / "sam2.1_hiera_tiny.pt"

    key_file = tmp_path / "gpt-api-key.txt"
    key_file.write_text("sk-proj-UiRefPredictKey1234", encoding="utf-8")
    app_ctx.gpt_settings_manager.api_key_file = key_file

    proj = app_ctx.project_manager.create_project("Ref Predict UI E2E", TaskType.SEGMENTATION.value)
    cls_obj = app_ctx.class_manager.add_class(proj.id, "part")
    app_ctx.class_manager.add_class(proj.id, "alt_part")

    ds_dir = tmp_path / "ds_all"
    ds_dir.mkdir()
    _draw_scene(ds_dir / "ref_1.jpg", "car_like")
    _draw_scene(ds_dir / "tgt_1.jpg", "car_like")
    ds = app_ctx.dataset_manager.import_images(proj.id, [ds_dir], dataset_name="combo_ds").dataset
    by_name = {im.file_name: im for im in app_ctx.dataset_manager.list_images(ds.id)}

    app_ctx.reference_engine.set_reference_images([by_name["ref_1.jpg"].id], is_reference=True)
    app_ctx.review_engine.create_manual_annotation(
        image_id=by_name["ref_1.jpg"].id,
        project_id=proj.id,
        class_id=cls_obj.id,
        class_index=cls_obj.class_index,
        class_name="part",
        bbox=[38.0, 58.0, 182.0, 177.0],
        polygon=[[[38.0, 58.0], [182.0, 58.0], [182.0, 177.0], [38.0, 177.0]]],
    )
    app_ctx.reference_engine.mark_verified_ground_truth(proj.id, by_name["ref_1.jpg"].id)

    app_ctx.model_registry.register_model("yolo11n", yolo_pt, AdapterType.YOLO_DETECTION.value, TaskType.DETECTION.value, probe_capabilities=False)
    sam_rec = app_ctx.model_registry.register_model("sam2.1_hiera_tiny", sam_pt, AdapterType.SAM2.value, TaskType.SEGMENTATION.value, probe_capabilities=False)

    def _fake_parse(**kwargs):
        schema_cls = kwargs.get("text_format")
        if schema_cls is ReferenceAnalysisResponse:
            parsed = ReferenceAnalysisResponse(
                class_profiles=[
                    ReferenceClassKnowledge(
                        class_name="part",
                        appearance="Cyan box",
                        shape_and_structure="Rectangle",
                        class_differences="Distinct rectangle",
                        annotation_boundaries="Tight fit",
                        similarity_cues="Cyan color block",
                    )
                ]
            )
        else:
            parsed = RefTargetDetectionResponse(
                objects=[
                    RefDetectedObject(
                        class_name="part",
                        confidence=0.90,
                        uncertainty="low",
                        bbox=[36, 56, 184, 178],
                        reason="Matches reference rectangle",
                    )
                ]
            )
        return SimpleNamespace(
            id="resp_ui",
            model="gpt-6-luna",
            output_parsed=parsed,
            usage=SimpleNamespace(input_tokens=150, output_tokens=40, total_tokens=190),
        )

    app_ctx.combined_predictor.set_client_factory(lambda _k, _t: SimpleNamespace(responses=SimpleNamespace(parse=_fake_parse)))

    # Run GPT+SAM directly, then verify UI renders side-by-side & Accept/Reject/Edit + Export/Reload
    app_ctx.combined_predictor.run_prediction(
        project_id=proj.id,
        dataset_id=ds.id,
        mode=CombinedPredictionMode.GPT_SAM.value,
        sam_model_id=sam_rec.id,
        confidence_threshold=0.2,
    )

    app_ctx.set_active_project(proj.id)
    app_ctx.active_dataset_id = ds.id
    win = MainWindow(app_ctx)
    qtbot.addWidget(win)
    win.navigate_to("ref_predict")
    page = win._pages["ref_predict"]

    assert "gpt-api-key.txt" in page.gpt_status_lbl.text()
    assert page.ref_list.count() == 1
    assert page.target_combo.count() == 1
    assert page.pred_table.rowCount() == 1
    assert page.orig_preview_lbl.pixmap() is not None
    assert page.pred_preview_lbl.pixmap() is not None

    # Edit class + box via ReviewEngine and accept prediction
    page.pred_table.selectRow(0)
    ann_id = page._current_target_anns[0].id
    app_ctx.review_engine.update_annotation(
        annotation_id=ann_id,
        bbox=[40.0, 60.0, 180.0, 175.0],
        class_name="alt_part",
    )
    app_ctx.review_engine.approve_annotation(ann_id)
    page._on_target_selected()
    assert page.pred_table.item(0, 0).text() == "alt_part"
    assert page.pred_table.item(0, 4).text() == ReviewStatus.APPROVED.value

    # Export in YOLO Segmentation, YOLO Detection, and COCO JSON + reload back cleanly
    yolo_seg_dir = tmp_path / "exp_yolo_seg"
    yolo_det_dir = tmp_path / "exp_yolo_det"
    coco_dir = tmp_path / "exp_coco"

    _, rep_seg = app_ctx.export_engine.export_dataset(proj.id, ds.id, format_name="yolo_segmentation", output_dir=yolo_seg_dir)
    _, rep_det = app_ctx.export_engine.export_dataset(proj.id, ds.id, format_name="yolo_detection", output_dir=yolo_det_dir)
    _, rep_coco = app_ctx.export_engine.export_dataset(proj.id, ds.id, format_name="coco_json", output_dir=coco_dir)

    assert rep_seg.exported_annotations == 2
    assert rep_det.exported_annotations == 2
    assert rep_coco.exported_annotations == 2

    # Reload exported YOLO Segmentation dataset into a second project to verify roundtrip
    proj_reload = app_ctx.project_manager.create_project("Reloaded Seg Project", TaskType.SEGMENTATION.value)
    reloaded = app_ctx.dataset_manager.import_yolo_dataset(proj_reload.id, yolo_seg_dir, dataset_name="reloaded_yolo")
    assert reloaded.valid_images == 2
    assert reloaded.imported_annotations == 2
    win.close()
