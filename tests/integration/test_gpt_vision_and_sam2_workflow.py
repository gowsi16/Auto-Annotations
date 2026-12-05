"""Integration tests for GPT Vision detection, GPT+SAM2 segmentation, cancellation/resume, and UI."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QDialog
import pytest

from app.core.annotation_types import ImageStatus, JobStatus, ProviderType, ReviewStatus, TaskType
from app.core.context import AppContext
from app.core.exceptions import JobCancelledError
from app.modules.gpt_vision.gpt_api_client import GptApiClient
from app.modules.gpt_vision.gpt_prediction_schema import (
    GptBox2D,
    GptDetectedObject,
    GptImagePredictionResponse,
)
from app.modules.model_adapters.base import AdapterType
from app.ui.annotation_editor.items import AnnotationGraphicsItem
from app.ui.main_window import MainWindow
from app.workers.base_worker import CancellationToken


class IsolatedVault:
    def __init__(self) -> None:
        self._data: dict[tuple[str, str], str] = {}

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self._data[(service_name, username)] = password

    def get_password(self, service_name: str, username: str) -> str | None:
        return self._data.get((service_name, username))

    def delete_password(self, service_name: str, username: str) -> None:
        from keyring.errors import PasswordDeleteError

        if (service_name, username) not in self._data:
            raise PasswordDeleteError("missing")
        del self._data[(service_name, username)]


def _make_object_image(path: Path, box_color: tuple[int, int, int] = (20, 200, 230)) -> None:
    img = np.full((240, 320, 3), 24, dtype=np.uint8)
    cv2.rectangle(img, (60, 50), (190, 175), box_color, -1)
    cv2.circle(img, (250, 110), 28, (180, 120, 250), -1)
    cv2.imwrite(str(path), img)


def _patch_ctx_keyring(ctx: AppContext, secret: str | None = "sk-proj-IntegrationTest9988") -> IsolatedVault:
    vault = IsolatedVault()
    ctx.gpt_settings_manager._keyring = vault
    if secret:
        ctx.gpt_settings_manager.save_api_key(secret)
    return vault


def test_preserved_local_models_exist_and_remain_functional(app_ctx: AppContext) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    models_dir = repo_root / "models"
    expected_files = {
        "sam2.1_hiera_small.pt",
        "sam2.1_hiera_tiny.pt",
        "yolo11n-seg.pt",
        "yolo11n.pt",
        "yolo11s-seg.pt",
        "yolo11s.pt",
    }
    present = {p.name for p in models_dir.iterdir() if p.is_file()}
    assert expected_files.issubset(present)

    # Non-destructive discovery registers all 6 bundled local files + GPT Vision API provider
    discovered = app_ctx.model_registry.discover_local_models(models_dir)
    assert len(discovered) >= 6
    gpt_rec = app_ctx.model_registry.register_ollama_vision_provider()
    assert gpt_rec.adapter_type == AdapterType.OLLAMA_VISION.value
    assert gpt_rec.is_available is True

    by_name = {m.name: m for m in app_ctx.model_registry.list_models()}
    assert by_name["yolo11n"].adapter_type == AdapterType.YOLO_DETECTION.value
    assert by_name["yolo11n-seg"].adapter_type == AdapterType.YOLO_SEGMENTATION.value
    assert by_name["sam2.1_hiera_tiny"].adapter_type == AdapterType.SAM2.value
    assert by_name["sam2.1_hiera_small"].adapter_type == AdapterType.SAM2.value


@pytest.mark.skip(reason="The desktop app now uses local Qwen instead of OpenAI.")
def test_gpt_vision_detection_workflow_provenance_and_gt_separation(app_ctx: AppContext, tmp_path: Path) -> None:
    _patch_ctx_keyring(app_ctx)
    proj = app_ctx.project_manager.create_project("GPT Detection E2E", TaskType.DETECTION.value)
    cls_part = app_ctx.class_manager.add_class(proj.id, "part")
    app_ctx.class_manager.add_class(proj.id, "defect")

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("ref_gt.jpg", "target_1.jpg", "target_2_empty.jpg"):
        _make_object_image(img_dir / name)

    ds = app_ctx.dataset_manager.import_images(proj.id, [img_dir], dataset_name="batch_ds").dataset
    imgs = {im.file_name: im for im in app_ctx.dataset_manager.image_repo.list_by_dataset(ds.id)}

    # Manually annotate and verify ref_gt.jpg so it stays strictly Verified Ground Truth
    app_ctx.reference_engine.set_reference_images([imgs["ref_gt.jpg"].id], is_reference=True)
    app_ctx.review_engine.create_manual_annotation(
        image_id=imgs["ref_gt.jpg"].id,
        project_id=proj.id,
        class_id=cls_part.id,
        class_index=cls_part.class_index,
        class_name="part",
        bbox=[55.0, 45.0, 195.0, 180.0],
    )
    app_ctx.reference_engine.mark_verified_ground_truth(proj.id, imgs["ref_gt.jpg"].id)

    # Inject deterministic Responses API client returning objects for image 1 and 0 objects for image 2
    call_idx = {"n": 0}

    def _fake_parse(**kwargs):
        call_idx["n"] += 1
        assert kwargs["model"] == "gpt-6-luna"
        if call_idx["n"] == 1:
            parsed = GptImagePredictionResponse(
                objects=[
                    GptDetectedObject(
                        class_name="part",
                        bbox=GptBox2D(x_min=0.18, y_min=0.20, x_max=0.60, y_max=0.73),
                        model_estimated_confidence=0.81,
                        uncertainty_level="low",
                        description="Bright yellow housing",
                    ),
                    # Hallucinated class NOT in project should be strictly rejected
                    GptDetectedObject(
                        class_name="invented_widget",
                        bbox=GptBox2D(x_min=0.05, y_min=0.05, x_max=0.20, y_max=0.20),
                        model_estimated_confidence=0.90,
                        uncertainty_level="high",
                    ),
                ]
            )
        else:
            parsed = GptImagePredictionResponse(objects=[])
        return SimpleNamespace(
            id=f"resp_{call_idx['n']}",
            model="gpt-6-luna",
            output_parsed=parsed,
            usage=SimpleNamespace(input_tokens=300, output_tokens=50, total_tokens=350),
        )

    gpt_client = GptApiClient(client_factory=lambda _k, _t: SimpleNamespace(responses=SimpleNamespace(parse=_fake_parse)))
    app_ctx.inference_engine.gpt_api_client = gpt_client
    gpt_model = app_ctx.model_registry.register_gpt_vision_provider()

    job = app_ctx.annotation_engine.create_job(
        project_id=proj.id,
        dataset_id=ds.id,
        model_id=gpt_model.id,
        task_type=TaskType.DETECTION.value,
        config_snapshot={"skip_verified_reference": True, "selected_classes": ["part", "defect"]},
    )
    completed = app_ctx.annotation_engine.run_job(job.id)
    assert completed.status == JobStatus.COMPLETED.value
    assert completed.total_images == 2
    assert completed.empty_images == 1
    assert completed.annotations_created == 1
    assert completed.report["api_usage"]["requests"] == 2
    assert completed.report["api_usage"]["total_tokens"] == 700  # Both images counted (incl. 0-object image)

    # Verify GT reference image untouched, and GPT prediction is PENDING_REVIEW with model-estimated metadata
    ref_anns = app_ctx.review_engine.get_image_annotations(imgs["ref_gt.jpg"].id)
    assert len(ref_anns) == 1
    assert ref_anns[0].is_ground_truth is True
    assert ref_anns[0].review_status == ReviewStatus.VERIFIED_GROUND_TRUTH.value

    t1_anns = app_ctx.review_engine.get_image_annotations(imgs["target_1.jpg"].id)
    assert len(t1_anns) == 1
    a = t1_anns[0]
    assert a.class_name == "part"
    assert a.provider_type == ProviderType.GPT.value
    assert a.review_status == ReviewStatus.PENDING_REVIEW.value
    assert a.is_ground_truth is False
    assert a.metadata["confidence_kind"] == "model_estimated"
    assert a.metadata["description"] == "Bright yellow housing"

    # Unapproved GPT predictions must be excluded from verified dataset export until approved
    unapproved_export = tmp_path / "exp_before_review"
    _rec_b, rep_before = app_ctx.export_engine.export_dataset(
        proj.id,
        ds.id,
        format_name="yolo_detection",
        output_dir=unapproved_export,
    )
    assert rep_before.exported_annotations == 1  # Only ref_gt.jpg annotation exported!

    # Approve via ReviewEngine -> now allowed into verified export while preserving GPT provenance
    assert app_ctx.review_engine.approve_all_pending_for_image(imgs["target_1.jpg"].id) == 1
    approved_rec = app_ctx.review_engine.get_image_annotations(imgs["target_1.jpg"].id)[0]
    assert approved_rec.review_status == ReviewStatus.APPROVED.value
    assert approved_rec.provider_type == ProviderType.GPT.value

    approved_export = tmp_path / "exp_after_review"
    _rec_a, rep_after = app_ctx.export_engine.export_dataset(
        proj.id,
        ds.id,
        format_name="yolo_detection",
        output_dir=approved_export,
    )
    assert rep_after.exported_annotations == 2


@pytest.mark.skip(reason="The desktop app now uses local Qwen instead of OpenAI.")
def test_gpt_plus_real_sam2_segmentation_pipeline_and_ui_display(qtbot, app_ctx: AppContext, tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sam2_tiny = repo_root / "models" / "sam2.1_hiera_tiny.pt"
    assert sam2_tiny.exists()

    _patch_ctx_keyring(app_ctx)
    proj = app_ctx.project_manager.create_project("GPT + SAM2 Seg", TaskType.SEGMENTATION.value)
    app_ctx.class_manager.add_class(proj.id, "block")

    img_dir = tmp_path / "seg_imgs"
    img_dir.mkdir()
    _make_object_image(img_dir / "block_scene.jpg")
    ds = app_ctx.dataset_manager.import_images(proj.id, [img_dir], dataset_name="seg_ds").dataset
    im_rec = app_ctx.dataset_manager.image_repo.list_by_dataset(ds.id)[0]

    def _fake_parse(**_kwargs):
        return SimpleNamespace(
            id="resp_seg_1",
            model="gpt-6-luna",
            output_parsed=GptImagePredictionResponse(
                objects=[
                    GptDetectedObject(
                        class_name="block",
                        bbox=GptBox2D(x_min=0.17, y_min=0.19, x_max=0.61, y_max=0.75),
                        model_estimated_confidence=0.88,
                        uncertainty_level="low",
                        description="Central painted rectangle",
                    )
                ]
            ),
            usage=SimpleNamespace(input_tokens=420, output_tokens=70, total_tokens=490),
        )

    gpt_client = GptApiClient(client_factory=lambda _k, _t: SimpleNamespace(responses=SimpleNamespace(parse=_fake_parse)))
    app_ctx.inference_engine.gpt_api_client = gpt_client
    gpt_model = app_ctx.model_registry.register_gpt_vision_provider()
    sam_model = app_ctx.model_registry.register_model(
        name="sam2.1_hiera_tiny",
        weights_path=sam2_tiny,
        adapter_type=AdapterType.SAM2.value,
        task_type=TaskType.SEGMENTATION.value,
        probe_capabilities=False,
    )

    job = app_ctx.annotation_engine.create_job(
        project_id=proj.id,
        dataset_id=ds.id,
        model_id=gpt_model.id,
        refinement_model_id=sam_model.id,
        task_type=TaskType.SEGMENTATION.value,
        config_snapshot={"selected_classes": ["block"]},
    )
    completed = app_ctx.annotation_engine.run_job(job.id)
    assert completed.status == JobStatus.COMPLETED.value
    assert completed.report["refined_annotations"] >= 1

    anns = app_ctx.review_engine.get_image_annotations(im_rec.id)
    assert len(anns) == 1
    seg_ann = anns[0]
    assert seg_ann.class_name == "block"
    assert seg_ann.provider_type == ProviderType.GPT_SAM2.value
    assert seg_ann.task_type == TaskType.SEGMENTATION.value
    assert seg_ann.review_status == ReviewStatus.PENDING_REVIEW.value
    assert seg_ann.polygon and len(seg_ann.polygon[0]) >= 3
    assert seg_ann.mask_path and Path(seg_ann.mask_path).exists()
    assert seg_ann.metadata.get("segmentation_provider") == "sam2"

    # Verify Review Studio UI & canvas item badge reflect GPT+SAM2 & model-estimated confidence
    app_ctx.set_active_project(proj.id)
    win = MainWindow(app_ctx)
    qtbot.addWidget(win)
    win.navigate_to("studio")
    studio = win._pages["studio"]
    f_idx = studio.filter_combo.findData("pending_review")
    assert f_idx >= 0
    studio.filter_combo.setCurrentIndex(f_idx)
    assert studio.queue_list.count() == 1
    assert studio.objects_list.count() == 1
    assert "model-est" in studio.objects_list.item(0).text()

    gfx = AnnotationGraphicsItem(seg_ann, class_color="#2DD4BF", image_bounds=QRectF(0, 0, im_rec.width, im_rec.height))
    assert gfx.record.provider_type == "gpt_sam2"
    win.close()


@pytest.mark.skip(reason="The desktop app now uses local Qwen instead of OpenAI.")
def test_gpt_batch_cancellation_and_resumption_avoids_duplicate_api_calls(app_ctx: AppContext, tmp_path: Path) -> None:
    _patch_ctx_keyring(app_ctx)
    proj = app_ctx.project_manager.create_project("GPT Cancel Resume", TaskType.DETECTION.value)
    app_ctx.class_manager.add_class(proj.id, "part")

    img_dir = tmp_path / "batch4"
    img_dir.mkdir()
    for i in range(4):
        _make_object_image(img_dir / f"im_{i}.jpg")
    ds = app_ctx.dataset_manager.import_images(proj.id, [img_dir], dataset_name="four_imgs").dataset

    token = CancellationToken()
    sent_calls = {"count": 0}

    def _cancel_after_two(**_kwargs):
        sent_calls["count"] += 1
        if sent_calls["count"] == 2:
            token.cancel()
        return SimpleNamespace(
            id=f"resp_{sent_calls['count']}",
            model="gpt-6-luna",
            output_parsed=GptImagePredictionResponse(
                objects=[
                    GptDetectedObject(
                        class_name="part",
                        bbox=GptBox2D(x_min=0.2, y_min=0.2, x_max=0.6, y_max=0.7),
                        model_estimated_confidence=0.75,
                        uncertainty_level="low",
                    )
                ]
            ),
            usage=SimpleNamespace(input_tokens=100, output_tokens=20, total_tokens=120),
        )

    gpt_client = GptApiClient(client_factory=lambda _k, _t: SimpleNamespace(responses=SimpleNamespace(parse=_cancel_after_two)))
    app_ctx.inference_engine.gpt_api_client = gpt_client
    gpt_model = app_ctx.model_registry.register_gpt_vision_provider()

    job = app_ctx.annotation_engine.create_job(
        project_id=proj.id,
        dataset_id=ds.id,
        model_id=gpt_model.id,
        task_type=TaskType.DETECTION.value,
        config_snapshot={"batch_size": 4, "selected_classes": ["part"]},
    )

    with pytest.raises(JobCancelledError):
        app_ctx.annotation_engine.run_job(job.id, token=token)

    paused_job = app_ctx.annotation_engine.get_job(job.id)
    assert paused_job.status == JobStatus.CANCELLED.value
    assert paused_job.processed_images == 2
    assert sent_calls["count"] == 2
    assert app_ctx.gpt_cost_tracker.get_job_totals(job.id)["requests"] == 2

    # Resume with fresh token -> ONLY the 2 remaining pending images trigger API requests!
    resumed = app_ctx.annotation_engine.run_job(job.id, token=CancellationToken())
    assert resumed.status == JobStatus.COMPLETED.value
    assert resumed.processed_images == 4
    assert sent_calls["count"] == 4  # Exact 4 total, ZERO duplicate predictions!
    assert app_ctx.gpt_cost_tracker.get_job_totals(job.id)["requests"] == 4


@pytest.mark.skip(reason="The desktop app now uses local Qwen instead of OpenAI.")
def test_settings_models_and_pipelines_ui_controls(qtbot, app_ctx: AppContext, tmp_path: Path, monkeypatch) -> None:
    vault = _patch_ctx_keyring(app_ctx, secret=None)
    proj = app_ctx.project_manager.create_project("UI Provider Check", TaskType.DETECTION.value)
    app_ctx.class_manager.add_class(proj.id, "box")

    img_dir = tmp_path / "ui_imgs"
    img_dir.mkdir()
    _make_object_image(img_dir / "sample.jpg")
    app_ctx.dataset_manager.import_images(proj.id, [img_dir], dataset_name="ui_ds")

    repo_root = Path(__file__).resolve().parents[2]
    app_ctx.model_registry.register_model(
        name="yolo11n",
        weights_path=repo_root / "models" / "yolo11n.pt",
        adapter_type=AdapterType.YOLO_DETECTION.value,
        task_type=TaskType.DETECTION.value,
        probe_capabilities=False,
    )
    app_ctx.model_registry.register_model(
        name="sam2.1_hiera_tiny",
        weights_path=repo_root / "models" / "sam2.1_hiera_tiny.pt",
        adapter_type=AdapterType.SAM2.value,
        task_type=TaskType.SEGMENTATION.value,
        probe_capabilities=False,
    )
    app_ctx.model_registry.register_gpt_vision_provider()
    app_ctx.set_active_project(proj.id)

    win = MainWindow(app_ctx)
    qtbot.addWidget(win)

    # 1. Settings UI: save key, verify masked label & no plaintext exposure, remove credentials
    win.navigate_to("settings")
    sp = win._pages["settings"]
    sp.gpt_api_key_edit.setText("sk-proj-UiSecretTestKey12345")
    assert sp.save_gpt_api_key(show_dialog=False) is True
    assert sp.gpt_api_key_edit.text() == ""
    assert "sk-proj-UiSecretTestKey12345" not in sp.gpt_key_status_lbl.text()
    assert "sk-pr...2345" in sp.gpt_key_status_lbl.text()
    assert vault.get_password("AUTO-ANNOTATIONS-OpenAI", "openai_api_key") == "sk-proj-UiSecretTestKey12345"

    sp.gpt_model_id_edit.setText("gpt-6-luna")
    saved_s = sp.save_gpt_model_settings(show_dialog=False)
    assert saved_s.model_id == "gpt-6-luna"

    # 2. Models UI: selecting GPT row opens GPT configuration panel
    win.navigate_to("models")
    mp = win._pages["models"]
    gpt_row = next(
        r for r in range(mp.models_table.rowCount()) if mp.models_table.item(r, 1).text() == AdapterType.GPT_VISION.value
    )
    mp.models_table.selectRow(gpt_row)
    assert mp.gpt_panel.isVisibleTo(mp)

    # 3. Pipelines UI: verify Provider Modes & Pre-Batch Confirm Dialog Cancel vs Accept
    win.navigate_to("pipelines")
    pp = win._pages["pipelines"]
    modes = [pp.provider_mode_combo.itemText(i) for i in range(pp.provider_mode_combo.count())]
    assert modes == [
        "YOLO Detection",
        "YOLO Segmentation",
        "GPT Vision Detection",
        "GPT + SAM2 Segmentation",
    ]
    idx_gpt_sam = pp.provider_mode_combo.findData("gpt_sam2_segmentation")
    pp.provider_mode_combo.setCurrentIndex(idx_gpt_sam)
    assert pp.task_combo.currentText() == TaskType.SEGMENTATION.value
    assert pp.sam_model_combo.currentData() is not None

    # Cancel in GptBatchConfirmDialog must NOT create a job
    monkeypatch.setattr(GptBatchConfirmDialog, "exec", lambda _self: QDialog.DialogCode.Rejected)
    jobs_before = len(app_ctx.annotation_engine.list_jobs())
    pp._launch_job(confirm_gpt=True)
    assert len(app_ctx.annotation_engine.list_jobs()) == jobs_before

    # Accept in GptBatchConfirmDialog creates the queued job
    launched: list[str] = []
    pp.on_launch_job_cb = launched.append
    monkeypatch.setattr(GptBatchConfirmDialog, "exec", lambda _self: QDialog.DialogCode.Accepted)
    pp._launch_job(confirm_gpt=True)
    assert len(app_ctx.annotation_engine.list_jobs()) == jobs_before + 1
    assert len(launched) == 1

    # Remove credentials in Settings verifies clean removal
    sp.remove_gpt_credentials(show_dialog=False)
    assert not app_ctx.gpt_settings_manager.has_api_key()
    win.close()
