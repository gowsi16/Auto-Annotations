"""Unit tests for Phase 4 PostProcessor, Validator, and Interrupted Job Recovery."""

from __future__ import annotations

from pathlib import Path

from app.core.annotation_types import (
    ImageStatus,
    JobStatus,
    NormalizedAnnotation,
    ReviewStatus,
    TaskType,
)
from app.core.context import AppContext
from app.database.models import AnnotationRecord
from app.modules.model_adapters.base import AdapterType
from app.modules.post_processor.service import PostProcessConfig, PostProcessor
from app.workers.base_worker import CancellationToken
from tests.conftest import make_synthetic_image


def test_postprocessor_per_class_confidence_nms_duplicates_and_validation() -> None:
    preds = [
        # High-conf 'defect'
        NormalizedAnnotation(image_id="im1", class_id=0, class_name="defect", confidence=0.90, bbox=[10, 10, 100, 100]),
        # Near-duplicate 'defect' (IoU > 0.85)
        NormalizedAnnotation(image_id="im1", class_id=0, class_name="defect", confidence=0.75, bbox=[11, 11, 99, 99]),
        # Overlapping 'defect' suppressed by NMS (IoU ~0.55)
        NormalizedAnnotation(image_id="im1", class_id=0, class_name="defect", confidence=0.65, bbox=[25, 25, 115, 115]),
        # 'scratch' below its class-specific threshold (0.60)
        NormalizedAnnotation(image_id="im1", class_id=1, class_name="scratch", confidence=0.45, bbox=[200, 200, 260, 250]),
        # 'scratch' above class-specific threshold
        NormalizedAnnotation(image_id="im1", class_id=1, class_name="scratch", confidence=0.72, bbox=[200, 200, 260, 250]),
        # Invalid degenerate box
        NormalizedAnnotation(image_id="im1", class_id=0, class_name="defect", confidence=0.99, bbox=[50, 50, 50, 80]),
    ]

    cfg = PostProcessConfig(
        default_confidence=0.25,
        per_class_confidence={"scratch": 0.60},
        nms_enabled=True,
        nms_iou_threshold=0.45,
        duplicate_removal_enabled=True,
        duplicate_iou_threshold=0.85,
    )
    res = PostProcessor().process(preds, image_width=400, image_height=300, config=cfg)
    assert len(res.accepted) == 2
    assert {p.class_name for p in res.accepted} == {"defect", "scratch"}
    assert res.dropped_invalid == 1
    assert res.dropped_low_confidence == 1
    assert res.dropped_nms >= 1


def test_interrupted_job_recovery_never_duplicates_completed_images(app_ctx: AppContext, tmp_path: Path) -> None:
    import torch

    class _DetMod(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return [{"boxes": torch.tensor([[10.0, 10.0, 80.0, 80.0]]), "scores": torch.tensor([0.85]), "labels": torch.tensor([0])}]

    w_path = tmp_path / "det_mod.pt"
    torch.jit.script(_DetMod()).save(str(w_path))
    model = app_ctx.model_registry.register_model(
        "Det",
        w_path,
        adapter_type=AdapterType.CUSTOM_PYTORCH.value,
        task_type=TaskType.DETECTION.value,
        config={"class_names": {0: "item"}, "output_mode": "torchvision_detector"},
        probe_capabilities=False,
    )

    proj = app_ctx.project_manager.create_project("Recovery Test", task_type=TaskType.DETECTION.value, class_names=["item"])
    img_dir = tmp_path / "imgs"
    for i in range(4):
        make_synthetic_image(img_dir / f"im_{i}.jpg", 200, 150)
    # Add 1 corrupt image to verify failure tracking without crashing job
    (img_dir / "bad.jpg").write_bytes(b"corrupt")
    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [img_dir])

    job = app_ctx.annotation_engine.create_job(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        model_id=model.id,
        task_type=TaskType.DETECTION.value,
        config_snapshot={"batch_size": 1, "confidence_thresholds": {"default": 0.25}},
    )

    # Cancel after 2 images processed
    tok = CancellationToken()
    processed_ticks = []

    def _on_prog(cur, total, msg):
        processed_ticks.append(cur)
        if cur >= 2:
            tok.cancel()

    try:
        app_ctx.annotation_engine.run_job(job.id, progress_cb=_on_prog, token=tok)
    except Exception:
        pass

    interrupted = app_ctx.annotation_engine.get_job(job.id)
    assert interrupted.status == JobStatus.CANCELLED.value
    assert interrupted.processed_images == 2

    # Simulate unexpected 'running' crash state and recovery on restart
    interrupted.status = JobStatus.RUNNING.value
    app_ctx.annotation_engine.job_repo.update(interrupted)
    recovered_count = app_ctx.annotation_engine.mark_interrupted_jobs_paused()
    assert recovered_count == 1
    assert app_ctx.annotation_engine.get_job(job.id).status == JobStatus.PAUSED.value

    # Resume job to completion
    final_job = app_ctx.annotation_engine.run_job(job.id)
    assert final_job.status == JobStatus.COMPLETED.value
    assert final_job.processed_images == 5
    assert final_job.failed_images == 1

    # Verify each of the 4 valid images has exactly 1 annotation (no duplicates!)
    imgs = app_ctx.dataset_manager.list_images(ds_sum.dataset.id)
    valid_imgs = [im for im in imgs if not im.is_corrupt]
    for im in valid_imgs:
        anns = app_ctx.review_engine.get_image_annotations(im.id)
        assert len(anns) == 1
        assert anns[0].review_status == ReviewStatus.AI_GENERATED.value
    corrupt_imgs = [im for im in imgs if im.is_corrupt]
    assert corrupt_imgs[0].annotation_status == ImageStatus.FAILED.value
