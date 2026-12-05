from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from app.core.context import AppContext
from app.core.exceptions import JobCancelledError
from app.modules.dataset_inspector.grouping import components, near_pairs
from app.modules.dataset_inspector.preparation import validation_digest
from app.workers.base_worker import CancellationToken


def test_perceptual_groups_are_transitive():
    items = [("first", "0"), ("bridge", "f"), ("last", "ff")]
    assert components((key for key, _ in items), near_pairs(items)) == [["first", "bridge", "last"]]


@pytest.fixture
def learning_inputs(app_ctx, storage_dir, request):
    task = getattr(request, "param", "detection")
    project = app_ctx.project_manager.create_project("Learning", task_type=task)
    source = storage_dir / "reference"
    for split in ("train", "val"):
        (source / "images" / split).mkdir(parents=True)
        (source / "labels" / split).mkdir(parents=True)
    (source / "classes.txt").write_text("part\n", encoding="utf-8")
    for index, slope in enumerate((1, -1, 2)):
        image = Image.new("RGB", (96, 96), "gray")
        draw = ImageDraw.Draw(image)
        for y in range(96):
            for x in range(96):
                draw.point((x, y), fill=((x * 5 * slope + y * index * 11) % 256,) * 3)
        split = "val" if index == 1 else "train"
        image.save(source / "images" / split / f"part{index}.png")
        geometry = ".2 .2 .7 .2 .7 .7 .2 .7" if task == "segmentation" else ".5 .5 .3 .3"
        (source / "labels" / split / f"part{index}.txt").write_text(f"0 {geometry}\n")
    target_files = storage_dir / "target"
    target_files.mkdir()
    Image.new("RGB", (64, 64)).save(target_files / "target.png")
    reference = app_ctx.dataset_manager.import_yolo_dataset(project.id, source, role="reference")
    target = app_ctx.dataset_manager.import_images(project.id, source_paths=[target_files], role="target")
    return project, {"reference_id": reference.dataset.id, "target_id": target.dataset.id, "task": task}


def test_pipeline_roles_prepare_and_restart(app_ctx, storage_dir, learning_inputs):
    project, config = learning_inputs
    service = app_ctx.learning_pipeline
    pipeline = service.create(project.id, config)
    token = CancellationToken()
    token.cancel()
    with pytest.raises(JobCancelledError):
        service.run(pipeline, 1, "inspect", token=token)
    service.run(pipeline, 1, "inspect")
    context = AppContext(storage_root=storage_dir, persist_bootstrap=False)
    try:
        restarted = context.learning_pipeline
        assert restarted.run(pipeline, 1, "inspect")["reports"] == {"reference": 3, "target": 1}
        assert [row["status"] for row in restarted.history(pipeline)] == ["COMPLETED", "CANCELLED"]
        prepared = restarted.run(pipeline, 1, "prepare")
        assert validation_digest(Path(prepared["dataset_yaml"]).parent) == prepared["validation_digest"]
        assert prepared["images"] == 3
        assert restarted.db.integrity_check()[0]
    finally:
        context.shutdown()


@pytest.mark.parametrize("learning_inputs", ["detection", "segmentation"], indirect=True)
def test_real_cpu_learning_training(app_ctx, learning_inputs, monkeypatch):
    import os

    if os.environ.get("AUTO_ANNOTATIONS_TEST_CPU_TRAINING") != "1":
        pytest.skip("Set AUTO_ANNOTATIONS_TEST_CPU_TRAINING=1 to run real local training.")
    project, config = learning_inputs
    suffix = "-seg" if config["task"] == "segmentation" else ""
    weights = Path(f"models/yolo11n{suffix}.pt").resolve()
    if not weights.exists():
        pytest.skip(f"Local checkpoint unavailable: {weights.name}")
    config.update(weights=str(weights), training={"epochs": 1, "imgsz": 64, "batch": 2, "device": "cpu"})
    pipeline = app_ctx.learning_pipeline
    identifier = pipeline.create(project.id, config)
    pipeline.run(identifier, 1, "inspect")
    pipeline.run(identifier, 1, "prepare")
    train = pipeline.run(identifier, 1, "train")
    assert Path(train["weights"]).is_file()
    report = pipeline.run(identifier, 1, "evaluate")
    assert "mAP50-95" in report["metrics"]
    assert report["model_id"] == train["model_id"]
