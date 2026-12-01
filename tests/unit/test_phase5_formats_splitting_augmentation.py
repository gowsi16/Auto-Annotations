"""Unit and round-trip fidelity tests for Phase 5 Formats, Splitting, Exports, Augmentation, and Active Learning."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import pytest

from app.core.annotation_types import ReviewStatus, TaskType
from app.core.context import AppContext
from app.core.exceptions import FormatError
from app.database.models import AnnotationRecord
from app.modules.training_engine.augmenter import AugmentationConfig, augment_yolo_split_directory
from tests.conftest import make_synthetic_image


def test_yolo_detection_and_segmentation_roundtrip_coordinate_fidelity(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project(
        "Roundtrip Project",
        task_type=TaskType.SEGMENTATION.value,
        class_names=["bracket", "bolt"],
    )
    classes = {c.name: c for c in app_ctx.class_manager.list_classes(proj.id)}

    img_dir = tmp_path / "imgs"
    make_synthetic_image(img_dir / "item_01.jpg", 400, 300)
    make_synthetic_image(img_dir / "item_02.jpg", 400, 300)
    make_synthetic_image(img_dir / "item_03.jpg", 400, 300)
    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [img_dir])
    imgs = app_ctx.dataset_manager.list_images(ds_sum.dataset.id)

    # Create approved polygon, manual bbox, unreviewed AI, and rejected annotation
    poly_pts = [[[40.0, 60.0], [160.0, 60.0], [160.0, 180.0], [40.0, 180.0]]]
    ann_poly = app_ctx.review_engine.create_manual_annotation(
        image_id=imgs[0].id,
        project_id=proj.id,
        class_id=classes["bracket"].id,
        class_index=classes["bracket"].class_index,
        class_name="bracket",
        bbox=[40.0, 60.0, 160.0, 180.0],
        polygon=poly_pts,
        task_type=TaskType.SEGMENTATION.value,
    )
    # Edit polygon via ReviewEngine before export
    edited_poly = [[[50.0, 70.0], [170.0, 70.0], [170.0, 190.0], [50.0, 190.0]]]
    app_ctx.review_engine.update_annotation(ann_poly.id, polygon=edited_poly)

    # Unreviewed AI prediction & rejected prediction MUST NOT enter default trusted export
    app_ctx.review_engine.ann_repo.bulk_insert(
        [
            AnnotationRecord(
                image_id=imgs[1].id,
                project_id=proj.id,
                class_id=classes["bolt"].id,
                class_index=classes["bolt"].class_index,
                class_name="bolt",
                confidence=0.92,
                bbox=[100.0, 50.0, 200.0, 150.0],
                review_status=ReviewStatus.AI_GENERATED.value,
            ),
            AnnotationRecord(
                image_id=imgs[2].id,
                project_id=proj.id,
                class_id=classes["bolt"].id,
                class_index=classes["bolt"].class_index,
                class_name="bolt",
                confidence=0.40,
                bbox=[10.0, 10.0, 50.0, 50.0],
                review_status=ReviewStatus.REJECTED.value,
            ),
        ]
    )

    # 1. Export YOLO Segmentation + ZIP
    seg_out = tmp_path / "export_yolo_seg"
    rec_seg, rep_seg = app_ctx.export_engine.export_dataset(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="yolo_segmentation",
        output_dir=seg_out,
        create_zip=True,
    )
    assert rep_seg.exported_images == 3
    assert rep_seg.exported_annotations == 1  # Only the edited/manual polygon
    assert (seg_out / "data.yaml").exists()
    assert Path(rec_seg.archive_path).exists() and zipfile.is_zipfile(rec_seg.archive_path)

    # Re-import exported YOLO Segmentation into a fresh project and verify exact coordinate round-trip!
    proj_re = app_ctx.project_manager.create_project("Reimported Seg", task_type=TaskType.SEGMENTATION.value)
    re_sum = app_ctx.dataset_manager.import_yolo_dataset(proj_re.id, seg_out)
    assert re_sum.imported_annotations == 1
    re_imgs = app_ctx.dataset_manager.list_images(re_sum.dataset.id)
    re_anns = [a for im in re_imgs for a in app_ctx.review_engine.get_image_annotations(im.id)]
    assert len(re_anns) == 1
    assert re_anns[0].class_name == "bracket"
    for p_orig, p_re in zip(edited_poly[0], re_anns[0].polygon[0]):
        assert abs(p_orig[0] - p_re[0]) <= 1.0
        assert abs(p_orig[1] - p_re[1]) <= 1.0

    # 2. Export YOLO Detection (explicitly including polygon->bbox conversion warning)
    det_out = tmp_path / "export_yolo_det"
    _rec_det, rep_det = app_ctx.export_engine.export_dataset(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="yolo_detection",
        output_dir=det_out,
    )
    assert rep_det.exported_annotations == 1

    # 3. Export COCO JSON & Pascal VOC XML
    coco_out = tmp_path / "export_coco"
    _rec_coco, rep_coco = app_ctx.export_engine.export_dataset(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="coco_json",
        output_dir=coco_out,
    )
    assert rep_coco.exported_annotations == 1
    coco_files = list((coco_out / "annotations").glob("instances_*.json"))
    assert len(coco_files) >= 1
    coco_payloads = [json.loads(f.read_text(encoding="utf-8")) for f in coco_files]
    total_coco_anns = sum(len(p["annotations"]) for p in coco_payloads)
    assert total_coco_anns == 1

    voc_out = tmp_path / "export_voc"
    _rec_voc, rep_voc = app_ctx.export_engine.export_dataset(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="pascal_voc_xml",
        output_dir=voc_out,
    )
    assert rep_voc.exported_annotations == 1
    assert len(rep_voc.warnings) >= 1  # Explicitly warned about polygon vertices not stored in VOC XML
    xml_files = list((voc_out / "Annotations").glob("*.xml"))
    assert len(xml_files) == 3
    parsed_roots = [ET.parse(xf).getroot() for xf in xml_files]
    voc_boxes = [obj.find("bndbox") for rt in parsed_roots for obj in rt.findall("object")]
    assert len(voc_boxes) == 1
    assert voc_boxes[0].findtext("xmin") == "50"
    assert voc_boxes[0].findtext("ymin") == "70"
    assert voc_boxes[0].findtext("xmax") == "170"
    assert voc_boxes[0].findtext("ymax") == "190"


def test_strict_export_refuses_silent_discard_and_augmentation_transforms(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project("Strict Format", task_type=TaskType.DETECTION.value, class_names=["cap"])
    cls_cap = app_ctx.class_manager.list_classes(proj.id)[0]
    img_dir = tmp_path / "imgs"
    make_synthetic_image(img_dir / "one.jpg", 200, 100)
    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [img_dir])
    im = app_ctx.dataset_manager.list_images(ds_sum.dataset.id)[0]

    # Box-only annotation without polygon
    app_ctx.review_engine.create_manual_annotation(
        image_id=im.id,
        project_id=proj.id,
        class_id=cls_cap.id,
        class_index=cls_cap.class_index,
        class_name="cap",
        bbox=[20.0, 10.0, 60.0, 50.0],
    )

    with pytest.raises(FormatError):
        app_ctx.export_engine.export_dataset(
            project_id=proj.id,
            dataset_id=ds_sum.dataset.id,
            format_name="yolo_segmentation",
            output_dir=tmp_path / "strict_seg",
            strict_types=True,
        )

    # Export YOLO Detection and apply H-Flip + Rot90 augmentation
    det_out = tmp_path / "aug_det"
    app_ctx.export_engine.export_dataset(
        project_id=proj.id,
        dataset_id=ds_sum.dataset.id,
        format_name="yolo_detection",
        output_dir=det_out,
        split_ratios=(1.0, 0.0, 0.0),
    )
    aug_count = augment_yolo_split_directory(
        det_out,
        split="train",
        task_type="detection",
        cfg=AugmentationConfig(horizontal_flip=True, vertical_flip=False, brightness_contrast=False, rotate_90=True),
    )
    assert aug_count == 2
    hflip_lbl = (det_out / "labels" / "train" / "one_aug_hflip.txt").read_text(encoding="utf-8").strip().split()
    # Original xc = 40 / 200 = 0.2 -> hflip xc = 0.8
    assert float(hflip_lbl[1]) == pytest.approx(0.8, abs=1e-4)
    rot_lbl = (det_out / "labels" / "train" / "one_aug_rot90.txt").read_text(encoding="utf-8").strip().split()
    # Original xc=0.2, yc=0.3 -> rot90 xc = 1 - 0.3 = 0.7, yc = 0.2
    assert float(rot_lbl[1]) == pytest.approx(0.7, abs=1e-4)
    assert float(rot_lbl[2]) == pytest.approx(0.2, abs=1e-4)


def test_active_learning_uncertainty_ranking(app_ctx: AppContext, tmp_path: Path) -> None:
    proj = app_ctx.project_manager.create_project("AL Project", class_names=["part"])
    cls_part = app_ctx.class_manager.list_classes(proj.id)[0]
    img_dir = tmp_path / "imgs"
    make_synthetic_image(img_dir / "confident.jpg", 120, 120)
    make_synthetic_image(img_dir / "uncertain.jpg", 120, 120)
    ds_sum = app_ctx.dataset_manager.import_images(proj.id, [img_dir])
    imgs = app_ctx.dataset_manager.list_images(ds_sum.dataset.id)

    app_ctx.review_engine.ann_repo.bulk_insert(
        [
            AnnotationRecord(
                image_id=imgs[0].id,
                project_id=proj.id,
                class_id=cls_part.id,
                class_index=0,
                class_name="part",
                confidence=0.96,
                bbox=[10, 10, 50, 50],
                review_status=ReviewStatus.AI_GENERATED.value,
            ),
            AnnotationRecord(
                image_id=imgs[1].id,
                project_id=proj.id,
                class_id=cls_part.id,
                class_index=0,
                class_name="part",
                confidence=0.31,
                bbox=[10, 10, 50, 50],
                review_status=ReviewStatus.AI_GENERATED.value,
            ),
        ]
    )
    ranked = app_ctx.training_engine.select_uncertain_images(ds_sum.dataset.id, top_k=5)
    assert len(ranked) == 2
    assert ranked[0].file_name == "uncertain.jpg"
