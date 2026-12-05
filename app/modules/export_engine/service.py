"""Dataset splitting, trusted-annotation filtering, ZIP packaging, and export orchestration."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import random
from typing import Any
import zipfile

from app.core.annotation_types import DatasetSplit, ReviewStatus, new_uuid
from app.core.config import AppConfig
from app.core.exceptions import ExportError, ValidationError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import AnnotationRecord, ExportRecord, ImageRecord
from app.database.repositories import (
    AnnotationRepository,
    ClassRepository,
    DatasetRepository,
    ExportRepository,
    ImageRepository,
    ProjectRepository,
)
from app.formats import (
    BaseFormatAdapter,
    CocoFormatAdapter,
    ExportContext,
    ExportReport,
    PascalVocFormatAdapter,
    YoloDetectionFormatAdapter,
    YoloSegmentationFormatAdapter,
)
from app.utils.file_utils import atomic_write_text
from app.formats.coco import CocoDetectionFormatAdapter, CocoSegmentationFormatAdapter
from app.modules.dataset_inspector.grouping import image_groups
from app.modules.dataset_inspector.service import _validate_annotation_geometry

logger = get_logger("modules.export_engine")


def _grouped_export_split(images, ratios):
    if any(value < 0 for value in ratios) or abs(sum(ratios) - 1) > 0.02:
        raise ValidationError("Train, validation, and test ratios must sum to 1.0.")
    splits = ("train", "val", "test")
    groups = image_groups(images)
    assignments = {}
    counts = dict.fromkeys(splits, 0)
    by_id = {image.id: image for image in images}
    unassigned = []
    for group in groups:
        assigned = {by_id[key].split for key in group} - {"unassigned"}
        if len(assigned) > 1:
            raise ValidationError("Related images appear in multiple export splits.")
        if not assigned:
            unassigned.append(group)
            continue
        split = assigned.pop()
        assignments.update(dict.fromkeys(group, split))
        counts[split] += len(group)
    random.Random(42).shuffle(unassigned)
    for group in unassigned:
        split, _ = max(((split, ratio * len(images) - counts[split])
                        for split, ratio in zip(splits, ratios) if ratio > 0), key=lambda item: item[1])
        assignments.update(dict.fromkeys(group, split))
        counts[split] += len(group)
    return [replace(image, split=assignments[image.id]) for image in images]

FORMAT_ADAPTERS: dict[str, type[BaseFormatAdapter]] = {
    "yolo_detection": YoloDetectionFormatAdapter,
    "yolo_segmentation": YoloSegmentationFormatAdapter,
    "coco_json": CocoFormatAdapter,
    "coco_detection": CocoDetectionFormatAdapter,
    "coco_segmentation": CocoSegmentationFormatAdapter,
    "pascal_voc_xml": PascalVocFormatAdapter,
}


class ExportEngine:
    """Handles deterministic train/val/test splitting and multi-format dataset exports."""

    def __init__(self, db: DatabaseManager, app_config: AppConfig) -> None:
        self.db = db
        self.app_config = app_config
        self.project_repo = ProjectRepository(db)
        self.dataset_repo = DatasetRepository(db)
        self.image_repo = ImageRepository(db)
        self.cls_repo = ClassRepository(db)
        self.ann_repo = AnnotationRepository(db)
        self.export_repo = ExportRepository(db)

    def apply_dataset_split(
        self,
        dataset_id: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.2,
        test_ratio: float = 0.1,
        seed: int = 42,
        overwrite_existing: bool = True,
    ) -> dict[str, int]:
        """Deterministically partition valid dataset images into train/val/test splits."""
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 0.02 or any(r < 0 for r in (train_ratio, val_ratio, test_ratio)):
            raise ValidationError("Train, validation, and test ratios must sum to 1.0.")

        images = [im for im in self.image_repo.list_by_dataset(dataset_id) if not im.is_corrupt]
        if not images:
            raise ExportError("No valid images available to split.")

        candidates = [
            im
            for im in images
            if overwrite_existing or im.split == DatasetSplit.UNASSIGNED.value
        ]
        rng = random.Random(seed)
        rng.shuffle(candidates)

        n = len(candidates)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        if n >= 2 and train_ratio > 0 and n_train == 0:
            n_train = 1
        if n_train + n_val > n:
            n_val = max(0, n - n_train)

        updates: list[tuple[str, str]] = []
        counts = {"train": 0, "val": 0, "test": 0}
        for i, im in enumerate(candidates):
            if i < n_train:
                sp = DatasetSplit.TRAIN.value
            elif i < n_train + n_val:
                sp = DatasetSplit.VAL.value
            else:
                sp = DatasetSplit.TEST.value
            updates.append((sp, im.id))
            counts[sp] += 1

        self.image_repo.update_splits(updates)
        return counts

    def export_dataset(
        self,
        project_id: str,
        dataset_id: str,
        format_name: str,
        output_dir: Path | None = None,
        trusted_statuses: list[str] | None = None,
        create_zip: bool = False,
        strict_types: bool = False,
        allow_box_to_poly_fallback: bool = False,
        auto_split_if_unassigned: bool = True,
        split_ratios: tuple[float, float, float] = (0.7, 0.2, 0.1),
        image_ids: set[str] | None = None,
        only_ground_truth: bool = False,
    ) -> tuple[ExportRecord, ExportReport]:
        """Export dataset with strict status filtering, validation, and export audit report."""
        adapter_cls = FORMAT_ADAPTERS.get(format_name)
        if adapter_cls is None:
            raise ExportError(f"Unsupported export format '{format_name}'.")

        project = self.project_repo.get(project_id)
        dataset = self.dataset_repo.get(dataset_id)
        if project is None or dataset is None or dataset.project_id != project_id:
            raise ExportError("Project or dataset not found.")

        classes = self.cls_repo.list_by_project(project_id, active_only=True)
        images = self.image_repo.list_by_dataset(dataset_id)
        if image_ids is not None:
            images = [im for im in images if im.id in image_ids]
        if not images:
            raise ExportError("Cannot export an empty dataset.")

        if strict_types and auto_split_if_unassigned:
            images = _grouped_export_split(images, split_ratios)
        elif auto_split_if_unassigned and all(im.split == DatasetSplit.UNASSIGNED.value for im in images if not im.is_corrupt):
            self.apply_dataset_split(dataset_id, *split_ratios, overwrite_existing=False)
            images = self.image_repo.list_by_dataset(dataset_id)
            if image_ids is not None:
                images = [im for im in images if im.id in image_ids]

        allowed_statuses = set(
            trusted_statuses
            or [
                ReviewStatus.APPROVED.value,
                ReviewStatus.CORRECTED.value,
                ReviewStatus.MANUAL.value,
                ReviewStatus.VERIFIED_GROUND_TRUTH.value,
            ]
        )
        if strict_types:
            split_by_id = {im.id: im.split for im in images}
            for group in image_groups(images):
                if len({split_by_id[key] for key in group} - {"unassigned"}) > 1:
                    raise ValidationError("Related images appear in multiple export splits.")

        anns_by_img: dict[str, list[AnnotationRecord]] = defaultdict(list)
        excluded_untrusted = 0
        for im in images:
            for ann in self.ann_repo.list_by_image(im.id, include_deleted=False):
                if only_ground_truth and not (ann.is_ground_truth or ann.source == "human"):
                    excluded_untrusted += 1
                    continue
                if ann.review_status in allowed_statuses:
                    if strict_types and (
                        errors := _validate_annotation_geometry(ann.bbox, ann.polygon, im.width, im.height)
                    ):
                        raise ValidationError(f"{im.file_name} / {ann.id}: {errors}")
                    anns_by_img[im.id].append(ann)
                else:
                    excluded_untrusted += 1

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_dir = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else (self.app_config.exports_dir / f"{project.name}_{format_name}_{stamp}_{new_uuid()[:8]}")
        )
        target_dir.mkdir(parents=True, exist_ok=True)

        ctx = ExportContext(
            output_dir=target_dir,
            classes=classes,
            images=images,
            annotations_by_image=anns_by_img,
            project_name=project.name,
            strict_types=strict_types,
            allow_box_to_poly_fallback=allow_box_to_poly_fallback,
        )
        adapter = adapter_cls()
        report = adapter.export_dataset(ctx)
        if strict_types and (report.errors or report.skipped_annotations or report.exported_images != len(images)):
            raise ExportError(f"Export omitted data: {report.errors or report.warnings}")
        report_dict = report.to_dict()
        report_dict["excluded_untrusted_or_rejected_annotations"] = excluded_untrusted
        report_dict["trusted_statuses"] = sorted(allowed_statuses)

        report_file = target_dir / "export_report.json"
        atomic_write_text(report_file, json.dumps(report_dict, indent=2))

        archive_path = ""
        if create_zip:
            zip_target = target_dir.parent / f"{target_dir.name}.zip"
            with zipfile.ZipFile(zip_target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for item in sorted(target_dir.rglob("*")):
                    if item.is_file():
                        zf.write(item, arcname=item.relative_to(target_dir))
            archive_path = str(zip_target)

        record = ExportRecord(
            project_id=project_id,
            dataset_id=dataset_id,
            format_name=format_name,
            output_path=str(target_dir),
            archive_path=archive_path,
            split_config={
                "train": split_ratios[0],
                "val": split_ratios[1],
                "test": split_ratios[2],
                "trusted_statuses": sorted(allowed_statuses),
            },
            report=report_dict,
        )
        self.export_repo.create(record)
        logger.info(
            "Exported '%s' (%s): %d images, %d annotations",
            project.name,
            format_name,
            report.exported_images,
            report.exported_annotations,
        )
        return record, report

    def list_exports(self, project_id: str) -> list[ExportRecord]:
        return self.export_repo.list_by_project(project_id)
