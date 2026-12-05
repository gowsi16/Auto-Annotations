"""Comprehensive dataset quality inspection service."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from app.core.annotation_types import ImageStatus
from app.database.connection import DatabaseManager
from app.database.repositories import AnnotationRepository, DatasetRepository, ImageRepository
from app.modules.dataset_inspector.grouping import components, image_groups, near_pairs
from app.utils.image_utils import probe_image


@dataclass(slots=True)
class InspectionReport:
    """Structured quality diagnostics for a dataset."""

    dataset_id: str
    dataset_name: str
    total_images: int
    valid_images: int
    corrupt_images: int
    corrupt_files: list[dict[str, str]] = field(default_factory=list)
    exact_duplicate_groups: list[list[str]] = field(default_factory=list)
    near_duplicate_groups: list[list[str]] = field(default_factory=list)
    dimension_summary: dict[str, Any] = field(default_factory=dict)
    split_counts: dict[str, int] = field(default_factory=dict)
    status_counts: dict[str, int] = field(default_factory=dict)
    class_distribution: dict[str, int] = field(default_factory=dict)
    missing_label_images: list[str] = field(default_factory=list)
    empty_label_images: list[str] = field(default_factory=list)
    invalid_label_issues: list[dict[str, Any]] = field(default_factory=list)
    leakage_groups: list[list[str]] = field(default_factory=list)
    total_annotations: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_name": self.dataset_name,
            "total_images": self.total_images,
            "valid_images": self.valid_images,
            "corrupt_images": self.corrupt_images,
            "corrupt_files": self.corrupt_files,
            "exact_duplicate_groups": self.exact_duplicate_groups,
            "near_duplicate_groups": self.near_duplicate_groups,
            "dimension_summary": self.dimension_summary,
            "split_counts": self.split_counts,
            "status_counts": self.status_counts,
            "class_distribution": self.class_distribution,
            "missing_label_images": self.missing_label_images,
            "empty_label_images": self.empty_label_images,
            "invalid_label_issues": self.invalid_label_issues,
            "leakage_groups": self.leakage_groups,
            "total_annotations": self.total_annotations,
        }


class DatasetInspector:
    """Inspects image integrity, dimensions, duplicates, splits, and annotation validity."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.dataset_repo = DatasetRepository(db)
        self.image_repo = ImageRepository(db)
        self.annotation_repo = AnnotationRepository(db)

    def inspect_dataset(self, dataset_id: str, reverify_files: bool = False) -> InspectionReport:
        dataset = self.dataset_repo.get(dataset_id)
        if dataset is None:
            raise ValueError(f"Dataset '{dataset_id}' not found.")

        images = self.image_repo.list_by_dataset(dataset_id)
        corrupt_files: list[dict[str, str]] = []
        sha_groups: dict[str, list[str]] = defaultdict(list)
        dhash_items: list[tuple[str, str]] = []
        resolution_counter: Counter[str] = Counter()
        split_counter: Counter[str] = Counter()
        image_splits = {im.id: im.split for im in images}
        image_names = {im.id: im.file_name for im in images}
        status_counter: Counter[str] = Counter()
        class_counter: Counter[str] = Counter()
        missing_labels: list[str] = []
        empty_labels: list[str] = []
        invalid_labels: list[dict[str, Any]] = []

        widths: list[int] = []
        heights: list[int] = []
        total_annotations = 0

        for im in images:
            split_counter[im.split] += 1
            status_counter[im.annotation_status] += 1

            is_corrupt = im.is_corrupt
            err_msg = im.error_message
            if reverify_files and not is_corrupt:
                probe = probe_image(Path(im.file_path))
                if not probe.is_valid:
                    is_corrupt = True
                    err_msg = probe.error or "Unreadable image"

            if is_corrupt:
                corrupt_files.append({"file_name": im.file_name, "file_path": im.file_path, "error": err_msg})
            else:
                widths.append(im.width)
                heights.append(im.height)
                resolution_counter[f"{im.width}x{im.height}"] += 1
                if im.sha256:
                    sha_groups[im.sha256].append(im.id)
                if im.dhash:
                    dhash_items.append((im.id, im.dhash))

            issue = im.metadata.get("label_issue")
            if issue == "missing_label":
                missing_labels.append(im.file_name)
            elif issue == "empty_label":
                empty_labels.append(im.file_name)
            elif issue == "invalid_label":
                invalid_labels.append(
                    {"file_name": im.file_name, "errors": im.metadata.get("label_errors", [])}
                )

            anns = self.annotation_repo.list_by_image(im.id)
            if not anns and not issue and im.annotation_status == ImageStatus.UNANNOTATED.value:
                if dataset.source_type in {"yolo", "zip_yolo"}:
                    missing_labels.append(im.file_name)

            for ann in anns:
                if ann.review_status == "rejected":
                    continue
                total_annotations += 1
                class_counter[ann.class_name or f"class_{ann.class_index}"] += 1
                geom_errors = _validate_annotation_geometry(ann.bbox, ann.polygon, im.width, im.height)
                if geom_errors:
                    invalid_labels.append(
                        {"file_name": im.file_name, "annotation_id": ann.id, "errors": geom_errors}
                    )

        exact_dups = [names for names in sha_groups.values() if len(names) > 1]
        near_dups = _find_near_duplicate_groups(dhash_items, max_hamming=4)
        # Filter near_dups that are identical to exact_dups
        exact_sets = {frozenset(g) for g in exact_dups}
        near_dups = [g for g in near_dups if frozenset(g) not in exact_sets]
        leakage_groups = [
            [image_names[key] for key in group]
            for group in image_groups([im for im in images if not im.is_corrupt])
            if len({image_splits[key] for key in group} - {"unassigned"}) > 1
        ]

        dim_summary = {
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
            "top_resolutions": dict(resolution_counter.most_common(10)),
        }

        return InspectionReport(
            dataset_id=dataset.id,
            dataset_name=dataset.name,
            total_images=len(images),
            valid_images=len(images) - len(corrupt_files),
            corrupt_images=len(corrupt_files),
            corrupt_files=corrupt_files,
            exact_duplicate_groups=[[image_names[key] for key in group] for group in exact_dups],
            near_duplicate_groups=[[image_names[key] for key in group] for group in near_dups],
            leakage_groups=leakage_groups,
            dimension_summary=dim_summary,
            split_counts=dict(split_counter),
            status_counts=dict(status_counter),
            class_distribution=dict(sorted(class_counter.items())),
            missing_label_images=sorted(set(missing_labels)),
            empty_label_images=sorted(set(empty_labels)),
            invalid_label_issues=invalid_labels,
            total_annotations=total_annotations,
        )


def _validate_annotation_geometry(
    bbox: list[float] | None,
    polygon: list[list[list[float]]] | None,
    width: int,
    height: int,
) -> list[str]:
    errors: list[str] = []
    if bbox is not None:
        if len(bbox) != 4 or not all(math.isfinite(value) for value in bbox):
            errors.append("Bounding box must have 4 finite coordinates")
        else:
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                errors.append(f"Degenerate bounding box {bbox}")
            if width > 0 and height > 0:
                if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                    errors.append(f"Bounding box out of image bounds ({width}x{height})")
    if polygon is not None:
        for ring in polygon:
            if len(ring) < 3 or any(
                len(point) != 2 or not all(math.isfinite(value) for value in point)
                for point in ring
            ):
                errors.append("Polygon ring requires at least 3 finite coordinate pairs")
                continue
            if any(not (0 <= x <= width and 0 <= y <= height) for x, y in ring):
                errors.append("Polygon coordinates are out of image bounds")
            closed = [*ring, ring[0]]
            area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(closed, closed[1:]))
            if abs(area) < 1e-6:
                errors.append("Polygon ring has zero area")
    return errors


def _find_near_duplicate_groups(items: list[tuple[str, str]], max_hamming: int = 4) -> list[list[str]]:
    if max_hamming != 4:
        raise ValueError("The perceptual hash index is configured for distance four.")
    return [group for group in components((key for key, _ in items), near_pairs(items)) if len(group) > 1]
