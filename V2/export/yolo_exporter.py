"""YOLO detection and segmentation dataset exporter for V2."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any
import yaml

from core.database import V2Database
from core.exceptions import ExportError
from core.geometry import bbox_from_polygon, validate_geometry
from core.image_io import atomic_write_json, atomic_write_text
from core.project_service import ProjectService
from core.types import AnnotationRecord, ImageRecord, ReviewStatus, TaskType, new_uuid, utc_now_iso
from dataset.importer import DatasetManager

TRUSTED_REVIEW_STATUSES = {ReviewStatus.APPROVED.value, ReviewStatus.CORRECTED.value}


@dataclass(slots=True)
class ExportSummary:
    output_dir: str
    task_type: str
    exported_images: int = 0
    exported_annotations: int = 0
    skipped_annotations: int = 0
    split_counts: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    data_yaml_path: str = ""
    reports_dir: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_yolo_split_dataset(
    *,
    images: list[ImageRecord],
    annotations_by_image: dict[str, list[AnnotationRecord]],
    class_map: dict[str, int],
    output_dir: Path,
    task_type: str = TaskType.SEGMENTATION.value,
    split_overrides: dict[str, str] | None = None,
    strict: bool = True,
    allow_box_to_poly_fallback: bool = False,
) -> ExportSummary:
    """Write images/{train,val}, labels/{train,val}, classes.txt, and data.yaml cleanly."""
    output_dir = Path(output_dir)
    for sub in ("images/train", "images/val", "labels/train", "labels/val", "reports"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    idx_to_name = {idx: name for name, idx in class_map.items()}
    summary = ExportSummary(
        output_dir=str(output_dir),
        task_type=task_type,
        data_yaml_path=str(output_dir / "data.yaml"),
        reports_dir=str(output_dir / "reports"),
    )
    split_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    used_stems: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    seen_splits: set[str] = set()

    for im in images:
        src = Path(im.file_path)
        if im.is_corrupt or not src.is_file() or im.width <= 0 or im.height <= 0:
            summary.warnings.append(f"Skipped corrupt or missing image '{im.file_name}'.")
            continue

        split = (split_overrides or {}).get(im.id, im.split)
        if split not in {"train", "val", "test"}:
            split = "train"
        seen_splits.add(split)
        split_counts[split] += 1

        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        stem = src.stem
        out_name = src.name
        if stem.casefold() in used_stems.setdefault(split, set()):
            out_name = f"{stem}_{im.id[:6]}{src.suffix}"
        used_stems[split].add(Path(out_name).stem.casefold())

        dst_img = img_dir / out_name
        shutil.copy2(src, dst_img)

        lines: list[str] = []
        for ann in annotations_by_image.get(im.id, []):
            if ann.is_deleted or ann.review_status == ReviewStatus.REJECTED.value:
                continue
            if ann.class_name not in class_map:
                msg = f"{im.file_name}: class '{ann.class_name}' missing from project classes."
                if strict:
                    raise ExportError(msg)
                summary.warnings.append(msg)
                summary.skipped_annotations += 1
                continue

            cls_idx = class_map[ann.class_name]
            if task_type == TaskType.SEGMENTATION.value:
                poly = ann.polygon
                if (not poly or not poly[0] or len(poly[0]) < 3) and allow_box_to_poly_fallback and ann.bbox:
                    x1, y1, x2, y2 = ann.bbox
                    poly = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
                if not poly or not poly[0] or len(poly[0]) < 3:
                    msg = f"{im.file_name}: annotation '{ann.class_name}' lacks polygon for segmentation export."
                    if strict:
                        raise ExportError(msg)
                    summary.warnings.append(msg)
                    summary.skipped_annotations += 1
                    continue
                errs = validate_geometry(ann.bbox, poly, im.width, im.height, require_polygon=True)
                if errs:
                    if strict:
                        raise ExportError(f"{im.file_name}: invalid polygon geometry: {errs}")
                    summary.warnings.append(f"{im.file_name}: skipped invalid polygon: {errs}")
                    summary.skipped_annotations += 1
                    continue
                for ring in poly:
                    if len(ring) < 3:
                        continue
                    coords = [
                        f"{max(0.0, min(1.0, float(pt[0]) / float(im.width))):.6f} "
                        f"{max(0.0, min(1.0, float(pt[1]) / float(im.height))):.6f}"
                        for pt in ring
                    ]
                    lines.append(f"{cls_idx} " + " ".join(coords))
                    summary.exported_annotations += 1
                    class_counts[ann.class_name] += 1
            else:
                box = ann.bbox or bbox_from_polygon(ann.polygon)
                if not box:
                    if strict:
                        raise ExportError(f"{im.file_name}: annotation '{ann.class_name}' lacks bounding box.")
                    summary.skipped_annotations += 1
                    continue
                xc = max(0.0, min(1.0, ((box[0] + box[2]) * 0.5) / float(im.width)))
                yc = max(0.0, min(1.0, ((box[1] + box[3]) * 0.5) / float(im.height)))
                bw = max(0.0, min(1.0, (box[2] - box[0]) / float(im.width)))
                bh = max(0.0, min(1.0, (box[3] - box[1]) / float(im.height)))
                lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                summary.exported_annotations += 1
                class_counts[ann.class_name] += 1

        lbl_path = lbl_dir / f"{dst_img.stem}.txt"
        atomic_write_text(lbl_path, "\n".join(lines) + ("\n" if lines else ""))
        summary.exported_images += 1

    ordered_names = {i: idx_to_name[i] for i in sorted(idx_to_name)}
    atomic_write_text(
        output_dir / "classes.txt",
        "\n".join(ordered_names[i] for i in sorted(ordered_names)) + ("\n" if ordered_names else ""),
    )
    yaml_payload: dict[str, Any] = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val" if "val" in seen_splits else "images/train",
        "nc": len(ordered_names),
        "names": ordered_names,
    }
    if "test" in seen_splits:
        yaml_payload["test"] = "images/test"
    atomic_write_text(output_dir / "data.yaml", yaml.safe_dump(yaml_payload, sort_keys=False))

    summary.split_counts = dict(split_counts)
    summary.class_counts = dict(class_counts)
    atomic_write_json(output_dir / "reports" / "export_summary.json", summary.to_dict())
    return summary


class YoloDatasetExporter:
    """High-level V2 exporter keeping approved ground truth strictly separate from unreviewed predictions."""

    def __init__(self, db: V2Database, datasets: DatasetManager) -> None:
        self.db = db
        self.datasets = datasets
        self.projects = ProjectService(db)

    def export_final_dataset(
        self,
        *,
        project_id: str,
        dataset_ids: list[str],
        output_dir: Path,
        task_type: str = TaskType.SEGMENTATION.value,
        val_ratio: float = 0.2,
        seed: int = 42,
        include_approved_only: bool = True,
        validation_report: dict[str, Any] | None = None,
    ) -> ExportSummary:
        """Export trusted ground truth into `output_dir` (e.g., `exports/final_dataset`)."""
        from training.seed_preparer import assign_leakage_free_splits, load_annotations_by_image

        class_map, _ = self.projects.class_index_map(project_id)
        if not class_map:
            raise ExportError("Project has no active classes to export.")

        all_images: list[ImageRecord] = []
        for ds_id in dataset_ids:
            all_images.extend(self.datasets.list_images(ds_id, include_corrupt=False))

        anns_by_img = load_annotations_by_image(self.db, [im.id for im in all_images])
        eligible_images: list[ImageRecord] = []
        filtered_anns: dict[str, list[AnnotationRecord]] = {}

        for im in all_images:
            raw_anns = anns_by_img.get(im.id, [])
            if include_approved_only:
                trusted = [a for a in raw_anns if a.review_status in TRUSTED_REVIEW_STATUSES or a.is_ground_truth]
                has_unresolved = any(a.review_status == ReviewStatus.PENDING.value and not a.is_ground_truth for a in raw_anns)
                if has_unresolved:
                    continue
                empty_ok = self.db.query_one(
                    "SELECT 1 FROM review_decisions WHERE image_id = ? AND decision = 'empty'",
                    (im.id,),
                )
                if not trusted and not empty_ok:
                    continue
                filtered_anns[im.id] = trusted
                eligible_images.append(im)
            else:
                filtered_anns[im.id] = [a for a in raw_anns if a.review_status != ReviewStatus.REJECTED.value]
                if filtered_anns[im.id]:
                    eligible_images.append(im)

        if not eligible_images:
            raise ExportError("No approved or corrected ground-truth images available for export.")

        split_overrides = assign_leakage_free_splits(eligible_images, val_ratio=val_ratio, seed=seed)
        summary = write_yolo_split_dataset(
            images=eligible_images,
            annotations_by_image=filtered_anns,
            class_map=class_map,
            output_dir=output_dir,
            task_type=task_type,
            split_overrides=split_overrides,
            strict=True,
            allow_box_to_poly_fallback=True,
        )
        if validation_report is not None:
            atomic_write_json(Path(output_dir) / "reports" / "validation_report.json", validation_report)

        self.db.execute(
            "INSERT INTO exports (id, project_id, dataset_id, output_dir, report_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (new_uuid(), project_id, dataset_ids[0] if dataset_ids else None, str(output_dir), json.dumps(summary.to_dict()), utc_now_iso()),
        )
        return summary
