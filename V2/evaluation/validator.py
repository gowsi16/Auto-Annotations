"""Comprehensive dataset and YOLO export validation engine for Auto-Annotations V2."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any
import yaml

from core.geometry import compute_iou, polygon_area
from core.image_io import atomic_write_json, atomic_write_text, compute_dhash, compute_sha256, is_supported_image, probe_image
from core.types import TaskType
from dataset.grouping import connected_components, find_near_duplicate_pairs, related_stem


@dataclass(slots=True)
class ExportValidationResult:
    export_dir: str
    is_valid: bool
    total_images: int = 0
    total_labels: int = 0
    total_annotations: int = 0
    invalid_class_ids: list[str] = field(default_factory=list)
    invalid_polygons: list[str] = field(default_factory=list)
    empty_masks_or_labels: list[str] = field(default_factory=list)
    duplicate_annotations: list[str] = field(default_factory=list)
    missing_label_files: list[str] = field(default_factory=list)
    orphan_label_files: list[str] = field(default_factory=list)
    out_of_bounds_coords: list[str] = field(default_factory=list)
    leakage_pairs: list[list[str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DatasetValidator:
    """Validates exported YOLO segmentation/detection datasets for integrity and leakage."""

    def validate_yolo_export(
        self,
        export_dir: Path,
        *,
        task_type: str = TaskType.SEGMENTATION.value,
        write_report: bool = True,
    ) -> ExportValidationResult:
        root = Path(export_dir)
        res = ExportValidationResult(export_dir=str(root), is_valid=False)

        data_yaml = root / "data.yaml"
        if not data_yaml.is_file():
            res.missing_label_files.append("Missing data.yaml")
            return res
        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        names = cfg.get("names") or {}
        if isinstance(names, list):
            valid_class_ids = set(range(len(names)))
        elif isinstance(names, dict):
            valid_class_ids = {int(k) for k in names.keys()}
        else:
            valid_class_ids = set()

        sha_splits: dict[str, set[str]] = defaultdict(set)
        sha_names: dict[str, list[str]] = defaultdict(list)
        stem_splits: dict[str, set[str]] = defaultdict(set)
        stem_names: dict[str, list[str]] = defaultdict(list)
        dhash_items: list[tuple[str, str]] = []
        id_to_split: dict[str, str] = {}
        id_to_label: dict[str, str] = {}

        for split in ("train", "val", "test"):
            img_dir = root / "images" / split
            lbl_dir = root / "labels" / split
            if not img_dir.is_dir():
                continue

            img_files = [p for p in sorted(img_dir.iterdir()) if is_supported_image(p)]
            lbl_files = {p.stem: p for p in sorted(lbl_dir.glob("*.txt"))} if lbl_dir.is_dir() else {}
            img_stems = {p.stem for p in img_files}

            for orphan_stem in sorted(set(lbl_files) - img_stems):
                res.orphan_label_files.append(f"{split}/{orphan_stem}.txt")

            for img_path in img_files:
                res.total_images += 1
                probe = probe_image(img_path)
                if not probe.is_valid:
                    res.out_of_bounds_coords.append(f"{split}/{img_path.name}: corrupt image")
                    continue

                sha = compute_sha256(img_path)
                dhash = compute_dhash(img_path)
                key = f"{split}/{img_path.name}"
                sha_splits[sha].add(split)
                sha_names[sha].append(key)
                r_stem = related_stem(img_path.name)
                stem_splits[r_stem].add(split)
                stem_names[r_stem].append(key)
                if dhash:
                    dhash_items.append((key, dhash))
                    id_to_split[key] = split
                    id_to_label[key] = key

                lbl_path = lbl_files.get(img_path.stem)
                if lbl_path is None or not lbl_path.is_file():
                    res.missing_label_files.append(f"{split}/{img_path.name}")
                    continue

                res.total_labels += 1
                lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if not lines:
                    res.empty_masks_or_labels.append(f"{split}/{lbl_path.name}")
                    continue

                per_image_boxes: list[tuple[int, list[float]]] = []
                for ln_no, ln in enumerate(lines, 1):
                    parts = ln.split()
                    loc = f"{split}/{lbl_path.name}:{ln_no}"
                    try:
                        cid = int(float(parts[0]))
                        coords = [float(v) for v in parts[1:]]
                    except ValueError:
                        res.invalid_polygons.append(f"{loc} non-numeric token")
                        continue

                    if cid not in valid_class_ids:
                        res.invalid_class_ids.append(f"{loc} class_id={cid}")

                    if any(v < 0.0 or v > 1.0 for v in coords):
                        res.out_of_bounds_coords.append(f"{loc} coordinate outside [0, 1]")

                    if task_type == TaskType.SEGMENTATION.value:
                        if len(coords) < 6 or len(coords) % 2 != 0:
                            res.invalid_polygons.append(f"{loc} invalid polygon point count ({len(coords)})")
                            continue
                        pts = [[coords[i] * probe.width, coords[i + 1] * probe.height] for i in range(0, len(coords), 2)]
                        if polygon_area([pts]) < 2.0:
                            res.empty_masks_or_labels.append(f"{loc} zero/tiny polygon area")
                            continue
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        box = [min(xs), min(ys), max(xs), max(ys)]
                    else:
                        if len(coords) != 4 or coords[2] <= 0 or coords[3] <= 0:
                            res.invalid_polygons.append(f"{loc} invalid detection box")
                            continue
                        xc, yc, bw, bh = coords
                        box = [
                            (xc - bw / 2.0) * probe.width,
                            (yc - bh / 2.0) * probe.height,
                            (xc + bw / 2.0) * probe.width,
                            (yc + bh / 2.0) * probe.height,
                        ]

                    for prev_cid, prev_box in per_image_boxes:
                        if prev_cid == cid and compute_iou(box, prev_box) >= 0.92:
                            res.duplicate_annotations.append(f"{loc} duplicate object (class={cid})")
                            break
                    per_image_boxes.append((cid, box))
                    res.total_annotations += 1

        # Cross-split leakage checks (SHA-256, related stem, and dHash near duplicates)
        for sha, splits_set in sha_splits.items():
            if len(splits_set) > 1:
                res.leakage_pairs.append(sha_names[sha])
        for r_stem, splits_set in stem_splits.items():
            if len(splits_set) > 1:
                res.leakage_pairs.append(stem_names[r_stem])
        near = find_near_duplicate_pairs(dhash_items, max_hamming=4)
        for comp in connected_components((k for k, _ in dhash_items), near):
            if len({id_to_split[k] for k in comp}) > 1:
                res.leakage_pairs.append([id_to_label[k] for k in comp])

        res.is_valid = not (
            res.invalid_class_ids
            or res.invalid_polygons
            or res.duplicate_annotations
            or res.missing_label_files
            or res.orphan_label_files
            or res.out_of_bounds_coords
            or res.leakage_pairs
        )

        if write_report:
            rep_dir = root / "reports"
            rep_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(rep_dir / "validation_report.json", res.to_dict())
            atomic_write_text(
                rep_dir / "validation_report.txt",
                "\n".join(
                    [
                        f"Export Directory: {res.export_dir}",
                        f"Valid: {res.is_valid}",
                        f"Images: {res.total_images} | Labels: {res.total_labels} | Annotations: {res.total_annotations}",
                        f"Invalid class IDs: {len(res.invalid_class_ids)}",
                        f"Invalid polygons: {len(res.invalid_polygons)}",
                        f"Empty labels/masks: {len(res.empty_masks_or_labels)}",
                        f"Duplicate annotations: {len(res.duplicate_annotations)}",
                        f"Missing label files: {len(res.missing_label_files)}",
                        f"Orphan label files: {len(res.orphan_label_files)}",
                        f"Out-of-bounds coords: {len(res.out_of_bounds_coords)}",
                        f"Train/Val leakage groups: {len(res.leakage_pairs)}",
                    ]
                )
                + "\n",
            )
        return res
