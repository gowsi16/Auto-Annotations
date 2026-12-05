"""YOLO Detection format exporter (images, labels, classes.txt, data.yaml)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import shutil
import yaml

from app.core.exceptions import FormatError
from app.formats.base import (
    BaseFormatAdapter,
    ExportContext,
    ExportReport,
    build_class_index_lookup,
    resolve_split_dir_name,
)
from app.utils.file_utils import atomic_write_text
from app.utils.geometry import bbox_from_polygon


class YoloDetectionFormatAdapter(BaseFormatAdapter):
    """Exports datasets in Ultralytics YOLO Detection directory layout + data.yaml."""

    format_name = "yolo_detection"

    def export_dataset(self, ctx: ExportContext) -> ExportReport:
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        name_to_idx, export_names = build_class_index_lookup(ctx.classes)
        report = ExportReport(format_name=self.format_name, output_dir=str(ctx.output_dir), total_images=len(ctx.images))

        split_counts: Counter[str] = Counter()
        class_counts: Counter[str] = Counter()
        seen_splits: set[str] = set()
        stems_by_split: dict[str, set[str]] = {}

        for im in ctx.images:
            src_img = Path(im.file_path)
            if im.is_corrupt or not src_img.exists() or im.width <= 0 or im.height <= 0:
                report.warnings.append(f"Skipped invalid/missing image: {im.file_name}")
                continue

            split = resolve_split_dir_name(im.split)
            seen_splits.add(split)
            split_counts[split] += 1

            img_dir = ctx.output_dir / "images" / split
            lbl_dir = ctx.output_dir / "labels" / split
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            if split not in stems_by_split:
                stems_by_split[split] = {item.stem.casefold() for item in img_dir.iterdir()}
            out_img_name = _unique_stem_name(img_dir, src_img.name, im.id[:6], stems_by_split[split])
            dst_img = img_dir / out_img_name
            shutil.copy2(src_img, dst_img)

            lines: list[str] = []
            for ann in ctx.annotations_by_image.get(im.id, []):
                if ann.class_name not in name_to_idx:
                    msg = f"{im.file_name}: class '{ann.class_name}' not in project class list"
                    if ctx.strict_types:
                        raise FormatError(msg)
                    report.warnings.append(msg)
                    report.skipped_annotations += 1
                    continue

                cls_id = name_to_idx[ann.class_name]
                bbox = ann.bbox
                if bbox is None and ann.polygon:
                    bbox = bbox_from_polygon(ann.polygon)
                    report.warnings.append(
                        f"{im.file_name}: converted polygon-only annotation '{ann.class_name}' to bounding box."
                    )

                if not bbox or len(bbox) != 4:
                    msg = f"{im.file_name}: annotation '{ann.class_name}' lacks bounding box for YOLO Detection."
                    if ctx.strict_types:
                        raise FormatError(msg)
                    report.warnings.append(msg)
                    report.skipped_annotations += 1
                    continue

                x1, y1, x2, y2 = bbox
                xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / float(im.width)))
                yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / float(im.height)))
                bw = max(0.0, min(1.0, (x2 - x1) / float(im.width)))
                bh = max(0.0, min(1.0, (y2 - y1) / float(im.height)))
                if bw <= 0.0 or bh <= 0.0:
                    report.warnings.append(f"{im.file_name}: dropped degenerate normalized box.")
                    report.skipped_annotations += 1
                    continue

                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                report.exported_annotations += 1
                class_counts[ann.class_name] += 1

            lbl_path = lbl_dir / f"{dst_img.stem}.txt"
            atomic_write_text(lbl_path, "\n".join(lines) + ("\n" if lines else ""))
            report.exported_images += 1

        # Write classes.txt and data.yaml
        classes_txt = ctx.output_dir / "classes.txt"
        atomic_write_text(
            classes_txt,
            "\n".join(export_names[i] for i in sorted(export_names)) + ("\n" if export_names else ""),
        )
        data_yaml = ctx.output_dir / "data.yaml"
        yaml_payload = {
            "path": str(ctx.output_dir.resolve()),
            "train": "images/train",
            "val": "images/val" if "val" in seen_splits else "images/train",
        }
        if "test" in seen_splits:
            yaml_payload["test"] = "images/test"
        yaml_payload["nc"] = len(export_names)
        yaml_payload["names"] = {i: export_names[i] for i in sorted(export_names)}
        atomic_write_text(data_yaml, yaml.safe_dump(yaml_payload, sort_keys=False))

        report.split_image_counts = dict(split_counts)
        report.class_counts = dict(class_counts)
        report.generated_files = [str(data_yaml), str(classes_txt)]
        return report


def _unique_stem_name(target_dir: Path, file_name: str, suffix_hint: str, existing=None) -> str:
    p = Path(file_name)
    if existing is None:
        existing = {item.stem.casefold() for item in target_dir.iterdir()}
    if p.stem.casefold() not in existing:
        existing.add(p.stem.casefold())
        return file_name
    stem = f"{p.stem}_{suffix_hint}"
    candidate = stem
    number = 1
    while candidate.casefold() in existing:
        number += 1
        candidate = f"{stem}_{number}"
    existing.add(candidate.casefold())
    return f"{candidate}{p.suffix}"
