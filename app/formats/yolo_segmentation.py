"""YOLO Segmentation format exporter (normalized polygon lines + data.yaml)."""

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
from app.formats.yolo_detection import _unique_stem_name
from app.utils.file_utils import atomic_write_text


class YoloSegmentationFormatAdapter(BaseFormatAdapter):
    """Exports datasets in Ultralytics YOLO Segmentation polygon format + data.yaml."""

    format_name = "yolo_segmentation"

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
                poly = ann.polygon
                if (not poly or not poly[0] or len(poly[0]) < 3) and ctx.allow_box_to_poly_fallback and ann.bbox:
                    x1, y1, x2, y2 = ann.bbox
                    poly = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
                    report.warnings.append(
                        f"{im.file_name}: box-only annotation '{ann.class_name}' converted to 4-point polygon."
                    )

                if not poly or not poly[0] or len(poly[0]) < 3:
                    msg = f"{im.file_name}: annotation '{ann.class_name}' has no polygon for YOLO Segmentation."
                    if ctx.strict_types:
                        raise FormatError(msg)
                    report.warnings.append(msg)
                    report.skipped_annotations += 1
                    continue

                for ring in poly:
                    if len(ring) < 3:
                        continue
                    norm_coords: list[str] = []
                    for pt in ring:
                        nx = max(0.0, min(1.0, float(pt[0]) / float(im.width)))
                        ny = max(0.0, min(1.0, float(pt[1]) / float(im.height)))
                        norm_coords.append(f"{nx:.6f} {ny:.6f}")
                    lines.append(f"{cls_id} " + " ".join(norm_coords))
                    report.exported_annotations += 1
                    class_counts[ann.class_name] += 1

            lbl_path = lbl_dir / f"{dst_img.stem}.txt"
            atomic_write_text(lbl_path, "\n".join(lines) + ("\n" if lines else ""))
            report.exported_images += 1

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
