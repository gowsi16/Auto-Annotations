"""COCO JSON dataset format exporter."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil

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
from app.utils.geometry import bbox_from_polygon
import yaml


class CocoFormatAdapter(BaseFormatAdapter):
    """Exports split-wise COCO JSON annotations (instances_<split>.json) + images."""

    format_name = "coco_json"

    def export_dataset(self, ctx: ExportContext) -> ExportReport:
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        name_to_idx, export_names = build_class_index_lookup(ctx.classes)
        # COCO category IDs traditionally start at 1
        categories = [{"id": idx + 1, "name": export_names[idx], "supercategory": "object"} for idx in sorted(export_names)]

        report = ExportReport(format_name=self.format_name, output_dir=str(ctx.output_dir), total_images=len(ctx.images))
        by_split: dict[str, list] = defaultdict(list)
        for im in ctx.images:
            by_split[resolve_split_dir_name(im.split)].append(im)

        ann_dir = ctx.output_dir / "annotations"
        ann_dir.mkdir(parents=True, exist_ok=True)
        class_counts: Counter[str] = Counter()
        split_counts: Counter[str] = Counter()

        ann_uid = 1
        img_uid = 1

        for split, split_images in by_split.items():
            img_dir = ctx.output_dir / "images" / split
            img_dir.mkdir(parents=True, exist_ok=True)

            coco_images = []
            coco_annotations = []
            stems = {item.stem.casefold() for item in img_dir.iterdir()}

            for im in split_images:
                src_img = Path(im.file_path)
                if im.is_corrupt or not src_img.exists() or im.width <= 0 or im.height <= 0:
                    report.warnings.append(f"Skipped invalid/missing image: {im.file_name}")
                    continue

                out_name = _unique_stem_name(img_dir, src_img.name, im.id[:6], stems)
                shutil.copy2(src_img, img_dir / out_name)

                cur_img_id = img_uid
                img_uid += 1
                split_counts[split] += 1
                report.exported_images += 1

                coco_images.append(
                    {
                        "id": cur_img_id,
                        "file_name": out_name,
                        "width": im.width,
                        "height": im.height,
                    }
                )

                for ann in ctx.annotations_by_image.get(im.id, []):
                    if ann.class_name not in name_to_idx:
                        msg = f"{im.file_name}: unknown class '{ann.class_name}'"
                        if ctx.strict_types:
                            raise FormatError(msg)
                        report.warnings.append(msg)
                        report.skipped_annotations += 1
                        continue

                    bbox = ann.bbox
                    if bbox is None and ann.polygon:
                        bbox = bbox_from_polygon(ann.polygon)
                    if not bbox or len(bbox) != 4:
                        msg = f"{im.file_name}: annotation '{ann.class_name}' lacks geometry for COCO export."
                        if ctx.strict_types:
                            raise FormatError(msg)
                        report.warnings.append(msg)
                        report.skipped_annotations += 1
                        continue

                    x1, y1, x2, y2 = bbox
                    w = max(0.0, x2 - x1)
                    h = max(0.0, y2 - y1)
                    if w <= 0 or h <= 0:
                        report.skipped_annotations += 1
                        continue

                    seg_lists: list[list[float]] = []
                    if ann.polygon:
                        for ring in ann.polygon:
                            if len(ring) >= 3:
                                flat: list[float] = []
                                for pt in ring:
                                    flat.extend([round(float(pt[0]), 2), round(float(pt[1]), 2)])
                                seg_lists.append(flat)
                    if self.format_name == "coco_segmentation" and not seg_lists:
                        raise FormatError(f"{im.file_name}: annotation {ann.id} has no segmentation polygon.")
                    if self.format_name == "coco_detection":
                        seg_lists = []
                    area = sum(abs(sum(
                        ring[index] * ring[(index + 3) % len(ring)]
                        - ring[(index + 2) % len(ring)] * ring[index + 1]
                        for index in range(0, len(ring), 2)
                    )) / 2 for ring in seg_lists) if seg_lists else w * h

                    coco_annotations.append(
                        {
                            "id": ann_uid,
                            "image_id": cur_img_id,
                            "category_id": name_to_idx[ann.class_name] + 1,
                            "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                            "area": round(area, 2),
                            "segmentation": seg_lists,
                            "iscrowd": 0,
                        }
                    )
                    ann_uid += 1
                    report.exported_annotations += 1
                    class_counts[ann.class_name] += 1

            json_path = ann_dir / f"instances_{split}.json"
            payload = {
                "info": {"description": ctx.project_name, "version": "1.0"},
                "licenses": [],
                "categories": categories,
                "images": coco_images,
                "annotations": coco_annotations,
            }
            atomic_write_text(json_path, json.dumps(payload, indent=2))
            report.generated_files.append(str(json_path))

        report.split_image_counts = dict(split_counts)
        report.class_counts = dict(class_counts)
        classes_path = ctx.output_dir / "classes.txt"
        yaml_path = ctx.output_dir / "data.yaml"
        atomic_write_text(classes_path, "\n".join(export_names.values()) + "\n")
        atomic_write_text(yaml_path, yaml.safe_dump({
            "format": self.format_name, "names": export_names,
            **{split: f"annotations/instances_{split}.json" for split in split_counts},
        }))
        report.generated_files.extend([str(classes_path), str(yaml_path)])
        return report


class CocoDetectionFormatAdapter(CocoFormatAdapter):
    format_name = "coco_detection"


class CocoSegmentationFormatAdapter(CocoFormatAdapter):
    format_name = "coco_segmentation"
