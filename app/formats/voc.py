"""Pascal VOC XML dataset format exporter."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from app.core.exceptions import FormatError
from app.formats.base import (
    BaseFormatAdapter,
    ExportContext,
    ExportReport,
    resolve_split_dir_name,
)
from app.formats.yolo_detection import _unique_stem_name
from app.utils.file_utils import atomic_write_text
from app.utils.geometry import bbox_from_polygon


class PascalVocFormatAdapter(BaseFormatAdapter):
    """Exports Pascal VOC XML files, JPEGImages, and ImageSets/Main split lists."""

    format_name = "pascal_voc_xml"

    def export_dataset(self, ctx: ExportContext) -> ExportReport:
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        jpeg_dir = ctx.output_dir / "JPEGImages"
        ann_dir = ctx.output_dir / "Annotations"
        sets_dir = ctx.output_dir / "ImageSets" / "Main"
        jpeg_dir.mkdir(parents=True, exist_ok=True)
        ann_dir.mkdir(parents=True, exist_ok=True)
        sets_dir.mkdir(parents=True, exist_ok=True)

        report = ExportReport(format_name=self.format_name, output_dir=str(ctx.output_dir), total_images=len(ctx.images))
        split_stems: dict[str, list[str]] = defaultdict(list)
        class_counts: Counter[str] = Counter()
        split_counts: Counter[str] = Counter()

        for im in ctx.images:
            src_img = Path(im.file_path)
            if im.is_corrupt or not src_img.exists() or im.width <= 0 or im.height <= 0:
                report.warnings.append(f"Skipped invalid/missing image: {im.file_name}")
                continue

            out_name = _unique_stem_name(jpeg_dir, src_img.name, im.id[:6])
            dst_img = jpeg_dir / out_name
            shutil.copy2(src_img, dst_img)

            split = resolve_split_dir_name(im.split)
            split_counts[split] += 1
            split_stems[split].append(dst_img.stem)

            root_el = ET.Element("annotation")
            ET.SubElement(root_el, "folder").text = "JPEGImages"
            ET.SubElement(root_el, "filename").text = out_name
            size_el = ET.SubElement(root_el, "size")
            ET.SubElement(size_el, "width").text = str(im.width)
            ET.SubElement(size_el, "height").text = str(im.height)
            ET.SubElement(size_el, "depth").text = str(im.channels or 3)
            ET.SubElement(root_el, "segmented").text = "0"

            for ann in ctx.annotations_by_image.get(im.id, []):
                bbox = ann.bbox
                if ann.polygon:
                    msg = f"{im.file_name}: Pascal VOC XML does not store polygon vertices for '{ann.class_name}'; using bounding box."
                    if ctx.strict_types:
                        raise FormatError(msg)
                    report.warnings.append(msg)
                    if bbox is None:
                        bbox = bbox_from_polygon(ann.polygon)

                if not bbox or len(bbox) != 4:
                    report.skipped_annotations += 1
                    report.warnings.append(f"{im.file_name}: skipped '{ann.class_name}' without bounding box.")
                    continue

                x1, y1, x2, y2 = bbox
                obj_el = ET.SubElement(root_el, "object")
                ET.SubElement(obj_el, "name").text = ann.class_name
                ET.SubElement(obj_el, "pose").text = "Unspecified"
                ET.SubElement(obj_el, "truncated").text = "0"
                ET.SubElement(obj_el, "difficult").text = "0"
                box_el = ET.SubElement(obj_el, "bndbox")
                ET.SubElement(box_el, "xmin").text = str(max(0, int(round(x1))))
                ET.SubElement(box_el, "ymin").text = str(max(0, int(round(y1))))
                ET.SubElement(box_el, "xmax").text = str(min(im.width, int(round(x2))))
                ET.SubElement(box_el, "ymax").text = str(min(im.height, int(round(y2))))

                report.exported_annotations += 1
                class_counts[ann.class_name] += 1

            ET.indent(root_el, space="  ")
            xml_str = ET.tostring(root_el, encoding="unicode")
            xml_path = ann_dir / f"{dst_img.stem}.xml"
            atomic_write_text(xml_path, xml_str + "\n")
            report.exported_images += 1

        for split, stems in split_stems.items():
            split_file = sets_dir / f"{split}.txt"
            atomic_write_text(split_file, "\n".join(stems) + ("\n" if stems else ""))
            report.generated_files.append(str(split_file))

        report.split_image_counts = dict(split_counts)
        report.class_counts = dict(class_counts)
        return report
