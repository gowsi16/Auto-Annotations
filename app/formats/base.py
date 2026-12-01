"""Base format adapter contract and export data transfer structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.database.models import AnnotationRecord, ClassDefinition, ImageRecord


@dataclass(slots=True)
class ExportContext:
    """Validated bundle passed to format exporters."""

    output_dir: Path
    classes: list[ClassDefinition]
    images: list[ImageRecord]
    annotations_by_image: dict[str, list[AnnotationRecord]]
    project_name: str
    strict_types: bool = False
    allow_box_to_poly_fallback: bool = False


@dataclass(slots=True)
class ExportReport:
    """Structured audit report produced by every format exporter."""

    format_name: str
    output_dir: str
    total_images: int = 0
    exported_images: int = 0
    exported_annotations: int = 0
    skipped_annotations: int = 0
    split_image_counts: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    generated_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_name": self.format_name,
            "output_dir": self.output_dir,
            "total_images": self.total_images,
            "exported_images": self.exported_images,
            "exported_annotations": self.exported_annotations,
            "skipped_annotations": self.skipped_annotations,
            "split_image_counts": self.split_image_counts,
            "class_counts": self.class_counts,
            "warnings": self.warnings,
            "errors": self.errors,
            "generated_files": self.generated_files[:50],
        }


class BaseFormatAdapter(ABC):
    """Independent format adapter interface."""

    format_name: str

    @abstractmethod
    def export_dataset(self, ctx: ExportContext) -> ExportReport:
        """Write dataset artifacts to ctx.output_dir without mutating original images."""


def resolve_split_dir_name(split: str) -> str:
    """Normalize split name for directory layout."""
    s = (split or "train").lower()
    if s in {"train", "val", "test"}:
        return s
    return "train"


def build_class_index_lookup(classes: list[ClassDefinition]) -> tuple[dict[str, int], dict[int, str]]:
    """Build contiguous 0..N-1 class mapping preserving order by class_index."""
    ordered = sorted(classes, key=lambda c: c.class_index)
    name_to_export_idx: dict[str, int] = {}
    export_names: dict[int, str] = {}
    for export_idx, cls_def in enumerate(ordered):
        name_to_export_idx[cls_def.name] = export_idx
        export_names[export_idx] = cls_def.name
    return name_to_export_idx, export_names
