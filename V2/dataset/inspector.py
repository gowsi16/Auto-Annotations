"""Dataset quality inspection, duplicate/leakage detection, and report generation."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from core.database import V2Database
from core.geometry import validate_geometry
from core.image_io import atomic_write_json, atomic_write_text, probe_image
from core.types import ImageStatus, ReviewStatus, new_uuid, utc_now_iso
from dataset.grouping import compute_image_groups, connected_components, find_near_duplicate_pairs
from dataset.importer import DatasetManager


@dataclass(slots=True)
class InspectionReport:
    dataset_id: str
    dataset_name: str
    role: str
    total_images: int
    valid_images: int
    corrupt_images: int
    corrupt_files: list[dict[str, str]] = field(default_factory=list)
    exact_duplicate_groups: list[list[str]] = field(default_factory=list)
    near_duplicate_groups: list[list[str]] = field(default_factory=list)
    image_groups: list[list[str]] = field(default_factory=list)
    leakage_groups: list[list[str]] = field(default_factory=list)
    split_counts: dict[str, int] = field(default_factory=dict)
    status_counts: dict[str, int] = field(default_factory=dict)
    class_distribution: dict[str, int] = field(default_factory=dict)
    dimension_summary: dict[str, Any] = field(default_factory=dict)
    missing_label_images: list[str] = field(default_factory=list)
    empty_label_images: list[str] = field(default_factory=list)
    invalid_label_issues: list[dict[str, Any]] = field(default_factory=list)
    total_annotations: int = 0
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DatasetInspector:
    """Inspects images, duplicates, existing annotations, class counts, and split leakage."""

    def __init__(self, db: V2Database, manager: DatasetManager) -> None:
        self.db = db
        self.manager = manager

    def inspect_dataset(self, dataset_id: str, reverify_files: bool = False) -> InspectionReport:
        ds = self.manager.get_dataset(dataset_id)
        images = self.manager.list_images(dataset_id)
        corrupt_files: list[dict[str, str]] = []
        sha_groups: dict[str, list[str]] = defaultdict(list)
        dhash_items: list[tuple[str, str]] = []
        resolutions: Counter[str] = Counter()
        splits: Counter[str] = Counter()
        statuses: Counter[str] = Counter()
        class_counts: Counter[str] = Counter()
        missing_labels: list[str] = []
        empty_labels: list[str] = []
        invalid_labels: list[dict[str, Any]] = []
        widths: list[int] = []
        heights: list[int] = []
        total_anns = 0

        names_by_id = {im.id: im.file_name for im in images}
        splits_by_id = {im.id: im.split for im in images}

        for im in images:
            splits[im.split] += 1
            statuses[im.annotation_status] += 1

            is_corrupt = im.is_corrupt
            err_msg = im.error_message
            if reverify_files and not is_corrupt:
                probe = probe_image(Path(im.file_path))
                if not probe.is_valid:
                    is_corrupt = True
                    err_msg = probe.error or "Unreadable image"

            if is_corrupt:
                corrupt_files.append({"file_name": im.file_name, "file_path": im.file_path, "error": err_msg})
                continue

            widths.append(im.width)
            heights.append(im.height)
            resolutions[f"{im.width}x{im.height}"] += 1
            if im.sha256:
                sha_groups[im.sha256].append(im.file_name)
            if im.dhash:
                dhash_items.append((im.id, im.dhash))

            issue = im.provenance.get("label_issue")
            if issue == "missing_label":
                missing_labels.append(im.file_name)
            elif issue == "empty_label":
                empty_labels.append(im.file_name)
            elif issue == "invalid_label":
                invalid_labels.append({"file_name": im.file_name, "errors": im.provenance.get("label_errors", [])})

            rows = self.db.query_all(
                "SELECT * FROM annotations WHERE image_id = ? AND is_deleted = 0",
                (im.id,),
            )
            if not rows and not issue and ds.source_type in {"yolo_folder", "zip_yolo"} and im.annotation_status == ImageStatus.UNANNOTATED.value:
                missing_labels.append(im.file_name)

            for r in rows:
                if str(r["review_status"]) == ReviewStatus.REJECTED.value:
                    continue
                total_anns += 1
                cname = str(r["class_name"]) or f"class_{r['class_index']}"
                class_counts[cname] += 1
                bbox = json.loads(r["bbox_json"]) if r["bbox_json"] else None
                poly = json.loads(r["polygon_json"]) if r["polygon_json"] else None
                g_errs = validate_geometry(bbox, poly, im.width, im.height)
                if g_errs:
                    invalid_labels.append({"file_name": im.file_name, "annotation_id": str(r["id"]), "errors": g_errs})

        exact_dups = [names for names in sha_groups.values() if len(names) > 1]
        near_pairs = find_near_duplicate_pairs(dhash_items, max_hamming=4)
        near_comp = [
            [names_by_id[i] for i in grp]
            for grp in connected_components((k for k, _ in dhash_items), near_pairs)
            if len(grp) > 1
        ]
        exact_sets = {frozenset(g) for g in exact_dups}
        near_dups = [g for g in near_comp if frozenset(g) not in exact_sets]

        valid_imgs = [im for im in images if not im.is_corrupt]
        all_groups = compute_image_groups(valid_imgs)
        grouped_names = [[names_by_id[i] for i in grp] for grp in all_groups if len(grp) > 1]
        leakage = [
            [names_by_id[i] for i in grp]
            for grp in all_groups
            if len({splits_by_id[i] for i in grp} - {"unassigned"}) > 1
        ]

        return InspectionReport(
            dataset_id=ds.id,
            dataset_name=ds.name,
            role=ds.role,
            total_images=len(images),
            valid_images=len(valid_imgs),
            corrupt_images=len(corrupt_files),
            corrupt_files=corrupt_files,
            exact_duplicate_groups=exact_dups,
            near_duplicate_groups=near_dups,
            image_groups=grouped_names,
            leakage_groups=leakage,
            split_counts=dict(splits),
            status_counts=dict(statuses),
            class_distribution=dict(class_counts),
            dimension_summary={
                "min_width": min(widths) if widths else 0,
                "max_width": max(widths) if widths else 0,
                "min_height": min(heights) if heights else 0,
                "max_height": max(heights) if heights else 0,
                "top_resolutions": dict(resolutions.most_common(10)),
            },
            missing_label_images=missing_labels,
            empty_label_images=empty_labels,
            invalid_label_issues=invalid_labels,
            total_annotations=total_anns,
            provenance=ds.provenance,
        )

    def write_reports(self, report: InspectionReport, out_dir: Path) -> dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"dataset_{report.dataset_id[:8]}_report.json"
        txt_path = out_dir / f"dataset_{report.dataset_id[:8]}_report.txt"
        cls_csv = out_dir / f"dataset_{report.dataset_id[:8]}_classes.csv"
        dup_csv = out_dir / f"dataset_{report.dataset_id[:8]}_duplicates.csv"

        payload = report.to_dict()
        atomic_write_json(json_path, payload)
        summary_lines = [
            f"Dataset: {report.dataset_name} ({report.role})",
            f"Total images: {report.total_images} | Valid: {report.valid_images} | Corrupt: {report.corrupt_images}",
            f"Annotations: {report.total_annotations} | Classes: {report.class_distribution}",
            f"Exact duplicate groups: {len(report.exact_duplicate_groups)} | Near-duplicate groups: {len(report.near_duplicate_groups)}",
            f"Leakage groups: {len(report.leakage_groups)}",
            f"Missing labels: {len(report.missing_label_images)} | Empty labels: {len(report.empty_label_images)} | Invalid labels: {len(report.invalid_label_issues)}",
        ]
        atomic_write_text(txt_path, "\n".join(summary_lines) + "\n")

        with cls_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["class_name", "count"])
            for cname, cnt in sorted(report.class_distribution.items()):
                w.writerow([cname, cnt])

        with dup_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["kind", "files"])
            for kind, grps in (
                ("exact_duplicate", report.exact_duplicate_groups),
                ("near_duplicate", report.near_duplicate_groups),
                ("split_leakage", report.leakage_groups),
            ):
                for grp in grps:
                    w.writerow([kind, json.dumps(grp)])

        ds = self.manager.get_dataset(report.dataset_id)
        self.db.execute(
            "INSERT INTO reports (id, project_id, report_type, file_path, summary_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (new_uuid(), ds.project_id, "dataset_inspection", str(json_path), json.dumps(payload), utc_now_iso()),
        )
        return {"json": json_path, "txt": txt_path, "classes_csv": cls_csv, "duplicates_csv": dup_csv}
