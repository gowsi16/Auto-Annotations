"""Service for Manual Reference Image Selection, Validation, Ground Truth Verification, and Export."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np

from app.core.annotation_types import (
    AnnotationSource,
    DatasetRole,
    ImageStatus,
    ProviderType,
    ReviewStatus,
    TaskType,
    WorkflowMode,
)
from app.core.exceptions import ValidationError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import AnnotationRecord, Dataset, ExportRecord, ImageRecord, ReviewAction
from app.database.repositories import (
    AnnotationRepository,
    ClassRepository,
    DatasetRepository,
    ImageRepository,
    ReviewActionRepository,
)
from app.formats.base import ExportReport
from app.modules.class_manager.service import ClassManager
from app.modules.dataset_manager.service import (
    _find_matching_yolo_label,
    _parse_yolo_classes,
    _parse_yolo_label_lines,
)
from app.modules.export_engine.service import ExportEngine
from app.modules.project_manager.service import ProjectManager
from app.modules.review_engine.service import ReviewEngine, snapshot_annotation
from app.utils.file_utils import compute_sha256, is_supported_image
from app.utils.geometry import bbox_from_polygon, binary_mask_to_polygon, clip_bbox, clip_polygon
from app.utils.image_utils import compute_dhash, load_image_bgr, probe_image

logger = get_logger("modules.reference_engine")


@dataclass(slots=True)
class ReferenceProgress:
    """Live progress metrics for a project/dataset reference annotation set."""

    target_count: int
    selected_count: int
    annotated_count: int
    verified_count: int
    total_dataset_images: int
    remaining_non_reference_count: int
    completion_pct: float
    per_class_counts: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class ReferenceValidationReport:
    """Validation diagnostics for reference images, classes, and geometries."""

    is_valid: bool
    total_reference_images: int
    verified_count: int
    missing_project_classes: bool = False
    no_reference_images: bool = False
    unannotated_images: list[str] = field(default_factory=list)
    missing_class_issues: list[dict[str, Any]] = field(default_factory=list)
    invalid_geometry_issues: list[dict[str, Any]] = field(default_factory=list)
    unverified_images: list[str] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)

    def to_summary_lines(self) -> list[str]:
        lines = [
            f"Reference Validation: {'PASSED' if self.is_valid else 'ISSUES FOUND'}",
            f"Reference Images: {self.total_reference_images} (Verified Ground Truth: {self.verified_count})",
            f"Class Counts: {self.class_counts}",
        ]
        if self.missing_project_classes:
            lines.append("ERROR: Project has no active object classes defined.")
        if self.no_reference_images:
            lines.append("ERROR: No reference images are selected in this dataset.")
        if self.unannotated_images:
            lines.append(f"Unannotated reference images ({len(self.unannotated_images)}): {', '.join(self.unannotated_images[:10])}")
        if self.missing_class_issues:
            lines.append(f"Missing/invalid class references ({len(self.missing_class_issues)}):")
            for iss in self.missing_class_issues[:10]:
                lines.append(f"  - {iss['file_name']}: {iss['error']}")
        if self.invalid_geometry_issues:
            lines.append(f"Invalid geometries ({len(self.invalid_geometry_issues)}):")
            for iss in self.invalid_geometry_issues[:10]:
                lines.append(f"  - {iss['file_name']}: {iss['error']}")
        if self.unverified_images:
            lines.append(f"Not yet marked Verified Ground Truth ({len(self.unverified_images)}): {', '.join(self.unverified_images[:10])}")
        return lines


class ReferenceAnnotationEngine:
    """Manages manual reference image selection, validation, ground truth marking, and workflow configuration."""

    def __init__(
        self,
        db: DatabaseManager,
        project_manager: ProjectManager,
        review_engine: ReviewEngine,
        export_engine: ExportEngine,
    ) -> None:
        self.db = db
        self.project_manager = project_manager
        self.review_engine = review_engine
        self.export_engine = export_engine
        self.dataset_repo = DatasetRepository(db)
        self.image_repo = ImageRepository(db)
        self.ann_repo = AnnotationRepository(db)
        self.cls_repo = ClassRepository(db)
        self.action_repo = ReviewActionRepository(db)

    # ── Configurable Target Count & Workflow Mode ────────────────────────────────
    def get_reference_settings(self, project_id: str) -> dict[str, Any]:
        cfg = self.project_manager.get_project_config(project_id)
        return dict(cfg.reference_settings)

    def update_reference_settings(
        self,
        project_id: str,
        target_reference_count: int | None = None,
        workflow_mode: str | None = None,
        skip_verified_reference_in_auto: bool | None = None,
    ) -> dict[str, Any]:
        cfg = self.project_manager.get_project_config(project_id)
        if target_reference_count is not None:
            if int(target_reference_count) < 1:
                raise ValidationError("Target reference image count must be at least 1.")
            cfg.reference_settings["target_reference_count"] = int(target_reference_count)
        if workflow_mode is not None:
            valid_modes = {m.value for m in WorkflowMode}
            if workflow_mode not in valid_modes:
                raise ValidationError(f"Unsupported workflow mode '{workflow_mode}'.")
            cfg.reference_settings["workflow_mode"] = workflow_mode
        if skip_verified_reference_in_auto is not None:
            cfg.reference_settings["skip_verified_reference_in_auto"] = bool(skip_verified_reference_in_auto)
        self.project_manager.update_project_config(project_id, cfg)
        return dict(cfg.reference_settings)

    # ── Reference Image Selection ────────────────────────────────────────────────
    def set_reference_images(self, image_ids: list[str], is_reference: bool = True) -> None:
        self.image_repo.set_reference_flags(image_ids, is_reference=is_reference)

    def auto_select_reference_images(
        self,
        dataset_id: str,
        count: int,
        strategy: str = "evenly_spaced",
        seed: int = 42,
    ) -> list[ImageRecord]:
        """Select up to `count` valid non-corrupt images as reference images without clearing existing ones."""
        if count < 1:
            raise ValidationError("Reference image count must be at least 1.")

        all_valid = [im for im in self.image_repo.list_by_dataset(dataset_id) if not im.is_corrupt]
        if not all_valid:
            raise ValidationError("No valid images available in dataset.")

        already_ref = [im for im in all_valid if im.is_reference]
        needed = max(0, count - len(already_ref))
        if needed == 0:
            return already_ref

        pool = [im for im in all_valid if not im.is_reference]
        if not pool:
            return already_ref

        chosen: list[ImageRecord]
        if strategy == "random":
            rng = random.Random(seed)
            chosen = rng.sample(pool, min(needed, len(pool)))
        else:
            # Evenly spaced across sequence/directory ordering
            if needed >= len(pool):
                chosen = pool
            else:
                step = len(pool) / float(needed)
                indices = [int(i * step) for i in range(needed)]
                chosen = [pool[idx] for idx in dict.fromkeys(indices)]

        self.image_repo.set_reference_flags([im.id for im in chosen], is_reference=True)
        return self.list_reference_images(dataset_id)

    def list_reference_images(self, dataset_id: str, verified_only: bool = False) -> list[ImageRecord]:
        images = [im for im in self.image_repo.list_by_dataset(dataset_id) if im.is_reference and not im.is_corrupt]
        if verified_only:
            images = [im for im in images if im.is_verified_ground_truth]
        return images

    def list_project_reference_images(
        self,
        project_id: str,
        dataset_id: str | None = None,
        verified_only: bool = False,
    ) -> list[ImageRecord]:
        """Return reference images for `dataset_id` if present, otherwise across the whole project."""
        if dataset_id:
            ds_refs = self.list_reference_images(dataset_id, verified_only=verified_only)
            if ds_refs:
                return ds_refs
        rows = self.db.query_all(
            """
            SELECT * FROM images
            WHERE project_id = ? AND is_reference = 1 AND is_corrupt = 0
            ORDER BY created_at ASC;
            """,
            (project_id,),
        )
        imgs = [ImageRecord.from_row(r) for r in rows]
        if verified_only:
            imgs = [im for im in imgs if im.is_verified_ground_truth]
        return imgs

    def import_annotated_references(
        self,
        project_id: str,
        source_paths: list[Path],
        dataset_id: str | None = None,
        dataset_name: str | None = None,
        class_names_hint: list[str] | None = None,
        mark_verified_gt: bool = True,
    ) -> dict[str, Any]:
        """Import manually annotated reference images (YOLO .txt, JSON, COCO, masks, or annotated pairs).

        Supports uploading batches (e.g. 10-100 images) into an existing or dedicated reference dataset
        and marks valid annotated items `is_reference=True` cleanly without altering original files.
        """
        if not source_paths:
            raise ValidationError("No reference files or directories selected.")

        project = self.project_manager.get_project(project_id)
        cls_mgr = ClassManager(self.db)
        ds_repo = DatasetRepository(self.db)

        # Gather valid original images while skipping companion *_mask / *_annotated overlay files
        discovered_imgs: list[tuple[Path, Path]] = []
        search_roots: list[Path] = []
        coco_candidates: list[Path] = []
        hint_classes = [c.strip() for c in (class_names_hint or []) if c and c.strip()]

        for raw in source_paths:
            p = Path(raw)
            if not p.exists():
                raise ValidationError(f"Reference path does not exist: {p}")
            if p.is_file():
                search_roots.append(p.parent)
                if p.suffix.lower() == ".json":
                    coco_candidates.append(p)
                elif is_supported_image(p) and not (
                    p.stem.lower().endswith("_mask") or p.stem.lower().endswith("_annotated")
                ):
                    discovered_imgs.append((p, p.parent))
            elif p.is_dir():
                search_roots.append(p)
                if not hint_classes:
                    hint_classes = _parse_yolo_classes(p)
                for child in sorted(p.rglob("*")):
                    if child.suffix.lower() == ".json" and child.name.lower() in {
                        "annotations.json",
                        "_annotations.coco.json",
                        "instances.json",
                    }:
                        coco_candidates.append(child)
                    elif is_supported_image(child) and not (
                        child.stem.lower().endswith("_mask") or child.stem.lower().endswith("_annotated")
                    ):
                        discovered_imgs.append((child, p))

        if not discovered_imgs:
            raise ValidationError("No supported original reference images (.jpg, .jpeg, .png, .bmp) found.")

        # Resolve or create target dataset
        if dataset_id:
            ds = ds_repo.get(dataset_id)
            if ds is None:
                raise ValidationError(f"Dataset '{dataset_id}' not found.")
        else:
            ver = ds_repo.next_version(project_id)
            ds = Dataset(
                project_id=project_id,
                name=(dataset_name or f"ReferenceSet_v{ver}").strip(),
                source_path=str(source_paths[0].resolve()),
                source_type="reference_annotated",
                role=DatasetRole.REFERENCE.value,
                version=ver,
            )
            managed = self.project_manager.app_config.datasets_dir / project_id / ds.id
            managed.mkdir(parents=True, exist_ok=True)
            ds.managed_path = str(managed)
            ds_repo.create(ds)

        existing_classes = {c.name.lower(): c for c in self.cls_repo.list_by_project(project_id)}
        for cname in hint_classes:
            if cname.lower() not in existing_classes:
                created = cls_mgr.add_class(project_id, cname)
                existing_classes[cname.lower()] = created
        cls_by_idx = {c.class_index: c for c in self.cls_repo.list_by_project(project_id)}

        # Optional COCO JSON index
        coco_by_fname: dict[str, list[dict[str, Any]]] = {}
        for cj in coco_candidates:
            try:
                payload = json.loads(cj.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and "images" in payload and "annotations" in payload:
                    cat_map = {
                        int(cat["id"]): str(cat["name"])
                        for cat in payload.get("categories", [])
                        if "id" in cat and "name" in cat
                    }
                    img_id_to_name = {
                        int(im["id"]): Path(str(im["file_name"])).name
                        for im in payload.get("images", [])
                        if "id" in im and "file_name" in im
                    }
                    for ann in payload.get("annotations", []):
                        fname = img_id_to_name.get(int(ann.get("image_id", -1)))
                        if not fname:
                            continue
                        cname = cat_map.get(int(ann.get("category_id", 0)), f"class_{ann.get('category_id', 0)}")
                        item_entry: dict[str, Any] = {"class_name": cname}
                        if "bbox" in ann and len(ann["bbox"]) == 4:
                            x, y, bw, bh = [float(v) for v in ann["bbox"]]
                            item_entry["bbox"] = [x, y, x + bw, y + bh]
                        if ann.get("segmentation") and isinstance(ann["segmentation"], list):
                            rings = []
                            for seg in ann["segmentation"]:
                                if isinstance(seg, list) and len(seg) >= 6:
                                    rings.append([[float(seg[i]), float(seg[i + 1])] for i in range(0, len(seg), 2)])
                            if rings:
                                item_entry["polygon"] = rings
                        coco_by_fname.setdefault(fname, []).append(item_entry)
            except Exception as exc:
                logger.warning("Failed parsing COCO reference JSON '%s': %s", cj, exc)

        uploaded_ids: list[str] = []
        imported_anns_count = 0
        issues: list[str] = []

        existing_by_path = {str(Path(im.file_path).resolve()): im for im in self.image_repo.list_by_dataset(ds.id)}

        for img_path, root_dir in discovered_imgs:
            resolved = img_path.resolve()
            probe = probe_image(resolved)
            if not probe.is_valid:
                issues.append(f"{img_path.name}: corrupt image ({probe.error})")
                continue

            rec = existing_by_path.get(str(resolved))
            if rec is None:
                rec = ImageRecord(
                    dataset_id=ds.id,
                    project_id=project_id,
                    file_name=img_path.name,
                    file_path=str(resolved),
                    relative_path=img_path.name,
                    width=probe.width,
                    height=probe.height,
                    channels=probe.channels,
                    sha256=compute_sha256(resolved),
                    dhash=compute_dhash(resolved) or "",
                    is_reference=True,
                    annotation_status=ImageStatus.UNANNOTATED.value,
                )
                self.image_repo.bulk_insert([rec])
                existing_by_path[str(resolved)] = rec
            else:
                self.image_repo.set_reference_flags([rec.id], is_reference=True)

            uploaded_ids.append(rec.id)

            # Collect companion annotation files: YOLO .txt, per-image .json, COCO JSON, or _mask.png
            parsed_anns: list[AnnotationRecord] = []

            # 1) YOLO label .txt
            try:
                rel = resolved.relative_to(root_dir.resolve())
            except ValueError:
                rel = Path(resolved.name)
            yolo_txt = _find_matching_yolo_label(root_dir.resolve(), resolved, rel)
            if yolo_txt is not None and yolo_txt.exists():
                cls_by_idx = {c.class_index: c for c in self.cls_repo.list_by_project(project_id)}
                yolo_recs, errs = _parse_yolo_label_lines(
                    yolo_txt.read_text(encoding="utf-8"),
                    image_id=rec.id,
                    project_id=project_id,
                    width=probe.width,
                    height=probe.height,
                    class_defs=cls_by_idx,
                    class_manager=cls_mgr,
                    review_status=ReviewStatus.VERIFIED_GROUND_TRUTH.value if mark_verified_gt else ReviewStatus.MANUAL.value,
                )
                for a in yolo_recs:
                    a.source = AnnotationSource.HUMAN.value
                    a.provider_type = ProviderType.MANUAL_GT.value if mark_verified_gt else ProviderType.MANUAL.value
                    a.is_ground_truth = mark_verified_gt
                parsed_anns.extend(yolo_recs)
                issues.extend(f"{img_path.name}: {e}" for e in errs)

            # 2) Sidecar single-image JSON (<stem>.json)
            sidecar_json = resolved.with_suffix(".json")
            json_entries: list[dict[str, Any]] = []
            if sidecar_json.exists():
                try:
                    data = json.loads(sidecar_json.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        json_entries = list(data.get("objects") or data.get("annotations") or [])
                    elif isinstance(data, list):
                        json_entries = list(data)
                except Exception as exc:
                    issues.append(f"{img_path.name}: failed reading {sidecar_json.name}: {exc}")
            elif img_path.name in coco_by_fname:
                json_entries = coco_by_fname[img_path.name]

            for entry in json_entries:
                cname = str(entry.get("class_name") or entry.get("label") or "").strip()
                if not cname:
                    continue
                cls_def = existing_classes.get(cname.lower())
                if cls_def is None:
                    cls_def = cls_mgr.add_class(project_id, cname)
                    existing_classes[cname.lower()] = cls_def
                raw_poly = entry.get("polygon")
                poly = clip_polygon(raw_poly, probe.width, probe.height, min_area=4.0) if raw_poly else None
                raw_box = entry.get("bbox")
                box = clip_bbox([float(v) for v in raw_box], probe.width, probe.height) if raw_box and len(raw_box) == 4 else None
                if box is None and poly:
                    box = bbox_from_polygon(poly)
                if box is None and poly is None:
                    continue
                parsed_anns.append(
                    AnnotationRecord(
                        image_id=rec.id,
                        project_id=project_id,
                        class_id=cls_def.id,
                        class_index=cls_def.class_index,
                        class_name=cls_def.name,
                        task_type=TaskType.SEGMENTATION.value if poly else TaskType.DETECTION.value,
                        confidence=None,
                        bbox=box,
                        polygon=poly,
                        model_source="reference_upload",
                        source=AnnotationSource.HUMAN.value,
                        provider_type=ProviderType.MANUAL_GT.value if mark_verified_gt else ProviderType.MANUAL.value,
                        review_status=ReviewStatus.VERIFIED_GROUND_TRUTH.value if mark_verified_gt else ReviewStatus.MANUAL.value,
                        is_ground_truth=mark_verified_gt,
                    )
                )

            # 3) Optional paired segmentation mask PNG (<stem>_mask.png)
            mask_candidate = resolved.with_name(f"{resolved.stem}_mask.png")
            if mask_candidate.exists():
                mbgr = load_image_bgr(mask_candidate)
                if mbgr is not None:
                    gray = cv2.cvtColor(mbgr, cv2.COLOR_BGR2GRAY)
                    poly = binary_mask_to_polygon((gray > 0).astype(np.uint8), simplify_epsilon=1.5)
                    if poly:
                        if parsed_anns and not parsed_anns[0].polygon:
                            parsed_anns[0].polygon = poly
                            parsed_anns[0].task_type = TaskType.SEGMENTATION.value
                            parsed_anns[0].mask_path = str(mask_candidate)
                        elif not parsed_anns:
                            default_cls = next(iter(existing_classes.values()), None) or cls_mgr.add_class(project_id, "object")
                            existing_classes[default_cls.name.lower()] = default_cls
                            parsed_anns.append(
                                AnnotationRecord(
                                    image_id=rec.id,
                                    project_id=project_id,
                                    class_id=default_cls.id,
                                    class_index=default_cls.class_index,
                                    class_name=default_cls.name,
                                    task_type=TaskType.SEGMENTATION.value,
                                    bbox=bbox_from_polygon(poly),
                                    polygon=poly,
                                    mask_path=str(mask_candidate),
                                    model_source="reference_upload",
                                    source=AnnotationSource.HUMAN.value,
                                    provider_type=ProviderType.MANUAL_GT.value if mark_verified_gt else ProviderType.MANUAL.value,
                                    review_status=ReviewStatus.VERIFIED_GROUND_TRUTH.value if mark_verified_gt else ReviewStatus.MANUAL.value,
                                    is_ground_truth=mark_verified_gt,
                                )
                            )

            # 4) Record companion pre-rendered *_annotated.* overlay reference path if provided
            annotated_companion = next(
                (
                    resolved.with_name(f"{resolved.stem}_annotated{ext}")
                    for ext in (".jpg", ".jpeg", ".png", ".bmp")
                    if resolved.with_name(f"{resolved.stem}_annotated{ext}").exists()
                ),
                None,
            )
            if annotated_companion is not None:
                rec.metadata = {**dict(rec.metadata or {}), "annotated_reference_path": str(annotated_companion)}
                self.image_repo.update_metadata(rec.id, rec.metadata)

            if parsed_anns:
                self.ann_repo.bulk_insert(parsed_anns)
                imported_anns_count += len(parsed_anns)
                if mark_verified_gt:
                    self.image_repo.set_verified_ground_truth(rec.id, True, ImageStatus.APPROVED.value)
                else:
                    self.image_repo.update_status(rec.id, ImageStatus.IN_REVIEW.value)

        all_ds_imgs = self.image_repo.list_by_dataset(ds.id)
        ds.image_count = len(all_ds_imgs)
        ds_repo.update(ds)
        return {
            "dataset_id": ds.id,
            "dataset_name": ds.name,
            "uploaded_count": len(uploaded_ids),
            "uploaded_image_ids": uploaded_ids,
            "annotations_imported": imported_anns_count,
            "classes": [c.name for c in self.cls_repo.list_by_project(project_id)],
            "issues": issues,
        }
        return self.image_repo.list_reference_images(dataset_id, verified_only=verified_only)

    def list_non_reference_images(self, dataset_id: str) -> list[ImageRecord]:
        return [im for im in self.image_repo.list_by_dataset(dataset_id) if not im.is_reference]

    # ── Ground Truth Validation & Verification ───────────────────────────────────
    def validate_image_annotations(
        self,
        project_id: str,
        image: ImageRecord,
        task_type: str,
        allow_empty_background: bool = False,
    ) -> tuple[list[str], list[str]]:
        """Return (missing_class_errors, invalid_geometry_errors) for a single reference image."""
        active_classes = {c.name: c for c in self.cls_repo.list_by_project(project_id, active_only=True)}
        missing_cls_errs: list[str] = []
        geom_errs: list[str] = []

        if image.is_corrupt or image.width <= 0 or image.height <= 0:
            geom_errs.append("Image is corrupt or has invalid dimensions.")
            return missing_cls_errs, geom_errs

        # Keep strictly human/manual/verified annotations separate from unreviewed AI pseudo-labels
        anns = [
            a
            for a in self.ann_repo.list_by_image(image.id, include_deleted=False)
            if a.review_status != ReviewStatus.REJECTED.value and a.source != AnnotationSource.AI.value
        ]
        if not anns:
            if not allow_empty_background:
                geom_errs.append("Reference image has no manual annotations.")
            return missing_cls_errs, geom_errs

        for ann in anns:
            if not ann.class_name or ann.class_name not in active_classes:
                missing_cls_errs.append(f"Annotation '{ann.id[:8]}' references missing/inactive class '{ann.class_name}'.")

            if ann.bbox is None or len(ann.bbox) != 4:
                geom_errs.append(f"Annotation '{ann.class_name}' is missing a valid bounding box.")
            else:
                x1, y1, x2, y2 = ann.bbox
                if x2 <= x1 or y2 <= y1 or (x2 - x1) * (y2 - y1) < 4.0:
                    geom_errs.append(f"Degenerate bounding box {ann.bbox} for '{ann.class_name}'.")
                elif x1 < -1.0 or y1 < -1.0 or x2 > image.width + 1.0 or y2 > image.height + 1.0:
                    geom_errs.append(f"Bounding box {ann.bbox} exceeds image dimensions {image.width}x{image.height}.")

            if task_type == TaskType.SEGMENTATION.value or ann.task_type == TaskType.SEGMENTATION.value:
                if not ann.polygon or not ann.polygon[0] or len(ann.polygon[0]) < 3:
                    if task_type == TaskType.SEGMENTATION.value:
                        geom_errs.append(f"Segmentation annotation '{ann.class_name}' requires a polygon (>= 3 vertices).")
                else:
                    for ring in ann.polygon:
                        if len(ring) < 3:
                            geom_errs.append(f"Polygon ring for '{ann.class_name}' has fewer than 3 vertices.")
                            continue
                        arr = np.array(ring, dtype=np.float32)
                        if float(cv2.contourArea(arr)) < 4.0:
                            geom_errs.append(f"Polygon for '{ann.class_name}' has near-zero area.")
                        for px, py in ring:
                            if px < -1.0 or py < -1.0 or px > image.width + 1.0 or py > image.height + 1.0:
                                geom_errs.append(f"Polygon point ({px}, {py}) out of image bounds.")
                                break

        return missing_cls_errs, geom_errs

    def validate_reference_dataset(
        self,
        project_id: str,
        dataset_id: str,
        task_type: str | None = None,
        allow_empty_background: bool = False,
    ) -> ReferenceValidationReport:
        project = self.project_manager.get_project(project_id)
        eff_task = task_type or project.task_type
        active_classes = self.cls_repo.list_by_project(project_id, active_only=True)
        ref_images = self.list_reference_images(dataset_id)

        report = ReferenceValidationReport(
            is_valid=True,
            total_reference_images=len(ref_images),
            verified_count=sum(1 for im in ref_images if im.is_verified_ground_truth),
            missing_project_classes=(len(active_classes) == 0),
            no_reference_images=(len(ref_images) == 0),
        )

        class_counts: Counter[str] = Counter()
        for im in ref_images:
            human_anns = [
                a
                for a in self.ann_repo.list_by_image(im.id, include_deleted=False)
                if a.review_status != ReviewStatus.REJECTED.value and a.source != AnnotationSource.AI.value
            ]
            if not human_anns and not allow_empty_background:
                report.unannotated_images.append(im.file_name)
            for a in human_anns:
                if a.class_name:
                    class_counts[a.class_name] += 1

            cls_errs, geom_errs = self.validate_image_annotations(
                project_id,
                im,
                eff_task,
                allow_empty_background=allow_empty_background,
            )
            for err in cls_errs:
                report.missing_class_issues.append({"file_name": im.file_name, "error": err})
            for err in geom_errs:
                if "no manual annotations" not in err.lower():
                    report.invalid_geometry_issues.append({"file_name": im.file_name, "error": err})

            if not im.is_verified_ground_truth:
                report.unverified_images.append(im.file_name)

        report.class_counts = dict(sorted(class_counts.items()))
        report.is_valid = not (
            report.missing_project_classes
            or report.no_reference_images
            or report.unannotated_images
            or report.missing_class_issues
            or report.invalid_geometry_issues
        )
        return report

    def mark_verified_ground_truth(
        self,
        project_id: str,
        image_id: str,
        task_type: str | None = None,
        allow_empty_background: bool = False,
    ) -> ImageRecord:
        """Validate annotations on a reference image and promote them to Verified Ground Truth."""
        project = self.project_manager.get_project(project_id)
        eff_task = task_type or project.task_type
        image = self.image_repo.get(image_id)
        if image is None:
            raise ValidationError(f"Image '{image_id}' not found.")

        cls_errs, geom_errs = self.validate_image_annotations(
            project_id,
            image,
            eff_task,
            allow_empty_background=allow_empty_background,
        )
        all_errs = cls_errs + geom_errs
        if all_errs:
            raise ValidationError("Cannot mark Verified Ground Truth:\n- " + "\n- ".join(all_errs))

        anns = [
            a
            for a in self.ann_repo.list_by_image(image_id, include_deleted=False)
            if a.review_status != ReviewStatus.REJECTED.value and a.source != AnnotationSource.AI.value
        ]
        for ann in anns:
            prev = snapshot_annotation(ann)
            ann.review_status = ReviewStatus.VERIFIED_GROUND_TRUTH.value
            ann.is_ground_truth = True
            ann.source = AnnotationSource.HUMAN.value
            self.ann_repo.update(ann)
            self.action_repo.record(
                ReviewAction(
                    annotation_id=ann.id,
                    image_id=image_id,
                    project_id=project_id,
                    action_type="verify_ground_truth",
                    previous_state=prev,
                    new_state=snapshot_annotation(ann),
                )
            )

        status_val = ImageStatus.EMPTY.value if (allow_empty_background and not anns) else ImageStatus.APPROVED.value
        self.image_repo.set_verified_ground_truth(image_id, True, status_val)
        logger.info("Marked image '%s' (%d annotations) as Verified Ground Truth", image.file_name, len(anns))
        updated = self.image_repo.get(image_id)
        assert updated is not None
        return updated

    def unverify_ground_truth(self, image_id: str) -> ImageRecord | None:
        image = self.image_repo.get(image_id)
        if image is None:
            return None
        anns = self.ann_repo.list_by_image(image_id, include_deleted=False)
        for ann in anns:
            if ann.review_status == ReviewStatus.VERIFIED_GROUND_TRUTH.value:
                prev = snapshot_annotation(ann)
                ann.review_status = ReviewStatus.MANUAL.value
                self.ann_repo.update(ann)
                self.action_repo.record(
                    ReviewAction(
                        annotation_id=ann.id,
                        image_id=image_id,
                        project_id=image.project_id,
                        action_type="unverify_ground_truth",
                        previous_state=prev,
                        new_state=snapshot_annotation(ann),
                    )
                )
        new_status = ImageStatus.IN_REVIEW.value if anns else ImageStatus.UNANNOTATED.value
        self.image_repo.set_verified_ground_truth(image_id, False, new_status)
        return self.image_repo.get(image_id)

    # ── Progress & Reference Export ──────────────────────────────────────────────
    def get_progress(self, project_id: str, dataset_id: str) -> ReferenceProgress:
        settings = self.get_reference_settings(project_id)
        target_count = max(1, int(settings.get("target_reference_count", 25)))

        all_images = [im for im in self.image_repo.list_by_dataset(dataset_id) if not im.is_corrupt]
        ref_images = [im for im in all_images if im.is_reference]
        verified_count = sum(1 for im in ref_images if im.is_verified_ground_truth)

        annotated_count = 0
        per_class: Counter[str] = Counter()
        for im in ref_images:
            human_anns = [
                a
                for a in self.ann_repo.list_by_image(im.id, include_deleted=False)
                if a.review_status != ReviewStatus.REJECTED.value and a.source != AnnotationSource.AI.value
            ]
            if human_anns:
                annotated_count += 1
            for a in human_anns:
                per_class[a.class_name] += 1

        pct = round(min(100.0, (verified_count / float(target_count)) * 100.0), 1)
        return ReferenceProgress(
            target_count=target_count,
            selected_count=len(ref_images),
            annotated_count=annotated_count,
            verified_count=verified_count,
            total_dataset_images=len(all_images),
            remaining_non_reference_count=len(all_images) - len(ref_images),
            completion_pct=pct,
            per_class_counts=dict(sorted(per_class.items())),
        )

    def export_reference_annotations(
        self,
        project_id: str,
        dataset_id: str,
        format_name: str,
        output_dir: Path | None = None,
        create_zip: bool = False,
        verified_only: bool = True,
        split_ratios: tuple[float, float, float] = (0.8, 0.2, 0.0),
    ) -> tuple[ExportRecord, ExportReport]:
        """Export only reference images and verified ground-truth manual annotations."""
        ref_imgs = self.list_reference_images(dataset_id, verified_only=verified_only)
        if not ref_imgs:
            raise ValidationError(
                "No Verified Ground Truth reference images available to export."
                if verified_only
                else "No reference images selected to export."
            )

        statuses = (
            [ReviewStatus.VERIFIED_GROUND_TRUTH.value]
            if verified_only
            else [ReviewStatus.VERIFIED_GROUND_TRUTH.value, ReviewStatus.MANUAL.value, ReviewStatus.APPROVED.value, ReviewStatus.CORRECTED.value]
        )
        return self.export_engine.export_dataset(
            project_id=project_id,
            dataset_id=dataset_id,
            format_name=format_name,
            output_dir=output_dir,
            trusted_statuses=statuses,
            create_zip=create_zip,
            split_ratios=split_ratios,
            image_ids={im.id for im in ref_imgs},
            only_ground_truth=True,
        )
