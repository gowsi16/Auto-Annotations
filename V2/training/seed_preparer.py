"""Immutable, leakage-checked seed and Round 2 dataset preparation for V2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from config.settings import V2Config
from core.database import V2Database
from core.exceptions import ValidationError
from core.geometry import validate_geometry
from core.image_io import atomic_write_json, compute_sha256, probe_image
from core.project_service import ProjectService
from core.types import AnnotationRecord, ImageRecord, ReviewStatus, TaskType, new_uuid
from dataset.grouping import compute_image_groups
from dataset.importer import DatasetManager
from export.yolo_exporter import TRUSTED_REVIEW_STATUSES, write_yolo_split_dataset


@dataclass(slots=True)
class PreparedDatasetVersion:
    round_number: int
    version_dir: str
    data_yaml: str
    manifest_path: str
    validation_digest: str
    train_images: int
    val_images: int
    total_annotations: int
    dropped_images: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_annotations_by_image(db: V2Database, image_ids: list[str]) -> dict[str, list[AnnotationRecord]]:
    if not image_ids:
        return {}
    placeholders = ",".join("?" for _ in image_ids)
    rows = db.query_all(
        f"SELECT * FROM annotations WHERE image_id IN ({placeholders}) AND is_deleted = 0 ORDER BY created_at ASC",
        tuple(image_ids),
    )
    grouped: dict[str, list[AnnotationRecord]] = {i: [] for i in image_ids}
    for r in rows:
        grouped[str(r["image_id"])].append(
            AnnotationRecord(
                id=str(r["id"]),
                image_id=str(r["image_id"]),
                project_id=str(r["project_id"]),
                class_index=int(r["class_index"]),
                class_name=str(r["class_name"]),
                task_type=str(r["task_type"]),
                confidence=float(r["confidence"]),
                bbox=json.loads(r["bbox_json"]) if r["bbox_json"] else None,
                polygon=json.loads(r["polygon_json"]) if r["polygon_json"] else None,
                mask_path=str(r["mask_path"]),
                review_status=str(r["review_status"]),
                confidence_category=str(r["confidence_category"]),
                review_priority=float(r["review_priority"]),
                source=str(r["source"]),
                model_name=str(r["model_name"]),
                model_version=str(r["model_version"]),
                raw_yolo_id=str(r["raw_yolo_id"]),
                sam_proposal_id=str(r["sam_proposal_id"]),
                is_ground_truth=bool(r["is_ground_truth"]),
                is_deleted=False,
                metadata=json.loads(str(r["metadata_json"] or "{}")),
                created_at=str(r["created_at"]),
                updated_at=str(r["updated_at"]),
            )
        )
    return grouped


def compute_validation_digest(dataset_root: Path) -> str:
    """Compute SHA-256 digest of all validation images and labels to detect any drift."""
    h = hashlib.sha256()
    for sub in ("images/val", "labels/val"):
        folder = dataset_root / sub
        if not folder.is_dir():
            continue
        for f in sorted(folder.iterdir()):
            if f.is_file():
                h.update(f"{sub}/{f.name}:{compute_sha256(f)}\n".encode("utf-8"))
    return h.hexdigest()


def assign_leakage_free_splits(
    images: list[ImageRecord],
    *,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, str]:
    """Assign train/val splits strictly at group granularity to prevent duplicate/near-dup leakage."""
    groups = compute_image_groups(images)
    by_id = {im.id: im for im in images}

    # Respect existing non-conflicting split assignments first, otherwise resolve by group
    split_map: dict[str, str] = {}
    unassigned_groups: list[list[str]] = []
    val_count = 0

    for grp in groups:
        existing_splits = {by_id[i].split for i in grp if by_id[i].split in {"train", "val"}}
        if len(existing_splits) == 1:
            chosen = next(iter(existing_splits))
            for i in grp:
                split_map[i] = chosen
            if chosen == "val":
                val_count += len(grp)
        else:
            unassigned_groups.append(grp)

    rng = random.Random(seed)
    rng.shuffle(unassigned_groups)

    target_val = max(1, int(round(len(images) * val_ratio))) if len(images) >= 2 else 0
    for idx, grp in enumerate(unassigned_groups):
        if len(unassigned_groups) >= 2 and idx == len(unassigned_groups) - 1 and val_count == len(images) - len(grp):
            chosen = "train"
        elif val_count < target_val and (len(split_map) + len(grp) < len(images) or len(unassigned_groups) >= 2):
            chosen = "val"
            val_count += len(grp)
        else:
            chosen = "train"
        for i in grp:
            split_map[i] = chosen

    # Ensure at least 1 train and 1 val when >= 2 groups exist
    if len(groups) >= 2:
        train_ids = [i for i, s in split_map.items() if s == "train"]
        val_ids = [i for i, s in split_map.items() if s == "val"]
        if not val_ids:
            for i in groups[-1]:
                split_map[i] = "val"
        elif not train_ids:
            for i in groups[0]:
                split_map[i] = "train"
    return split_map


class SeedDatasetPreparer:
    """Prepares immutable, leakage-free seed (Round 1) and active-learning (Round 2+) datasets."""

    def __init__(self, db: V2Database, config: V2Config) -> None:
        self.db = db
        self.config = config
        self.datasets = DatasetManager(db, config)
        self.projects = ProjectService(db)

    def prepare_round_dataset(
        self,
        *,
        project_id: str,
        dataset_ids: list[str],
        round_number: int = 1,
        task_type: str = TaskType.SEGMENTATION.value,
        val_ratio: float = 0.2,
        seed: int = 42,
        previous_version_dir: Path | None = None,
    ) -> PreparedDatasetVersion:
        """Build an immutable dataset directory for Round 1 or Round 2+ without train/val leakage."""
        class_map, _ = self.projects.class_index_map(project_id)
        if not class_map:
            raise ValidationError("Project must have at least one active class before dataset preparation.")
        if not 0.0 < val_ratio < 1.0:
            raise ValidationError("Validation ratio must be strictly between 0 and 1.")

        all_images: list[ImageRecord] = []
        for ds_id in dataset_ids:
            all_images.extend(self.datasets.list_images(ds_id, include_corrupt=False))

        anns_by_img = load_annotations_by_image(self.db, [im.id for im in all_images])
        by_id = {im.id: im for im in all_images}
        dropped: dict[str, str] = {}
        selected_splits: dict[str, str] = {}
        seen_hashes: set[str] = set()
        val_groups: set[str] = set()

        # Freeze Round 1 validation set and existing train members for Round 2+
        if previous_version_dir is not None:
            prev_dir = Path(previous_version_dir)
            manifest_file = prev_dir / "manifest.json"
            if not manifest_file.is_file():
                raise ValidationError(f"Previous round manifest not found: {manifest_file}")
            prev_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if prev_manifest.get("class_map") != class_map or prev_manifest.get("task_type") != task_type:
                raise ValidationError("Class map or task type changed since previous round.")
            actual_digest = compute_validation_digest(prev_dir)
            if actual_digest != prev_manifest.get("validation_digest"):
                raise ValidationError("Frozen validation dataset changed after previous round.")
            for m in prev_manifest.get("members", []):
                mid = str(m["image_id"])
                if mid in by_id:
                    selected_splits[mid] = str(m["split"])
                    if m.get("sha256"):
                        seen_hashes.add(str(m["sha256"]))
                    if m["split"] == "val":
                        val_groups.add(str(m.get("group_id") or by_id[mid].group_id))

        candidate_images: list[ImageRecord] = []
        trusted_anns: dict[str, list[AnnotationRecord]] = {}

        for im in all_images:
            probe = probe_image(Path(im.file_path))
            if not probe.is_valid:
                dropped[im.id] = f"Unreadable image: {probe.error}"
                continue

            raw_anns = anns_by_img.get(im.id, [])
            trusted = [a for a in raw_anns if a.review_status in TRUSTED_REVIEW_STATUSES or a.is_ground_truth]
            has_pending = any(a.review_status == ReviewStatus.PENDING.value and not a.is_ground_truth for a in raw_anns)
            if has_pending:
                dropped[im.id] = "Contains unreviewed pending AI annotations."
                continue

            empty_confirmed = self.db.query_one(
                "SELECT 1 FROM review_decisions WHERE image_id = ? AND decision = 'empty'",
                (im.id,),
            )
            if not trusted and not empty_confirmed:
                dropped[im.id] = "No approved/corrected annotations or confirmed empty decision."
                continue

            for ann in trusted:
                if (
                    task_type == TaskType.SEGMENTATION.value
                    and (not ann.polygon or not ann.polygon[0])
                    and ann.bbox
                    and len(ann.bbox) == 4
                ):
                    x1, y1, x2, y2 = ann.bbox
                    ann.polygon = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
                errs = validate_geometry(
                    ann.bbox, ann.polygon, im.width, im.height,
                    require_polygon=(task_type == TaskType.SEGMENTATION.value),
                )
                if ann.class_name not in class_map or errs:
                    raise ValidationError(f"Invalid trusted label on '{im.file_name}' ({ann.class_name}): {errs}")

            if im.id in selected_splits:
                trusted_anns[im.id] = trusted
                candidate_images.append(im)
                continue

            # Exclude exact duplicate hashes already in dataset to prevent leakage
            if im.sha256 and im.sha256 in seen_hashes:
                dropped[im.id] = "Exact duplicate of an already included image."
                continue
            if previous_version_dir is not None and im.group_id in val_groups:
                dropped[im.id] = "Near-duplicate of frozen validation group (blocked to prevent leakage)."
                continue

            if im.sha256:
                seen_hashes.add(im.sha256)
            trusted_anns[im.id] = trusted
            candidate_images.append(im)

        if not candidate_images:
            raise ValidationError("No eligible approved/corrected images found for dataset preparation.")

        if previous_version_dir is None:
            groups = compute_image_groups(candidate_images)
            if len(groups) < 2:
                raise ValidationError("At least 2 distinct image groups are required to form leakage-free train/val splits.")
            selected_splits = assign_leakage_free_splits(candidate_images, val_ratio=val_ratio, seed=seed)
        else:
            # All newly added human-reviewed images enter TRAIN only; VAL remains frozen from Round 1
            for im in candidate_images:
                if im.id not in selected_splits:
                    selected_splits[im.id] = "train"

        version_dir = self.config.projects_dir / project_id / "datasets" / f"round_{round_number}_{new_uuid()[:8]}"
        export_summary = write_yolo_split_dataset(
            images=candidate_images,
            annotations_by_image=trusted_anns,
            class_map=class_map,
            output_dir=version_dir,
            task_type=task_type,
            split_overrides=selected_splits,
            strict=True,
        )
        val_digest = compute_validation_digest(version_dir)
        manifest = {
            "round_number": round_number,
            "project_id": project_id,
            "task_type": task_type,
            "class_map": class_map,
            "validation_digest": val_digest,
            "seed": seed,
            "val_ratio": val_ratio,
            "members": [
                {
                    "image_id": im.id,
                    "file_name": im.file_name,
                    "split": selected_splits[im.id],
                    "sha256": im.sha256,
                    "dhash": im.dhash,
                    "group_id": im.group_id,
                }
                for im in candidate_images
            ],
            "dropped_images": dropped,
        }
        manifest_path = version_dir / "manifest.json"
        atomic_write_json(manifest_path, manifest)

        return PreparedDatasetVersion(
            round_number=round_number,
            version_dir=str(version_dir),
            data_yaml=export_summary.data_yaml_path,
            manifest_path=str(manifest_path),
            validation_digest=val_digest,
            train_images=export_summary.split_counts.get("train", 0),
            val_images=export_summary.split_counts.get("val", 0),
            total_annotations=export_summary.exported_annotations,
            dropped_images=dropped,
        )
