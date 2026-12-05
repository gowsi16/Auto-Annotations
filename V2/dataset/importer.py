"""Non-destructive dataset import (folder, ZIP, YOLO detection/segmentation) with provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from typing import Any, Callable
import uuid
import yaml

from config.settings import V2Config
from core.database import V2Database
from core.exceptions import DatasetError
from core.geometry import bbox_from_polygon, clip_bbox, clip_polygon
from core.image_io import (
    compute_dhash,
    compute_sha256,
    generate_thumbnail,
    is_supported_image,
    probe_image,
    safe_extract_zip,
)
from core.logging_config import get_logger
from core.project_service import ProjectService
from core.types import (
    AnnotationRecord,
    ConfidenceCategory,
    DatasetRecord,
    DatasetRole,
    DatasetSplit,
    ImageRecord,
    ImageStatus,
    ReviewStatus,
    TaskType,
    new_uuid,
    utc_now_iso,
)
from core.workers import CancellationToken
from dataset.grouping import compute_image_groups, related_stem

logger = get_logger("dataset.importer")


def stable_image_id(dataset_id: str, relative_path: str, sha256: str) -> str:
    """Deterministic UUIDv5 ID tied to dataset, relative path, and content hash."""
    seed = f"v2-image:{dataset_id}:{relative_path.replace(chr(92), '/')}:{sha256 or 'corrupt'}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


@dataclass(slots=True)
class ImportSummary:
    dataset: DatasetRecord
    total_files_found: int
    valid_images: int
    corrupt_images: int
    imported_annotations: int
    label_issues: list[dict[str, Any]] = field(default_factory=list)


class DatasetManager:
    """Imports and queries V2 datasets while strictly preserving original images."""

    def __init__(self, db: V2Database, config: V2Config) -> None:
        self.db = db
        self.config = config
        self.projects = ProjectService(db)

    def get_dataset(self, dataset_id: str) -> DatasetRecord:
        row = self.db.query_one("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
        if row is None:
            raise DatasetError(f"Dataset '{dataset_id}' not found.")
        return self._row_to_dataset(row)

    def list_datasets(self, project_id: str, role: str | None = None) -> list[DatasetRecord]:
        if role:
            rows = self.db.query_all(
                "SELECT * FROM datasets WHERE project_id = ? AND role = ? ORDER BY created_at DESC",
                (project_id, role),
            )
        else:
            rows = self.db.query_all(
                "SELECT * FROM datasets WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            )
        return [self._row_to_dataset(r) for r in rows]

    def list_images(
        self,
        dataset_id: str,
        *,
        status: str | None = None,
        split: str | None = None,
        include_corrupt: bool = True,
    ) -> list[ImageRecord]:
        clauses = ["dataset_id = ?"]
        params: list[Any] = [dataset_id]
        if status:
            clauses.append("annotation_status = ?")
            params.append(status)
        if split:
            clauses.append("split = ?")
            params.append(split)
        if not include_corrupt:
            clauses.append("is_corrupt = 0")
        sql = f"SELECT * FROM images WHERE {' AND '.join(clauses)} ORDER BY relative_path ASC, file_name ASC"
        return [self._row_to_image(r) for r in self.db.query_all(sql, tuple(params))]

    def get_image(self, image_id: str) -> ImageRecord:
        row = self.db.query_one("SELECT * FROM images WHERE id = ?", (image_id,))
        if row is None:
            raise DatasetError(f"Image '{image_id}' not found.")
        return self._row_to_image(row)

    def update_image_split(self, image_id: str, split: str) -> None:
        self.db.execute(
            "UPDATE images SET split = ?, updated_at = ? WHERE id = ?",
            (split, utc_now_iso(), image_id),
        )

    def update_image_status(self, image_id: str, status: str) -> None:
        self.db.execute(
            "UPDATE images SET annotation_status = ?, updated_at = ? WHERE id = ?",
            (status, utc_now_iso(), image_id),
        )

    def import_folder(
        self,
        project_id: str,
        folder_path: Path,
        *,
        dataset_name: str | None = None,
        role: str = DatasetRole.TARGET.value,
        copy_to_workspace: bool = False,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> ImportSummary:
        src = Path(folder_path).expanduser().resolve()
        if not src.exists():
            raise DatasetError(f"Source path does not exist: {src}")
        if (
            (src / "data.yaml").is_file()
            or (src / "dataset.yaml").is_file()
            or (src / "labels").is_dir()
            or (src / "train" / "labels").is_dir()
            or (src / "valid" / "labels").is_dir()
            or (src / "val" / "labels").is_dir()
        ):
            return self.import_yolo_folder(
                project_id,
                src,
                dataset_name=dataset_name,
                role=role,
                copy_to_workspace=copy_to_workspace,
                progress_cb=progress_cb,
                token=token,
            )

        files = [p for p in sorted(src.rglob("*")) if is_supported_image(p)] if src.is_dir() else (
            [src] if is_supported_image(src) else []
        )
        if not files:
            raise DatasetError(f"No supported images found under '{src}'.")

        ds_id = new_uuid()
        now = utc_now_iso()
        ds_name = (dataset_name or src.name or "dataset").strip()
        ds_dir = self.config.datasets_dir / ds_id
        if copy_to_workspace:
            (ds_dir / "originals").mkdir(parents=True, exist_ok=True)

        ds = DatasetRecord(
            id=ds_id,
            project_id=project_id,
            name=ds_name,
            role=role,
            source_path=str(src),
            source_type="folder",
            version=1,
            image_count=0,
            provenance={
                "imported_at": now,
                "source_path": str(src),
                "copy_to_workspace": copy_to_workspace,
                "preserves_originals": True,
            },
            created_at=now,
            updated_at=now,
        )
        self._insert_dataset(ds)

        valid_count = 0
        corrupt_count = 0
        records: list[ImageRecord] = []
        total = len(files)
        for idx, file_path in enumerate(files, 1):
            if token:
                token.check_point()
            rel = str(file_path.relative_to(src)) if src.is_dir() else file_path.name
            stored_path = file_path
            if copy_to_workspace:
                stored_path = ds_dir / "originals" / rel
                stored_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file_path, stored_path)

            rec = self._build_image_record(
                dataset_id=ds_id,
                project_id=project_id,
                file_path=stored_path,
                relative_path=rel,
                original_path=file_path,
                split=self._infer_split_from_rel(rel),
                role=role,
            )
            if rec.is_corrupt:
                corrupt_count += 1
            else:
                valid_count += 1
                thumb_dst = self.config.thumbnails_dir / ds_id / f"{rec.id}.jpg"
                generate_thumbnail(stored_path, thumb_dst, self.config.thumbnail_max_px)
            records.append(rec)
            if progress_cb:
                progress_cb(idx, total, f"Imported {file_path.name}")

        self._assign_group_ids(records)
        self._insert_images(records)
        self._update_dataset_count(ds_id, len(records))
        ds.image_count = len(records)
        return ImportSummary(
            dataset=ds,
            total_files_found=total,
            valid_images=valid_count,
            corrupt_images=corrupt_count,
            imported_annotations=0,
        )

    def import_zip(
        self,
        project_id: str,
        zip_path: Path,
        *,
        dataset_name: str | None = None,
        role: str = DatasetRole.TARGET.value,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> ImportSummary:
        archive = Path(zip_path).expanduser().resolve()
        ds_id = new_uuid()
        extract_dir = self.config.datasets_dir / ds_id / "extracted"
        safe_extract_zip(archive, extract_dir)

        root = self._unwrap_single_root(extract_dir)
        if (
            (root / "data.yaml").is_file()
            or (root / "dataset.yaml").is_file()
            or (root / "labels").is_dir()
            or (root / "train" / "labels").is_dir()
            or (root / "valid" / "labels").is_dir()
            or (root / "val" / "labels").is_dir()
        ):
            summary = self.import_yolo_folder(
                project_id,
                root,
                dataset_name=dataset_name or archive.stem,
                role=role,
                copy_to_workspace=False,
                progress_cb=progress_cb,
                token=token,
                override_source_path=str(archive),
                override_source_type="zip_yolo",
                override_dataset_id=ds_id,
            )
            return summary

        files = [p for p in sorted(root.rglob("*")) if is_supported_image(p)]
        if not files:
            raise DatasetError(f"ZIP archive '{archive.name}' contains no supported images.")

        now = utc_now_iso()
        ds = DatasetRecord(
            id=ds_id,
            project_id=project_id,
            name=(dataset_name or archive.stem).strip(),
            role=role,
            source_path=str(archive),
            source_type="zip",
            version=1,
            image_count=0,
            provenance={"imported_at": now, "archive_path": str(archive), "extracted_dir": str(extract_dir)},
            created_at=now,
            updated_at=now,
        )
        self._insert_dataset(ds)

        valid_count = 0
        corrupt_count = 0
        records: list[ImageRecord] = []
        for idx, file_path in enumerate(files, 1):
            if token:
                token.check_point()
            rel = str(file_path.relative_to(root))
            rec = self._build_image_record(
                dataset_id=ds_id,
                project_id=project_id,
                file_path=file_path,
                relative_path=rel,
                original_path=archive,
                split=self._infer_split_from_rel(rel),
                role=role,
            )
            if rec.is_corrupt:
                corrupt_count += 1
            else:
                valid_count += 1
                generate_thumbnail(file_path, self.config.thumbnails_dir / ds_id / f"{rec.id}.jpg", self.config.thumbnail_max_px)
            records.append(rec)
            if progress_cb:
                progress_cb(idx, len(files), f"Imported {file_path.name}")

        self._assign_group_ids(records)
        self._insert_images(records)
        self._update_dataset_count(ds_id, len(records))
        ds.image_count = len(records)
        return ImportSummary(
            dataset=ds,
            total_files_found=len(files),
            valid_images=valid_count,
            corrupt_images=corrupt_count,
            imported_annotations=0,
        )

    def import_yolo_folder(
        self,
        project_id: str,
        yolo_root: Path,
        *,
        dataset_name: str | None = None,
        role: str = DatasetRole.REFERENCE.value,
        copy_to_workspace: bool = False,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
        override_source_path: str | None = None,
        override_source_type: str = "yolo_folder",
        override_dataset_id: str | None = None,
    ) -> ImportSummary:
        root = Path(yolo_root).expanduser().resolve()
        class_names = self._read_yolo_class_names(root)
        if class_names:
            self.projects.ensure_classes(project_id, class_names)
        project_classes = self.projects.list_classes(project_id, active_only=True)
        class_by_idx = {c.class_index: c for c in project_classes}
        if class_names:
            name_lookup = {c.name.lower(): c for c in project_classes}
            mapped_idx = {i: name_lookup[n.lower()] for i, n in enumerate(class_names) if n.lower() in name_lookup}
        else:
            mapped_idx = class_by_idx

        images_root = root / "images" if (root / "images").is_dir() else root
        image_files = [p for p in sorted(images_root.rglob("*")) if is_supported_image(p)]
        if not image_files:
            raise DatasetError(f"No images found inside YOLO dataset '{root}'.")

        ds_id = override_dataset_id or new_uuid()
        now = utc_now_iso()
        ds_dir = self.config.datasets_dir / ds_id
        ds = DatasetRecord(
            id=ds_id,
            project_id=project_id,
            name=(dataset_name or root.name).strip(),
            role=role,
            source_path=override_source_path or str(root),
            source_type=override_source_type,
            version=1,
            image_count=0,
            provenance={"imported_at": now, "source_root": str(root), "class_names": class_names},
            created_at=now,
            updated_at=now,
        )
        self._insert_dataset(ds)

        records: list[ImageRecord] = []
        annotations: list[AnnotationRecord] = []
        empty_confirmed_ids: list[str] = []
        label_issues: list[dict[str, Any]] = []
        valid_count = 0
        corrupt_count = 0
        is_ref = role == DatasetRole.REFERENCE.value

        for idx, img_path in enumerate(image_files, 1):
            if token:
                token.check_point()
            rel = str(img_path.relative_to(images_root))
            stored_path = img_path
            if copy_to_workspace:
                stored_path = ds_dir / "originals" / rel
                stored_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, stored_path)

            split = self._infer_split_from_rel(rel)
            rec = self._build_image_record(
                dataset_id=ds_id,
                project_id=project_id,
                file_path=stored_path,
                relative_path=rel,
                original_path=img_path,
                split=split,
                role=role,
            )
            lbl_path = self._resolve_label_path(root, images_root, img_path)
            if rec.is_corrupt:
                corrupt_count += 1
                records.append(rec)
                continue

            valid_count += 1
            generate_thumbnail(stored_path, self.config.thumbnails_dir / ds_id / f"{rec.id}.jpg", self.config.thumbnail_max_px)

            if lbl_path is None or not lbl_path.is_file():
                rec.provenance["label_issue"] = "missing_label"
                label_issues.append({"file_name": rec.file_name, "issue": "missing_label"})
            else:
                parsed, file_errors = self._parse_yolo_label_file(
                    lbl_path=lbl_path,
                    image_rec=rec,
                    mapped_idx=mapped_idx,
                    is_reference=is_ref,
                )
                if file_errors:
                    rec.provenance["label_issue"] = "invalid_label"
                    rec.provenance["label_errors"] = file_errors
                    label_issues.append({"file_name": rec.file_name, "issue": "invalid_label", "errors": file_errors})
                elif not parsed:
                    if is_ref:
                        rec.annotation_status = ImageStatus.APPROVED.value
                        rec.provenance["confirmed_empty"] = True
                        empty_confirmed_ids.append(rec.id)
                    else:
                        rec.provenance["label_issue"] = "empty_label"
                        label_issues.append({"file_name": rec.file_name, "issue": "empty_label"})
                else:
                    rec.annotation_status = ImageStatus.APPROVED.value if is_ref else ImageStatus.PRE_ANNOTATED.value
                    annotations.extend(parsed)
            records.append(rec)
            if progress_cb:
                progress_cb(idx, len(image_files), f"Imported {img_path.name}")

        self._assign_group_ids(records)
        self._insert_images(records)
        self._insert_annotations(annotations)
        if empty_confirmed_ids:
            with self.db.transaction() as conn:
                conn.executemany(
                    "INSERT INTO review_decisions (id, image_id, project_id, decision, actor, notes, created_at) VALUES (?, ?, ?, 'empty', 'imported_yolo', 'Empty reference label file', ?)",
                    [(new_uuid(), img_id, project_id, now) for img_id in empty_confirmed_ids],
                )
        self._update_dataset_count(ds_id, len(records))
        ds.image_count = len(records)
        return ImportSummary(
            dataset=ds,
            total_files_found=len(image_files),
            valid_images=valid_count,
            corrupt_images=corrupt_count,
            imported_annotations=len(annotations),
            label_issues=label_issues,
        )

    def _build_image_record(
        self,
        *,
        dataset_id: str,
        project_id: str,
        file_path: Path,
        relative_path: str,
        original_path: Path,
        split: str,
        role: str,
    ) -> ImageRecord:
        probe = probe_image(file_path)
        sha = compute_sha256(file_path) if file_path.is_file() else ""
        dhash = compute_dhash(file_path) if probe.is_valid else ""
        img_id = stable_image_id(dataset_id, relative_path, sha)
        now = utc_now_iso()
        return ImageRecord(
            id=img_id,
            dataset_id=dataset_id,
            project_id=project_id,
            file_name=file_path.name,
            file_path=str(file_path.resolve()),
            relative_path=relative_path.replace("\\", "/"),
            width=probe.width,
            height=probe.height,
            channels=probe.channels,
            sha256=sha,
            dhash=dhash,
            split=split,
            annotation_status=ImageStatus.UNANNOTATED.value,
            is_corrupt=not probe.is_valid,
            error_message=probe.error,
            group_id=related_stem(file_path.name),
            provenance={"original_path": str(original_path), "role": role, "imported_at": now},
            created_at=now,
            updated_at=now,
        )

    def _assign_group_ids(self, records: list[ImageRecord]) -> None:
        valid = [r for r in records if not r.is_corrupt]
        groups = compute_image_groups(valid)
        by_id = {r.id: r for r in valid}
        for grp in groups:
            canonical = sorted(grp)[0][:12]
            for img_id in grp:
                by_id[img_id].group_id = f"grp_{canonical}"

    def _read_yolo_class_names(self, root: Path) -> list[str]:
        for name in ("data.yaml", "dataset.yaml"):
            yml = root / name
            if yml.is_file():
                data = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
                names = data.get("names")
                if isinstance(names, list):
                    return [str(n) for n in names]
                if isinstance(names, dict):
                    return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        classes_txt = root / "classes.txt"
        if classes_txt.is_file():
            return [line.strip() for line in classes_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        return []

    def _resolve_label_path(self, root: Path, images_root: Path, img_path: Path) -> Path | None:
        rel = img_path.relative_to(images_root)
        candidates = [
            root / "labels" / rel.with_suffix(".txt"),
            img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
            img_path.with_suffix(".txt"),
        ]
        # Handle <split>/images/<subdir>/<img>.jpg -> <split>/labels/<subdir>/<img>.txt
        if "images" in rel.parts:
            idx = rel.parts.index("images")
            swapped = Path(*rel.parts[:idx], "labels", *rel.parts[idx + 1 :]).with_suffix(".txt")
            candidates.insert(0, images_root / swapped)
        if rel.parts and rel.parts[0].lower() in {"train", "val", "valid", "test"} and (root / "labels").is_dir():
            candidates.insert(0, root / "labels" / Path(*rel.parts).with_suffix(".txt"))
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def _parse_yolo_label_file(
        self,
        *,
        lbl_path: Path,
        image_rec: ImageRecord,
        mapped_idx: dict[int, Any],
        is_reference: bool,
    ) -> tuple[list[AnnotationRecord], list[str]]:
        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return [], []
        out: list[AnnotationRecord] = []
        errors: list[str] = []
        w, h = float(image_rec.width), float(image_rec.height)
        now = utc_now_iso()
        for ln_no, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) < 5:
                errors.append(f"Line {ln_no}: expected >= 5 tokens, got {len(parts)}")
                continue
            try:
                raw_cls = int(float(parts[0]))
                vals = [float(v) for v in parts[1:]]
            except ValueError:
                errors.append(f"Line {ln_no}: non-numeric values")
                continue

            cls_def = mapped_idx.get(raw_cls)
            if cls_def is None:
                errors.append(f"Line {ln_no}: unknown class ID {raw_cls}")
                continue
            if any(v < -1e-4 or v > 1.0001 for v in vals):
                errors.append(f"Line {ln_no}: normalized coordinates out of [0, 1] range")
                continue

            bbox: list[float] | None = None
            polygon: list[list[list[float]]] | None = None
            task_type = TaskType.DETECTION.value
            if len(vals) == 4:
                xc, yc, bw, bh = vals
                if bw <= 0 or bh <= 0:
                    errors.append(f"Line {ln_no}: non-positive box size")
                    continue
                bbox = clip_bbox([(xc - bw / 2.0) * w, (yc - bh / 2.0) * h, (xc + bw / 2.0) * w, (yc + bh / 2.0) * h], image_rec.width, image_rec.height)
            elif len(vals) >= 6 and len(vals) % 2 == 0:
                ring = [[vals[i] * w, vals[i + 1] * h] for i in range(0, len(vals), 2)]
                polygon = clip_polygon([ring], image_rec.width, image_rec.height)
                if polygon is None:
                    errors.append(f"Line {ln_no}: degenerate polygon")
                    continue
                bbox = bbox_from_polygon(polygon)
                task_type = TaskType.SEGMENTATION.value
            else:
                errors.append(f"Line {ln_no}: invalid coordinate count ({len(vals)})")
                continue

            if bbox is None and polygon is None:
                errors.append(f"Line {ln_no}: clipped geometry is empty")
                continue

            out.append(
                AnnotationRecord(
                    id=new_uuid(),
                    image_id=image_rec.id,
                    project_id=image_rec.project_id,
                    class_index=cls_def.class_index,
                    class_name=cls_def.name,
                    task_type=task_type,
                    confidence=1.0,
                    bbox=bbox,
                    polygon=polygon,
                    review_status=ReviewStatus.APPROVED.value if is_reference else ReviewStatus.PENDING.value,
                    confidence_category=ConfidenceCategory.HIGH.value,
                    review_priority=0.0 if is_reference else 0.3,
                    source="imported_yolo",
                    is_ground_truth=is_reference,
                    created_at=now,
                    updated_at=now,
                )
            )
        return out, errors

    def _infer_split_from_rel(self, rel: str) -> str:
        parts = [p.lower() for p in Path(rel).parts]
        if "train" in parts:
            return DatasetSplit.TRAIN.value
        if "val" in parts or "valid" in parts:
            return DatasetSplit.VAL.value
        if "test" in parts:
            return DatasetSplit.TEST.value
        return DatasetSplit.UNASSIGNED.value

    def _unwrap_single_root(self, extract_dir: Path) -> Path:
        children = [p for p in extract_dir.iterdir() if not p.name.startswith("__MACOSX")]
        if len(children) == 1 and children[0].is_dir():
            return children[0]
        return extract_dir

    def _insert_dataset(self, ds: DatasetRecord) -> None:
        self.db.execute(
            """
            INSERT INTO datasets (id, project_id, name, role, source_path, source_type, version, image_count, provenance_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ds.id,
                ds.project_id,
                ds.name,
                ds.role,
                ds.source_path,
                ds.source_type,
                ds.version,
                ds.image_count,
                json.dumps(ds.provenance),
                ds.created_at,
                ds.updated_at,
            ),
        )

    def _insert_images(self, records: list[ImageRecord]) -> None:
        if not records:
            return
        with self.db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO images (
                    id, dataset_id, project_id, file_name, file_path, relative_path,
                    width, height, channels, sha256, dhash, split, annotation_status,
                    is_corrupt, error_message, group_id, provenance_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.id, r.dataset_id, r.project_id, r.file_name, r.file_path, r.relative_path,
                        r.width, r.height, r.channels, r.sha256, r.dhash, r.split, r.annotation_status,
                        int(r.is_corrupt), r.error_message, r.group_id, json.dumps(r.provenance), r.created_at, r.updated_at,
                    )
                    for r in records
                ],
            )

    def _insert_annotations(self, records: list[AnnotationRecord]) -> None:
        if not records:
            return
        with self.db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO annotations (
                    id, image_id, project_id, class_index, class_name, task_type, confidence,
                    bbox_json, polygon_json, mask_path, review_status, confidence_category,
                    review_priority, source, model_name, model_version, raw_yolo_id,
                    sam_proposal_id, is_ground_truth, is_deleted, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        a.id, a.image_id, a.project_id, a.class_index, a.class_name, a.task_type, a.confidence,
                        json.dumps(a.bbox) if a.bbox is not None else None,
                        json.dumps(a.polygon) if a.polygon is not None else None,
                        a.mask_path, a.review_status, a.confidence_category, a.review_priority,
                        a.source, a.model_name, a.model_version, a.raw_yolo_id, a.sam_proposal_id,
                        int(a.is_ground_truth), int(a.is_deleted), json.dumps(a.metadata), a.created_at, a.updated_at,
                    )
                    for a in records
                ],
            )

    def _update_dataset_count(self, dataset_id: str, count: int) -> None:
        self.db.execute(
            "UPDATE datasets SET image_count = ?, updated_at = ? WHERE id = ?",
            (count, utc_now_iso(), dataset_id),
        )

    def _row_to_dataset(self, row: Any) -> DatasetRecord:
        return DatasetRecord(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            name=str(row["name"]),
            role=str(row["role"]),
            source_path=str(row["source_path"]),
            source_type=str(row["source_type"]),
            version=int(row["version"]),
            image_count=int(row["image_count"]),
            provenance=json.loads(str(row["provenance_json"] or "{}")),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _row_to_image(self, row: Any) -> ImageRecord:
        return ImageRecord(
            id=str(row["id"]),
            dataset_id=str(row["dataset_id"]),
            project_id=str(row["project_id"]),
            file_name=str(row["file_name"]),
            file_path=str(row["file_path"]),
            relative_path=str(row["relative_path"]),
            width=int(row["width"]),
            height=int(row["height"]),
            channels=int(row["channels"]),
            sha256=str(row["sha256"]),
            dhash=str(row["dhash"]),
            split=str(row["split"]),
            annotation_status=str(row["annotation_status"]),
            is_corrupt=bool(row["is_corrupt"]),
            error_message=str(row["error_message"]),
            group_id=str(row["group_id"]),
            provenance=json.loads(str(row["provenance_json"] or "{}")),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )
