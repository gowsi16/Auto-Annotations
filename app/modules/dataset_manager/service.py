"""Non-destructive dataset import, YOLO ingestion, video frame extraction, and versioning."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable
import yaml

from app.core.annotation_types import (
    AnnotationSource,
    DatasetRole,
    DatasetSplit,
    ImageStatus,
    ProviderType,
    ReviewStatus,
    TaskType,
    new_uuid,
)
from app.core.config import AppConfig
from app.core.exceptions import DatasetError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import AnnotationRecord, Dataset, ImageRecord
from app.database.repositories import AnnotationRepository, DatasetRepository, ImageRepository, ProjectRepository
from app.modules.class_manager.service import ClassManager
from app.utils.file_utils import (
    compute_sha256,
    copy_file_preserving_name,
    is_supported_image,
    is_supported_video,
    safe_extract_zip,
)
from app.utils.image_utils import compute_dhash, generate_thumbnail, probe_image
from app.workers.base_worker import CancellationToken

logger = get_logger("modules.dataset_manager")


@dataclass(slots=True)
class ImportSummary:
    """Summary returned after importing a dataset."""

    dataset: Dataset
    total_files_found: int
    valid_images: int
    corrupt_images: int
    imported_annotations: int
    label_issues: list[dict[str, str]] = field(default_factory=list)


class DatasetManager:
    """Handles non-destructive import of images, ZIPs, existing YOLO datasets, and video frames."""

    def __init__(self, db: DatabaseManager, app_config: AppConfig) -> None:
        self.db = db
        self.app_config = app_config
        self.dataset_repo = DatasetRepository(db)
        self.image_repo = ImageRepository(db)
        self.annotation_repo = AnnotationRepository(db)
        self.project_repo = ProjectRepository(db)
        self.class_manager = ClassManager(db)

    def list_datasets(self, project_id: str, role: str | None = None) -> list[Dataset]:
        return self.dataset_repo.list_by_project(project_id, role=role)

    def dataset_role_metrics(self, dataset_id: str) -> dict[str, Any]:
        """Return clean counts & validation summary for Reference vs Target dataset cards."""
        ds = self.get_dataset(dataset_id)
        imgs = self.image_repo.list_by_dataset(dataset_id)
        ann_count = self.dataset_repo.annotation_count(dataset_id)
        cls_count = self.dataset_repo.class_count(dataset_id)
        corrupt = sum(1 for im in imgs if im.is_corrupt)
        unannotated = sum(1 for im in imgs if not im.is_corrupt and im.annotation_status == ImageStatus.UNANNOTATED.value)
        verified_gt = sum(1 for im in imgs if im.is_verified_ground_truth)
        return {
            "dataset": ds,
            "name": ds.name,
            "role": ds.role,
            "image_count": len(imgs),
            "annotation_count": ann_count,
            "class_count": cls_count,
            "corrupt_count": corrupt,
            "unannotated_count": unannotated,
            "verified_gt_count": verified_gt,
            "source_path": ds.source_path,
            "is_valid": (len(imgs) > 0 and corrupt < len(imgs) and (ds.role != DatasetRole.REFERENCE.value or ann_count > 0)),
        }

    def get_dataset(self, dataset_id: str) -> Dataset:
        ds = self.dataset_repo.get(dataset_id)
        if ds is None:
            raise DatasetError(f"Dataset '{dataset_id}' not found.")
        return ds

    def list_images(
        self,
        dataset_id: str,
        status: str | None = None,
        split: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ImageRecord]:
        return self.image_repo.list_by_dataset(
            dataset_id,
            status=status,
            split=split,
            limit=limit,
            offset=offset,
        )

    def import_images(
        self,
        project_id: str,
        source_paths: list[Path],
        dataset_name: str | None = None,
        copy_to_workspace: bool = False,
        compute_hashes: bool = True,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
        role: str = DatasetRole.TARGET.value,
    ) -> ImportSummary:
        """Import individual image files or directory trees non-destructively."""
        if not source_paths:
            raise DatasetError("No source files or directories provided.")

        discovered: list[tuple[Path, Path]] = []
        unsupported: list[str] = []
        base_label = source_paths[0].stem or source_paths[0].name
        for src in source_paths:
            src_path = Path(src)
            if not src_path.exists():
                raise DatasetError(f"Source path does not exist: {src_path}")
            if src_path.is_file():
                if is_supported_image(src_path):
                    discovered.append((src_path, Path(src_path.name)))
            elif src_path.is_dir():
                for child in sorted(src_path.rglob("*")):
                    if is_supported_image(child):
                        discovered.append((child, child.relative_to(src_path)))
                    elif child.is_file():
                        unsupported.append(child.relative_to(src_path).as_posix())

        if not discovered:
            raise DatasetError("No supported image files (.jpg, .jpeg, .png, .bmp) found.")

        version = self.dataset_repo.next_version(project_id)
        ds = Dataset(
            project_id=project_id,
            name=(dataset_name or f"{base_label}_v{version}").strip(),
            source_path=str(source_paths[0].resolve()),
            source_type="images",
            role=role,
            version=version,
        )
        managed_root = self.app_config.datasets_dir / project_id / ds.id
        managed_root.mkdir(parents=True, exist_ok=True)
        ds.managed_path = str(managed_root)
        self.dataset_repo.create(ds)

        image_records: list[ImageRecord] = []
        valid_count = 0
        corrupt_count = 0
        total = len(discovered)

        for idx, (src_file, rel_path) in enumerate(discovered, start=1):
            if token is not None:
                token.check_point()

            stored_path = (
                copy_file_preserving_name(src_file, managed_root / "images", rel_path)
                if copy_to_workspace
                else src_file.resolve()
            )
            probe = probe_image(stored_path)
            sha = compute_sha256(stored_path) if (compute_hashes and stored_path.exists()) else ""
            dhash = compute_dhash(stored_path) if (compute_hashes and probe.is_valid) else ""
            split = _infer_split_from_path(rel_path)

            if probe.is_valid:
                valid_count += 1
            else:
                corrupt_count += 1

            rec = ImageRecord(
                dataset_id=ds.id,
                project_id=project_id,
                file_name=src_file.name,
                file_path=str(stored_path),
                relative_path=str(rel_path).replace("\\", "/"),
                width=probe.width,
                height=probe.height,
                channels=probe.channels,
                sha256=sha,
                dhash=dhash or "",
                split=split,
                is_reference=(role == DatasetRole.REFERENCE.value and probe.is_valid),
                annotation_status=ImageStatus.FAILED.value if not probe.is_valid else ImageStatus.UNANNOTATED.value,
                is_corrupt=not probe.is_valid,
                error_message=probe.error or "",
            )
            image_records.append(rec)

            if progress_cb is not None and (idx % 10 == 0 or idx == total):
                progress_cb(idx, total, f"Imported {idx}/{total}: {src_file.name}")

        self.image_repo.bulk_insert(image_records)
        ds.image_count = len(image_records)
        ds.metadata["unsupported_files"] = unsupported
        ds.metadata = {
            "valid_images": valid_count,
            "corrupt_images": corrupt_count,
            "copy_to_workspace": copy_to_workspace,
        }
        self.dataset_repo.update(ds)
        self._update_project_dataset_root_if_empty(project_id, ds.source_path)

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
        dataset_name: str | None = None,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
        role: str = DatasetRole.TARGET.value,
        class_mapping: dict[int, str] | None = None,
        read_labels: bool = True,
    ) -> ImportSummary:
        """Safely extract a ZIP archive into managed storage and import images or YOLO structure."""
        zip_file = Path(zip_path)
        if not zip_file.exists():
            raise DatasetError(f"ZIP file not found: {zip_file}")

        version = self.dataset_repo.next_version(project_id)
        staging = self.app_config.tmp_dir / f"zip_extract_{project_id}_{new_uuid()}"
        extracted_root = safe_extract_zip(zip_file, staging)

        # Unwrap single top-level directory if present
        children = list(extracted_root.iterdir())
        effective_root = children[0] if len(children) == 1 and children[0].is_dir() else extracted_root

        if read_labels and _looks_like_yolo_dataset(effective_root):
            summary = self.import_yolo_dataset(
                project_id=project_id,
                yolo_root=effective_root,
                dataset_name=dataset_name or f"{zip_file.stem}_v{version}",
                copy_to_workspace=True,
                progress_cb=progress_cb,
                token=token,
                role=role,
                class_mapping=class_mapping,
            )
            summary.dataset.source_path = str(zip_file.resolve())
            summary.dataset.source_type = "zip_yolo"
            summary.dataset.role = role
            self.dataset_repo.update(summary.dataset)
            return summary

        summary = self.import_images(
            project_id=project_id,
            source_paths=[effective_root],
            dataset_name=dataset_name or f"{zip_file.stem}_v{version}",
            copy_to_workspace=True,
            progress_cb=progress_cb,
            token=token,
            role=role,
        )
        summary.dataset.source_path = str(zip_file.resolve())
        summary.dataset.source_type = "zip"
        summary.dataset.role = role
        self.dataset_repo.update(summary.dataset)
        return summary

    def import_yolo_dataset(
        self,
        project_id: str,
        yolo_root: Path,
        dataset_name: str | None = None,
        copy_to_workspace: bool = False,
        imported_review_status: str = ReviewStatus.APPROVED.value,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
        role: str = DatasetRole.TARGET.value,
        class_mapping: dict[int, str] | None = None,
    ) -> ImportSummary:
        """Import an existing YOLO Detection or Segmentation dataset preserving original files."""
        root = Path(yolo_root)
        if not root.is_dir():
            raise DatasetError(f"YOLO dataset directory does not exist: {root}")

        yaml_classes = _parse_yolo_classes(root)
        if yaml_classes and (
            any(not name.strip() for name in yaml_classes)
            or len({name.strip().casefold() for name in yaml_classes}) != len(yaml_classes)
        ):
            raise DatasetError("Dataset class names must be non-empty and unique.")
        source_names = {index: name.strip() for index, name in enumerate(yaml_classes)}
        if class_mapping:
            if any(index < 0 or not name.strip() for index, name in class_mapping.items()):
                raise DatasetError("Class mappings require non-negative IDs and non-empty names.")
            source_names.update({index: name.strip() for index, name in class_mapping.items()})
        if source_names:
            self.class_manager.ensure_classes(project_id, list(source_names.values()))
            by_name = {c.name.casefold(): c for c in self.class_manager.list_classes(project_id)}
            class_defs = {index: by_name[name.casefold()] for index, name in source_names.items()}
        else:
            class_defs = {c.class_index: c for c in self.class_manager.list_classes(project_id)}

        image_entries = _discover_yolo_images_and_labels(root)
        if not image_entries:
            raise DatasetError(f"No supported images found in YOLO dataset: {root}")

        is_ref_role = role == DatasetRole.REFERENCE.value
        eff_review_status = ReviewStatus.VERIFIED_GROUND_TRUTH.value if is_ref_role else imported_review_status

        version = self.dataset_repo.next_version(project_id)
        ds = Dataset(
            project_id=project_id,
            name=(dataset_name or f"{root.name}_yolo_v{version}").strip(),
            source_path=str(root.resolve()),
            source_type="yolo",
            role=role,
            version=version,
        )
        managed_root = self.app_config.datasets_dir / project_id / ds.id
        managed_root.mkdir(parents=True, exist_ok=True)
        ds.managed_path = str(managed_root)
        self.dataset_repo.create(ds)

        image_records: list[ImageRecord] = []
        annotation_records: list[AnnotationRecord] = []
        label_issues: list[dict[str, str]] = []
        valid_count = 0
        corrupt_count = 0
        total = len(image_entries)

        for idx, (img_path, rel_path, label_path, split) in enumerate(image_entries, start=1):
            if token is not None:
                token.check_point()

            stored_path = (
                copy_file_preserving_name(img_path, managed_root / "images", rel_path)
                if copy_to_workspace
                else img_path.resolve()
            )
            probe = probe_image(stored_path)
            sha = compute_sha256(stored_path) if stored_path.exists() else ""
            dhash = compute_dhash(stored_path) if probe.is_valid else ""

            if not probe.is_valid:
                corrupt_count += 1
                image_records.append(
                    ImageRecord(
                        dataset_id=ds.id,
                        project_id=project_id,
                        file_name=img_path.name,
                        file_path=str(stored_path),
                        relative_path=str(rel_path).replace("\\", "/"),
                        sha256=sha,
                        split=split,
                        annotation_status=ImageStatus.FAILED.value,
                        is_corrupt=True,
                        error_message=probe.error or "Corrupt image",
                    )
                )
                continue

            valid_count += 1
            img_rec = ImageRecord(
                dataset_id=ds.id,
                project_id=project_id,
                file_name=img_path.name,
                file_path=str(stored_path),
                relative_path=str(rel_path).replace("\\", "/"),
                width=probe.width,
                height=probe.height,
                channels=probe.channels,
                sha256=sha,
                dhash=dhash or "",
                split=split,
                is_reference=is_ref_role,
                annotation_status=ImageStatus.UNANNOTATED.value,
                metadata={"label_path": str(label_path) if label_path else ""},
            )

            if label_path is None or not label_path.exists():
                label_issues.append({"image": img_path.name, "issue": "missing_label"})
                img_rec.metadata["label_issue"] = "missing_label"
            else:
                text = label_path.read_text(encoding="utf-8", errors="replace").strip()
                if not text:
                    label_issues.append({"image": img_path.name, "issue": "empty_label"})
                    img_rec.annotation_status = ImageStatus.EMPTY.value
                    img_rec.metadata["label_issue"] = "empty_label"
                else:
                    parsed, line_errors = _parse_yolo_label_lines(
                        text=text,
                        image_id=img_rec.id,
                        project_id=project_id,
                        width=probe.width,
                        height=probe.height,
                        class_defs=class_defs,
                        class_manager=self.class_manager,
                        review_status=eff_review_status,
                        strict_classes=bool(source_names),
                    )
                    if line_errors:
                        for err in line_errors:
                            label_issues.append({"image": img_path.name, "issue": "invalid_label", "detail": err})
                        img_rec.metadata["label_issue"] = "invalid_label"
                        img_rec.metadata["label_errors"] = line_errors
                    if parsed:
                        if is_ref_role:
                            for rec_ann in parsed:
                                rec_ann.is_ground_truth = True
                                rec_ann.source = AnnotationSource.HUMAN.value
                                rec_ann.provider_type = ProviderType.MANUAL_GT.value
                            img_rec.is_verified_ground_truth = True
                        annotation_records.extend(parsed)
                        img_rec.annotation_status = (
                            ImageStatus.APPROVED.value
                            if eff_review_status in {ReviewStatus.APPROVED.value, ReviewStatus.VERIFIED_GROUND_TRUTH.value}
                            else ImageStatus.IN_REVIEW.value
                        )

            image_records.append(img_rec)
            if progress_cb is not None and (idx % 10 == 0 or idx == total):
                progress_cb(idx, total, f"Imported YOLO {idx}/{total}: {img_path.name}")

        self.image_repo.bulk_insert(image_records)
        self.annotation_repo.bulk_insert(annotation_records)

        ds.image_count = len(image_records)
        ds.metadata = {
            "valid_images": valid_count,
            "corrupt_images": corrupt_count,
            "imported_annotations": len(annotation_records),
            "label_issues": label_issues,
            "class_mapping": source_names,
        }
        self.dataset_repo.update(ds)
        self._update_project_dataset_root_if_empty(project_id, ds.source_path)

        return ImportSummary(
            dataset=ds,
            total_files_found=total,
            valid_images=valid_count,
            corrupt_images=corrupt_count,
            imported_annotations=len(annotation_records),
            label_issues=label_issues,
        )

    def ensure_thumbnail(self, image: ImageRecord) -> Path | None:
        """Get or create a cached preview thumbnail outside the source dataset."""
        thumb_path = self.app_config.thumbnails_dir / image.dataset_id / f"{image.id}.jpg"
        return generate_thumbnail(Path(image.file_path), thumb_path, max_px=self.app_config.thumbnail_max_px)

    def import_video(
        self,
        project_id: str,
        video_path: Path,
        dataset_name: str | None = None,
        frame_stride: int = 15,
        max_frames: int = 300,
        target_fps: float | None = None,
        role: str = DatasetRole.TARGET.value,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> ImportSummary:
        """Extract frames from an MP4 video into managed storage and register as a dataset."""
        import cv2

        vid = Path(video_path)
        if not is_supported_video(vid):
            raise DatasetError(f"Unsupported or missing video file (only .mp4 supported): {vid}")

        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            raise DatasetError(f"Failed to open video file: {vid}")

        version = self.dataset_repo.next_version(project_id)
        ds = Dataset(
            project_id=project_id,
            name=(dataset_name or f"{vid.stem}_frames_v{version}").strip(),
            source_path=str(vid.resolve()),
            source_type="video",
            role=role,
            version=version,
        )
        managed_root = self.app_config.datasets_dir / project_id / ds.id / "frames"
        managed_root.mkdir(parents=True, exist_ok=True)
        ds.managed_path = str(managed_root.parent)
        self.dataset_repo.create(ds)

        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        effective_stride = max(1, int(round(video_fps / target_fps))) if (target_fps and target_fps > 0) else max(1, frame_stride)

        image_records: list[ImageRecord] = []
        frame_idx = 0
        saved_count = 0

        try:
            while saved_count < max_frames:
                if token is not None:
                    token.check_point()
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % effective_stride == 0:
                    out_name = f"{vid.stem}_f{frame_idx:06d}.jpg"
                    out_path = managed_root / out_name
                    ok_enc, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    if ok_enc:
                        encoded.tofile(str(out_path))
                        h, w = frame.shape[:2]
                        c = 1 if frame.ndim == 2 else frame.shape[2]
                        sha = compute_sha256(out_path)
                        dhash = compute_dhash(out_path) or ""
                        image_records.append(
                            ImageRecord(
                                dataset_id=ds.id,
                                project_id=project_id,
                                file_name=out_name,
                                file_path=str(out_path),
                                relative_path=f"frames/{out_name}",
                                width=w,
                                height=h,
                                channels=c,
                                sha256=sha,
                                dhash=dhash,
                                split=DatasetSplit.UNASSIGNED.value,
                                annotation_status=ImageStatus.UNANNOTATED.value,
                                metadata={"frame_index": frame_idx, "source_video": vid.name},
                            )
                        )
                        saved_count += 1
                        if progress_cb is not None:
                            est_total = min(max_frames, max(1, total_video_frames // effective_stride))
                            progress_cb(saved_count, est_total, f"Extracted {out_name}")
                frame_idx += 1
        finally:
            cap.release()

        if not image_records:
            self.dataset_repo.delete(ds.id)
            raise DatasetError(f"No frames could be extracted from video: {vid}")

        self.image_repo.bulk_insert(image_records)
        ds.image_count = len(image_records)
        ds.metadata = {
            "source_video": str(vid.resolve()),
            "video_fps": video_fps,
            "frame_stride": effective_stride,
            "extracted_frames": saved_count,
        }
        self.dataset_repo.update(ds)
        self._update_project_dataset_root_if_empty(project_id, ds.source_path)

        return ImportSummary(
            dataset=ds,
            total_files_found=saved_count,
            valid_images=saved_count,
            corrupt_images=0,
            imported_annotations=0,
        )

    def _update_project_dataset_root_if_empty(self, project_id: str, path_str: str) -> None:
        proj = self.project_repo.get(project_id)
        if proj and not proj.dataset_root:
            proj.dataset_root = path_str
            self.project_repo.update(proj)


def _infer_split_from_path(rel_path: Path) -> str:
    parts = {p.lower() for p in rel_path.parts}
    if "train" in parts:
        return DatasetSplit.TRAIN.value
    if "val" in parts or "valid" in parts:
        return DatasetSplit.VAL.value
    if "test" in parts:
        return DatasetSplit.TEST.value
    return DatasetSplit.UNASSIGNED.value


def _looks_like_yolo_dataset(root: Path) -> bool:
    if any((root / name).exists() for name in ("data.yaml", "dataset.yaml", "classes.txt")):
        return True
    if (root / "labels").is_dir() and (root / "images").is_dir():
        return True
    return any((root / s / "labels").is_dir() for s in ("train", "val", "valid", "test"))


def _parse_yolo_classes(root: Path) -> list[str]:
    for yaml_name in ("data.yaml", "dataset.yaml"):
        ypath = root / yaml_name
        if ypath.exists():
            try:
                data = yaml.safe_load(ypath.read_text(encoding="utf-8")) or {}
                names = data.get("names")
                if isinstance(names, list):
                    return [str(n) for n in names]
                if isinstance(names, dict):
                    return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
            except Exception as exc:
                logger.warning("Failed parsing %s: %s", ypath, exc)

    classes_txt = root / "classes.txt"
    if classes_txt.exists():
        return [line.strip() for line in classes_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    return []


def _discover_yolo_images_and_labels(root: Path) -> list[tuple[Path, Path, Path | None, str]]:
    entries: list[tuple[Path, Path, Path | None, str]] = []
    for path in sorted(root.rglob("*")):
        if not is_supported_image(path):
            continue
        rel = path.relative_to(root)
        split = _infer_split_from_path(rel)
        label_path = _find_matching_yolo_label(root, path, rel)
        entries.append((path, rel, label_path, split))
    return entries


def _find_matching_yolo_label(root: Path, img_path: Path, rel_path: Path) -> Path | None:
    parts = list(rel_path.parts)
    # Pattern 1: .../images/.../name.ext -> .../labels/.../name.txt
    if "images" in parts:
        idx = parts.index("images")
        lbl_parts = parts[:idx] + ["labels"] + parts[idx + 1 :]
        candidate = root.joinpath(*lbl_parts).with_suffix(".txt")
        if candidate.exists():
            return candidate

    # Pattern 2: same directory or root/labels/<stem>.txt
    same_dir = img_path.with_suffix(".txt")
    if same_dir.exists():
        return same_dir

    root_lbl = root / "labels" / f"{img_path.stem}.txt"
    if root_lbl.exists():
        return root_lbl

    return None


def _parse_yolo_label_lines(
    text: str,
    image_id: str,
    project_id: str,
    width: int,
    height: int,
    class_defs: dict[int, Any],
    class_manager: ClassManager,
    review_status: str,
    strict_classes: bool = False,
) -> tuple[list[AnnotationRecord], list[str]]:
    records: list[AnnotationRecord] = []
    errors: list[str] = []

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if len(tokens) < 5:
            errors.append(f"Line {line_no}: expected >= 5 tokens, got {len(tokens)}")
            continue

        try:
            cls_idx = int(tokens[0])
            coords = [float(t) for t in tokens[1:]]
        except ValueError:
            errors.append(f"Line {line_no}: non-numeric token")
            continue

        if cls_idx < 0:
            errors.append(f"Line {line_no}: negative class id {cls_idx}")
            continue

        if any(not math.isfinite(v) or v < 0.0 or v > 1.0 for v in coords):
            errors.append(f"Line {line_no}: normalized coordinate outside [0, 1]")
            continue

        cls_def = class_defs.get(cls_idx)
        if cls_def is None:
            if strict_classes:
                errors.append(f"Line {line_no}: undeclared class id {cls_idx}")
                continue
            cls_def = class_manager.add_class(project_id, f"class_{cls_idx}", class_index=cls_idx)
            class_defs[cls_idx] = cls_def

        if len(coords) == 4:
            xc, yc, bw, bh = coords
            if bw <= 0 or bh <= 0:
                errors.append(f"Line {line_no}: non-positive box dimensions")
                continue
            x1 = max(0.0, (xc - bw / 2.0) * width)
            y1 = max(0.0, (yc - bh / 2.0) * height)
            x2 = min(float(width), (xc + bw / 2.0) * width)
            y2 = min(float(height), (yc + bh / 2.0) * height)
            records.append(
                AnnotationRecord(
                    image_id=image_id,
                    project_id=project_id,
                    class_id=cls_def.id,
                    class_index=cls_def.class_index,
                    class_name=cls_def.name,
                    task_type=TaskType.DETECTION.value,
                    confidence=1.0,
                    bbox=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    model_source="yolo_import",
                    source=AnnotationSource.IMPORTED.value,
                    review_status=review_status,
                )
            )
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            ring: list[list[float]] = []
            xs: list[float] = []
            ys: list[float] = []
            for i in range(0, len(coords), 2):
                px = round(coords[i] * width, 2)
                py = round(coords[i + 1] * height, 2)
                ring.append([px, py])
                xs.append(px)
                ys.append(py)
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            records.append(
                AnnotationRecord(
                    image_id=image_id,
                    project_id=project_id,
                    class_id=cls_def.id,
                    class_index=cls_def.class_index,
                    class_name=cls_def.name,
                    task_type=TaskType.SEGMENTATION.value,
                    confidence=1.0,
                    bbox=bbox,
                    polygon=[ring],
                    model_source="yolo_import",
                    source=AnnotationSource.IMPORTED.value,
                    review_status=review_status,
                )
            )
        else:
            errors.append(f"Line {line_no}: invalid polygon coordinate count ({len(coords)})")

    return records, errors
