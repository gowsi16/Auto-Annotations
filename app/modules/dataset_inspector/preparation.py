"""Build immutable, leakage-checked training versions from reviewed datasets."""

from collections import Counter
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import shutil

from PIL import Image, ImageOps
import yaml

from app.core.annotation_types import ReviewStatus
from app.core.exceptions import ValidationError
from app.formats import ExportContext, YoloDetectionFormatAdapter, YoloSegmentationFormatAdapter
from app.formats.base import build_class_index_lookup
from app.modules.dataset_inspector.grouping import image_groups
from app.modules.dataset_inspector.service import _validate_annotation_geometry
from app.utils.file_utils import compute_sha256
from app.utils.image_utils import compute_dhash, probe_image


TRUSTED = {
    ReviewStatus.APPROVED, ReviewStatus.CORRECTED, ReviewStatus.MANUAL,
    ReviewStatus.VERIFIED_GROUND_TRUTH,
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path, header, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(records)


def write_inspection(path, reports):
    path.mkdir(parents=True, exist_ok=True)
    contents = {role: report.to_dict() for role, report in reports.items()}
    write_json(path / "dataset_report.json", contents)
    (path / "dataset_report.txt").write_text(json.dumps(contents, indent=2), encoding="utf-8")
    write_csv(path / "class_distribution.csv", ["dataset_role", "class", "count"], (
        (role, name, count) for role, report in reports.items()
        for name, count in report.class_distribution.items()
    ))
    write_csv(path / "duplicate_report.csv", ["dataset_role", "kind", "files"], (
        (role, kind, json.dumps(group))
        for role, report in reports.items()
        for kind, groups in (("exact", report.exact_duplicate_groups),
                             ("near", report.near_duplicate_groups), ("leakage", report.leakage_groups))
        for group in groups
    ))


def _letterbox(image, annotations, path, size):
    with Image.open(image.file_path) as original:
        resized = ImageOps.contain(original.convert("RGB"), (size, size))
    x = (size - resized.width) // 2
    y = (size - resized.height) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(resized, (x, y))
    canvas.save(path)
    sx, sy = resized.width / image.width, resized.height / image.height
    converted = []
    for ann in annotations:
        bbox = [v * (sx if i % 2 == 0 else sy) + (x if i % 2 == 0 else y)
                for i, v in enumerate(ann.bbox)] if ann.bbox else None
        polygon = [[[px * sx + x, py * sy + y] for px, py in ring]
                   for ring in ann.polygon] if ann.polygon else None
        converted.append(replace(ann, bbox=bbox, polygon=polygon))
    return replace(image, file_path=str(path), width=size, height=size), converted


def _verified_image(image):
    source = Path(image.file_path)
    probe = probe_image(source)
    if not probe.is_valid or (probe.width, probe.height) != (image.width, image.height):
        raise ValidationError(f"Unreadable or changed source image: {source}")
    digest = compute_sha256(source)
    if image.sha256 and digest != image.sha256:
        raise ValidationError(f"Source image content changed after import: {source}")
    return replace(image, sha256=digest, dhash=compute_dhash(source) or "")


def validation_digest(root):
    digest = hashlib.sha256()
    for directory in ("images/val", "labels/val"):
        for file in sorted((root / directory).iterdir()):
            digest.update(f"{directory}/{file.name}:{compute_sha256(file)}\n".encode())
    return digest.hexdigest()


class DatasetPreparation:
    def __init__(self, context):
        self.ctx = context
        self.images = context.training_engine.image_repo
        self.annotations = context.training_engine.ann_repo

    def build(self, project_id, reference_id, target_id, task, path, *, seed=42,
              val_ratio=0.2, image_size=0, previous=None, review_ids=(), token):
        classes = self.ctx.class_manager.list_classes(project_id, active_only=True)
        class_map, _ = build_class_index_lookup(classes)
        if not classes or not 0 < val_ratio < 1:
            raise ValidationError("A class map and a validation fraction between 0 and 1 are required.")
        adapter = YoloSegmentationFormatAdapter() if task == "segmentation" else YoloDetectionFormatAdapter()
        path.mkdir(parents=True)
        selected = {}
        source_images = {}
        labels = {}
        dropped = {}
        required = set(review_ids)
        if previous:
            previous = Path(previous)
            manifest = json.loads((previous / "manifest.json").read_text(encoding="utf-8"))
            if manifest["class_map"] != class_map or manifest["task"] != task:
                raise ValidationError("Class mapping or task differs from the previous dataset version.")
            if validation_digest(previous) != manifest["validation_digest"]:
                raise ValidationError("The frozen validation set has changed.")
            for member in manifest["members"]:
                image = self.images.get(member["image_id"])
                if image is None:
                    raise ValidationError("An earlier version references a deleted source image.")
                source_images[image.id] = replace(image, sha256=member["sha256"], dhash=member["dhash"])
                selected[image.id] = member["split"]

        candidates = []
        for image in self.images.list_by_dataset(target_id if previous else reference_id):
            token.check_point()
            if image.is_corrupt or image.id in selected or (previous and image.id not in required):
                continue
            anns = self.annotations.list_by_image(image.id, include_deleted=False)
            trusted = [ann for ann in anns if ann.review_status in TRUSTED]
            empty_confirmed = image.annotation_status == "approved" and self.ctx.db.query_one(
                "SELECT 1 FROM image_review_decisions WHERE image_id=? AND decision='empty'", (image.id,)
            )
            if (not trusted and not empty_confirmed) or any(
                ann.review_status in {"ai_generated", "pending_review"} for ann in anns
            ):
                dropped[image.id] = "No trusted annotations or unresolved predictions."
                continue
            for ann in trusted:
                errors = _validate_annotation_geometry(ann.bbox, ann.polygon, image.width, image.height)
                if ann.class_name not in class_map or errors or (task == "segmentation" and not ann.polygon):
                    raise ValidationError(f"{image.file_name} / {ann.id}: invalid class or geometry. {errors}")
                if task == "detection" and not (ann.bbox or ann.polygon):
                    raise ValidationError(f"{image.file_name} / {ann.id}: missing detection geometry.")
            image = _verified_image(image)
            labels[image.id] = trusted
            source_images[image.id] = image
            candidates.append(image.id)

        groups = image_groups(list(source_images.values()))
        if previous:
            additions = set(candidates)
            for group in groups:
                protected = {selected[key] for key in group if key in selected}
                seen = {source_images[key].sha256 for key in group if key in selected}
                for key in group:
                    if key not in additions:
                        continue
                    digest = source_images[key].sha256
                    if protected - {"train"} or digest in seen:
                        dropped[key] = "Related to held-out data or already present in training."
                        continue
                    selected[key] = "train"
                    seen.add(digest)
            if not set(selected).intersection(additions):
                raise ValidationError("No reviewed training additions passed duplicate and leakage checks.")
        else:
            if len(groups) < 2:
                raise ValidationError("At least two independent image groups are needed for training and validation.")
            for group in groups:
                splits = {source_images[key].split for key in group} - {"unassigned"}
                if len(splits) > 1:
                    raise ValidationError("Related reference images already span multiple splits. Correct the source splits.")
                if splits:
                    selected.update(dict.fromkeys(group, splits.pop()))
            unassigned = [group for group in groups if group[0] not in selected]
            if not unassigned and "val" not in selected.values():
                unassigned = [group for group in groups if selected[group[0]] == "train"]
                for group in unassigned:
                    for key in group:
                        del selected[key]
            random.Random(seed).shuffle(unassigned)
            for index, group in enumerate(unassigned):
                counts = Counter(selected.values())
                want_val = counts["val"] < max(1, round(len(candidates) * val_ratio))
                if index == len(unassigned) - 1 and not counts["train"]:
                    want_val = False
                selected.update(dict.fromkeys(group, "val" if want_val else "train"))
            seen = set()
            for key in list(selected):
                digest = source_images[key].sha256
                if digest in seen:
                    dropped[key] = "Exact duplicate."
                    del selected[key]
                seen.add(digest)
        if not {"train", "val"} <= set(selected.values()):
            raise ValidationError("The grouped split requires at least one training and one validation image.")
        if not previous and not any(labels[key] for key, split in selected.items() if split == "train"):
            raise ValidationError("The training split must include at least one trusted positive annotation.")

        prepared = []
        temporary = path / "_images"
        temporary.mkdir()
        for key in candidates:
            if key not in selected:
                continue
            token.check_point()
            image = replace(source_images[key], split=selected[key])
            if image_size:
                image, labels[key] = _letterbox(image, labels[key], temporary / f"{key}.png", image_size)
            else:
                source = Path(image.file_path)
                local = temporary / f"{key}{source.suffix.lower()}"
                shutil.copy2(source, local)
                image = replace(image, file_path=str(local))
            prepared.append(image)
        report = adapter.export_dataset(ExportContext(path, classes, prepared, labels, project_id, strict_types=True))
        shutil.rmtree(temporary)
        if report.skipped_annotations or report.exported_images != len(prepared):
            raise ValidationError(f"Dataset export omitted source data: {report.warnings}")
        if previous:
            for folder in ("images", "labels"):
                for source in (previous / folder).rglob("*"):
                    if source.is_file() and source.parent.name in {"train", "val", "test"}:
                        destination = path / source.relative_to(previous)
                        destination.parent.mkdir(exist_ok=True, parents=True)
                        if destination.exists():
                            raise ValidationError(f"Dataset version has a filename collision: {destination.name}")
                        shutil.copy2(source, destination)
        data_yaml = path / "data.yaml"
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        data["val"] = "images/val"
        if (path / "images/test").is_dir():
            data["test"] = "images/test"
        data_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        fingerprint = validation_digest(path)
        if previous and fingerprint != manifest["validation_digest"]:
            raise ValidationError("Validation fingerprint differs from the prior round.")
        members = [
            {"image_id": key, "split": split, "sha256": source_images[key].sha256,
             "dhash": source_images[key].dhash, "file_name": source_images[key].file_name,
             "annotation_ids": [ann.id for ann in labels.get(key, [])]}
            for key, split in selected.items()
        ]
        if previous:
            prior_members = {member["image_id"]: member for member in manifest["members"]}
            members = [prior_members.get(member["image_id"], member) for member in members]
        write_json(path / "manifest.json", {
            "task": task, "class_map": class_map, "members": members, "seed": seed,
            "validation_digest": fingerprint, "excluded": dropped, "image_size": image_size,
        })
        write_json(path / "split_summary.json", dict(Counter(selected.values())))
        write_json(path / "export_report.json", report.to_dict())
        (path / "validation_report.txt").write_text(
            f"Validation fingerprint: {fingerprint}\n"
            f"Split counts: {dict(Counter(selected.values()))}\n"
            f"Excluded images: {len(dropped)}\n", encoding="utf-8",
        )
        return {"dataset_yaml": str(data_yaml), "validation_digest": fingerprint, "images": len(selected)}
