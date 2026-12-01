"""Database domain entity dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import sqlite3
from typing import Any

from app.core.annotation_types import new_uuid, utc_now_iso


def _loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


@dataclass(slots=True)
class Project:
    name: str
    task_type: str = "detection"
    description: str = ""
    dataset_root: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Project:
        return cls(
            id=str(row["id"]),
            name=str(row["name"]),
            description=str(row["description"]),
            task_type=str(row["task_type"]),
            dataset_root=str(row["dataset_root"]),
            config=_loads(row["config_json"], {}),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


@dataclass(slots=True)
class Dataset:
    project_id: str
    name: str
    source_path: str = ""
    managed_path: str = ""
    source_type: str = "images"
    role: str = "target"
    version: int = 1
    image_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Dataset:
        keys = set(row.keys())
        return cls(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            name=str(row["name"]),
            source_path=str(row["source_path"]),
            managed_path=str(row["managed_path"]),
            source_type=str(row["source_type"]),
            role=str(row["role"]) if "role" in keys else "target",
            version=int(row["version"]),
            image_count=int(row["image_count"]),
            metadata=_loads(row["metadata_json"], {}),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


@dataclass(slots=True)
class ClassDefinition:
    project_id: str
    class_index: int
    name: str
    color_hex: str = "#38BDF8"
    is_active: bool = True
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ClassDefinition:
        return cls(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            class_index=int(row["class_index"]),
            name=str(row["name"]),
            color_hex=str(row["color_hex"]),
            is_active=bool(row["is_active"]),
            created_at=str(row["created_at"]),
        )


@dataclass(slots=True)
class ImageRecord:
    dataset_id: str
    project_id: str
    file_name: str
    file_path: str
    relative_path: str = ""
    width: int = 0
    height: int = 0
    channels: int = 3
    sha256: str = ""
    dhash: str = ""
    split: str = "unassigned"
    annotation_status: str = "unannotated"
    is_corrupt: bool = False
    is_reference: bool = False
    is_verified_ground_truth: bool = False
    error_message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ImageRecord:
        keys = set(row.keys())
        return cls(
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
            is_reference=bool(row["is_reference"]) if "is_reference" in keys else False,
            is_verified_ground_truth=bool(row["is_verified_ground_truth"]) if "is_verified_ground_truth" in keys else False,
            error_message=str(row["error_message"]),
            metadata=_loads(row["metadata_json"], {}),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


@dataclass(slots=True)
class ModelRecord:
    name: str
    adapter_type: str
    task_type: str
    weights_path: str
    config: dict[str, Any] = field(default_factory=dict)
    capabilities: dict[str, Any] = field(default_factory=dict)
    is_available: bool = True
    notes: str = ""
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ModelRecord:
        return cls(
            id=str(row["id"]),
            name=str(row["name"]),
            adapter_type=str(row["adapter_type"]),
            task_type=str(row["task_type"]),
            weights_path=str(row["weights_path"]),
            config=_loads(row["config_json"], {}),
            capabilities=_loads(row["capabilities_json"], {}),
            is_available=bool(row["is_available"]),
            notes=str(row["notes"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


@dataclass(slots=True)
class PipelineRecord:
    project_id: str
    name: str
    model_id: str | None = None
    refinement_model_id: str | None = None
    task_type: str = "detection"
    config: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> PipelineRecord:
        return cls(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            name=str(row["name"]),
            model_id=row["model_id"],
            refinement_model_id=row["refinement_model_id"],
            task_type=str(row["task_type"]),
            config=_loads(row["config_json"], {}),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


@dataclass(slots=True)
class AnnotationJob:
    project_id: str
    dataset_id: str
    reference_dataset_id: str | None = None
    pipeline_id: str | None = None
    model_id: str | None = None
    status: str = "queued"
    total_images: int = 0
    processed_images: int = 0
    empty_images: int = 0
    failed_images: int = 0
    annotations_created: int = 0
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    updated_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> AnnotationJob:
        keys = set(row.keys())
        return cls(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            dataset_id=str(row["dataset_id"]),
            reference_dataset_id=row["reference_dataset_id"] if "reference_dataset_id" in keys else None,
            pipeline_id=row["pipeline_id"],
            model_id=row["model_id"],
            status=str(row["status"]),
            total_images=int(row["total_images"]),
            processed_images=int(row["processed_images"]),
            empty_images=int(row["empty_images"]),
            failed_images=int(row["failed_images"]),
            annotations_created=int(row["annotations_created"]),
            config_snapshot=_loads(row["config_snapshot_json"], {}),
            report=_loads(row["report_json"], {}),
            error_message=str(row["error_message"]),
            created_at=str(row["created_at"]),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            updated_at=str(row["updated_at"]),
        )


@dataclass(slots=True)
class JobItem:
    job_id: str
    image_id: str
    status: str = "pending"
    detections_count: int = 0
    error_message: str = ""
    id: str = field(default_factory=new_uuid)
    updated_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> JobItem:
        return cls(
            id=str(row["id"]),
            job_id=str(row["job_id"]),
            image_id=str(row["image_id"]),
            status=str(row["status"]),
            detections_count=int(row["detections_count"]),
            error_message=str(row["error_message"]),
            updated_at=str(row["updated_at"]),
        )


@dataclass(slots=True)
class AnnotationRecord:
    image_id: str
    project_id: str
    class_index: int
    class_name: str
    class_id: str | None = None
    job_id: str | None = None
    task_type: str = "detection"
    confidence: float | None = None
    bbox: list[float] | None = None
    polygon: list[list[list[float]]] | None = None
    mask_path: str = ""
    keypoints: list[list[float]] | None = None
    obb: list[float] | None = None
    model_source: str = "manual"
    source: str = "ai"
    provider_type: str = "manual"
    review_status: str = "ai_generated"
    is_ground_truth: bool = False
    is_deleted: bool = False
    version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=new_uuid)
    predicted_at: str = field(default_factory=utc_now_iso)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> AnnotationRecord:
        keys = set(row.keys())
        return cls(
            id=str(row["id"]),
            image_id=str(row["image_id"]),
            project_id=str(row["project_id"]),
            job_id=row["job_id"],
            class_id=row["class_id"],
            class_index=int(row["class_index"]),
            class_name=str(row["class_name"]),
            task_type=str(row["task_type"]),
            confidence=float(row["confidence"]) if row["confidence"] is not None else None,
            bbox=_loads(row["bbox_json"], None),
            polygon=_loads(row["polygon_json"], None),
            mask_path=str(row["mask_path"]),
            keypoints=_loads(row["keypoints_json"], None),
            obb=_loads(row["obb_json"], None),
            model_source=str(row["model_source"]),
            source=str(row["source"]),
            provider_type=str(row["provider_type"]) if "provider_type" in keys else "manual",
            review_status=str(row["review_status"]),
            is_ground_truth=bool(row["is_ground_truth"]) if "is_ground_truth" in keys else False,
            is_deleted=bool(row["is_deleted"]),
            version=int(row["version"]),
            metadata=_loads(row["metadata_json"], {}),
            predicted_at=str(row["predicted_at"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )


@dataclass(slots=True)
class ReviewAction:
    annotation_id: str
    image_id: str
    project_id: str
    action_type: str
    previous_state: dict[str, Any] = field(default_factory=dict)
    new_state: dict[str, Any] = field(default_factory=dict)
    actor: str = "human"
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ReviewAction:
        return cls(
            id=str(row["id"]),
            annotation_id=str(row["annotation_id"]),
            image_id=str(row["image_id"]),
            project_id=str(row["project_id"]),
            action_type=str(row["action_type"]),
            previous_state=_loads(row["previous_state_json"], {}),
            new_state=_loads(row["new_state_json"], {}),
            actor=str(row["actor"]),
            created_at=str(row["created_at"]),
        )


@dataclass(slots=True)
class TrainingRun:
    project_id: str
    name: str
    dataset_id: str | None = None
    dataset_version: int = 1
    base_model_path: str = ""
    task_type: str = "detection"
    status: str = "queued"
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifact_path: str = ""
    notes: str = ""
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)
    started_at: str | None = None
    finished_at: str | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> TrainingRun:
        return cls(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            dataset_id=row["dataset_id"],
            name=str(row["name"]),
            dataset_version=int(row["dataset_version"]),
            base_model_path=str(row["base_model_path"]),
            task_type=str(row["task_type"]),
            status=str(row["status"]),
            params=_loads(row["params_json"], {}),
            metrics=_loads(row["metrics_json"], {}),
            artifact_path=str(row["artifact_path"]),
            notes=str(row["notes"]),
            created_at=str(row["created_at"]),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )


@dataclass(slots=True)
class ExportRecord:
    project_id: str
    format_name: str
    output_path: str
    dataset_id: str | None = None
    archive_path: str = ""
    split_config: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ExportRecord:
        return cls(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            dataset_id=row["dataset_id"],
            format_name=str(row["format_name"]),
            output_path=str(row["output_path"]),
            archive_path=str(row["archive_path"]),
            split_config=_loads(row["split_config_json"], {}),
            report=_loads(row["report_json"], {}),
            created_at=str(row["created_at"]),
        )


@dataclass(slots=True)
class ApiUsageRecord:
    model_name: str
    job_id: str | None = None
    model_id: str | None = None
    provider: str = "openai"
    image_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None
    status: str = "success"
    error_message: str = ""
    id: str = field(default_factory=new_uuid)
    created_at: str = field(default_factory=utc_now_iso)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ApiUsageRecord:
        return cls(
            id=str(row["id"]),
            job_id=row["job_id"],
            model_id=row["model_id"],
            provider=str(row["provider"]),
            model_name=str(row["model_name"]),
            image_id=row["image_id"],
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            total_tokens=int(row["total_tokens"]),
            estimated_cost_usd=float(row["estimated_cost_usd"]) if row["estimated_cost_usd"] is not None else None,
            status=str(row["status"]),
            error_message=str(row["error_message"]),
            created_at=str(row["created_at"]),
        )
