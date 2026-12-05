"""Shared domain types, enums, and identifiers for Auto-Annotations V2."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
import uuid


def new_uuid() -> str:
    return str(uuid.uuid4())


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskType(StrEnum):
    DETECTION = "detection"
    SEGMENTATION = "segmentation"


class DatasetRole(StrEnum):
    REFERENCE = "reference"
    TARGET = "target"


class DatasetSplit(StrEnum):
    UNASSIGNED = "unassigned"
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class ImageStatus(StrEnum):
    UNANNOTATED = "unannotated"
    PRE_ANNOTATED = "pre_annotated"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    CORRECTED = "corrected"
    REJECTED = "rejected"


class ReviewStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    CORRECTED = "corrected"
    REJECTED = "rejected"


class ConfidenceCategory(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NO_DETECTION = "no_detection"


class ModelFamily(StrEnum):
    YOLO_DETECTION = "yolo_detection"
    YOLO_SEGMENTATION = "yolo_segmentation"
    SAM2 = "sam2"
    MOBILE_SAM = "mobile_sam"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(slots=True)
class ModelPrediction:
    """Raw prediction emitted by a local YOLO or SAM adapter."""

    class_id: int
    class_name: str
    confidence: float
    bbox: list[float] | None = None
    polygon: list[list[list[float]]] | None = None
    mask: Any | None = None
    task_type: TaskType = TaskType.DETECTION
    model_name: str = ""
    model_version: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ProjectRecord:
    id: str
    name: str
    task_type: str = TaskType.SEGMENTATION.value
    description: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class ClassDefinition:
    id: str
    project_id: str
    class_index: int
    name: str
    color_hex: str = "#38BDF8"
    is_active: bool = True
    created_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class DatasetRecord:
    id: str
    project_id: str
    name: str
    role: str = DatasetRole.TARGET.value
    source_path: str = ""
    source_type: str = "folder"
    version: int = 1
    image_count: int = 0
    provenance: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class ImageRecord:
    id: str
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
    split: str = DatasetSplit.UNASSIGNED.value
    annotation_status: str = ImageStatus.UNANNOTATED.value
    is_corrupt: bool = False
    error_message: str = ""
    group_id: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class AnnotationRecord:
    id: str
    image_id: str
    project_id: str
    class_index: int
    class_name: str
    task_type: str = TaskType.SEGMENTATION.value
    confidence: float = 1.0
    bbox: list[float] | None = None
    polygon: list[list[list[float]]] | None = None
    mask_path: str = ""
    review_status: str = ReviewStatus.PENDING.value
    confidence_category: str = ConfidenceCategory.MEDIUM.value
    review_priority: float = 0.5
    source: str = "yolo_sam"
    model_name: str = ""
    model_version: str = ""
    raw_yolo_id: str = ""
    sam_proposal_id: str = ""
    is_ground_truth: bool = False
    is_deleted: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class ModelRecord:
    id: str
    name: str
    family: str
    task_type: str
    weights_path: str
    version: str = "1.0"
    is_available: bool = True
    capabilities: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
