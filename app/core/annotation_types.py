"""Universal internal annotation representations and core enums."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
import uuid


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def new_uuid() -> str:
    """Return a new UUID4 string identifier."""
    return str(uuid.uuid4())


class TaskType(StrEnum):
    """Supported computer vision annotation task families."""

    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    CLASSIFICATION = "classification"
    POSE = "pose"
    OBB = "obb"


class ReviewStatus(StrEnum):
    """Human review lifecycle state for each annotation."""

    AI_GENERATED = "ai_generated"
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    CORRECTED = "corrected"
    REJECTED = "rejected"
    MANUAL = "manual"
    VERIFIED_GROUND_TRUTH = "verified_ground_truth"


class WorkflowMode(StrEnum):
    """Model acquisition / auto-annotation workflow mode."""

    PRETRAINED_ONLY = "pretrained_only"
    TRAIN_FROM_REFERENCE = "train_from_reference"
    CUSTOM_MODEL = "custom_model"


class AnnotationSource(StrEnum):
    """Origin of an annotation record."""

    AI = "ai"
    HUMAN = "human"
    IMPORTED = "imported"


class ProviderType(StrEnum):
    """Granular provenance separating Manual GT, YOLO, GPT, GPT+SAM2, GPT+YOLO+SAM, and SAM2-refined."""

    MANUAL_GT = "manual_gt"
    MANUAL = "manual"
    YOLO = "yolo"
    ONNX = "onnx"
    PYTORCH = "pytorch"
    GPT = "gpt"
    GPT_SAM2 = "gpt_sam2"
    GPT_YOLO_SAM = "gpt_yolo_sam"
    GEMINI = "gemini"
    GEMINI_SAM2 = "gemini_sam2"
    GEMINI_YOLO_SAM = "gemini_yolo_sam"
    OLLAMA = "ollama"
    OLLAMA_SAM2 = "ollama_sam2"
    OLLAMA_YOLO_SAM = "ollama_yolo_sam"
    YOLO_SAM = "yolo_sam"
    SAM2_REFINED = "sam2_refined"
    IMPORTED = "imported"


class CombinedPredictionMode(StrEnum):
    """Selectable Reference-Based AI Prediction modes."""

    GPT_YOLO_SAM = "gpt_yolo_sam"
    YOLO_SAM = "yolo_sam"
    GPT_SAM = "gpt_sam"


class DatasetRole(StrEnum):
    """Explicit role separating Reference Example Datasets from Unannotated Target Datasets."""

    REFERENCE = "reference"
    TARGET = "target"


class DatasetSplit(StrEnum):
    """Dataset partition assignment."""

    UNASSIGNED = "unassigned"
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class ImageStatus(StrEnum):
    """Per-image annotation and review state."""

    UNANNOTATED = "unannotated"
    AI_PENDING = "ai_pending"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    EMPTY = "empty"
    FAILED = "failed"


class JobStatus(StrEnum):
    """Background batch annotation job state."""

    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(slots=True)
class NormalizedAnnotation:
    """Universal internal annotation representation shared across all adapters and engines.

    Coordinates for ``bbox`` are stored in pixel coordinates ``[x1, y1, x2, y2]``.
    Polygon coordinates are stored as lists of ``[x, y]`` pixel coordinate rings.
    """

    image_id: str
    class_id: int
    class_name: str
    confidence: float | None = None
    bbox: list[float] | None = None
    polygon: list[list[list[float]]] | None = None
    mask_ref: str | None = None
    keypoints: list[list[float]] | None = None
    obb: list[float] | None = None
    model_source: str = "manual"
    predicted_at: str = field(default_factory=utc_now_iso)
    review_status: ReviewStatus = ReviewStatus.AI_GENERATED
    task_type: TaskType = TaskType.DETECTION
    source: AnnotationSource = AnnotationSource.AI
    provider_type: str = ProviderType.YOLO.value
    id: str = field(default_factory=new_uuid)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize annotation to a plain dictionary."""
        return {
            "id": self.id,
            "image_id": self.image_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "polygon": self.polygon,
            "mask_ref": self.mask_ref,
            "keypoints": self.keypoints,
            "obb": self.obb,
            "model_source": self.model_source,
            "predicted_at": self.predicted_at,
            "review_status": str(self.review_status),
            "task_type": str(self.task_type),
            "source": str(self.source),
            "provider_type": self.provider_type,
            "metadata": self.metadata,
        }
