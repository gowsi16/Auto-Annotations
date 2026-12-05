"""Universal model adapter interface and capability contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
import gc
from pathlib import Path
from typing import Any

import numpy as np

from app.core.annotation_types import (
    AnnotationSource,
    NormalizedAnnotation,
    ProviderType,
    ReviewStatus,
    TaskType,
    utc_now_iso,
)
from app.core.exceptions import ModelCompatibilityError


class AdapterType(StrEnum):
    """Supported model adapter identifiers."""

    YOLO_DETECTION = "yolo_detection"
    YOLO_SEGMENTATION = "yolo_segmentation"
    CUSTOM_PYTORCH = "custom_pytorch"
    ONNX = "onnx"
    SAM2 = "sam2"
    MOBILE_SAM = "mobile_sam"
    GPT_VISION = "gpt_vision"
    GEMINI_VISION = "gemini_vision"
    OLLAMA_VISION = "ollama_vision"


@dataclass(slots=True)
class ModelCapabilities:
    """Declares what tasks and modes a loaded or registered model supports."""

    supported_tasks: list[TaskType]
    class_names: dict[int, str] = field(default_factory=dict)
    supports_prompts: bool = False
    supports_batch: bool = True
    input_size: tuple[int, int] | None = None
    framework: str = "unknown"
    device: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported_tasks": [t.value for t in self.supported_tasks],
            "class_names": {str(k): v for k, v in self.class_names.items()},
            "supports_prompts": self.supports_prompts,
            "supports_batch": self.supports_batch,
            "input_size": list(self.input_size) if self.input_size else None,
            "framework": self.framework,
            "device": self.device,
        }


@dataclass(slots=True)
class RawPrediction:
    """Framework-neutral raw detection/segmentation/classification prediction."""

    class_id: int
    class_name: str
    confidence: float
    bbox: list[float] | None = None
    polygon: list[list[list[float]]] | None = None
    mask: np.ndarray | None = None
    keypoints: list[list[float]] | None = None
    obb: list[float] | None = None
    task_type: TaskType = TaskType.DETECTION
    review_status: ReviewStatus | None = None
    provider_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseModelAdapter(ABC):
    """Standardized lifecycle interface for all AI model adapters."""

    adapter_type: AdapterType

    def __init__(self, weights_path: Path | None = None, config: dict[str, Any] | None = None) -> None:
        self.weights_path = Path(weights_path) if weights_path is not None else Path("api")
        self.config: dict[str, Any] = dict(config or {})
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Load weights and runtime session into memory."""

    def configure(self, config: dict[str, Any]) -> None:
        """Merge runtime inference configuration parameters."""
        self.config.update(config)

    @abstractmethod
    def capabilities(self) -> ModelCapabilities:
        """Report supported annotation tasks, classes, and input requirements."""

    def validate_compatibility(self, task_type: TaskType) -> None:
        """Verify that this model supports the requested annotation task."""
        caps = self.capabilities()
        if task_type not in caps.supported_tasks:
            supported = ", ".join(t.value for t in caps.supported_tasks)
            raise ModelCompatibilityError(
                f"Model '{self.weights_path.name}' ({self.adapter_type.value}) supports "
                f"[{supported}], not '{task_type.value}'."
            )

    @abstractmethod
    def predict(self, image: np.ndarray, **kwargs: Any) -> list[RawPrediction]:
        """Run inference on a single BGR numpy image."""

    def predict_batch(self, images: list[np.ndarray], **kwargs: Any) -> list[list[RawPrediction]]:
        """Run inference over a list of BGR images."""
        return [self.predict(im, **kwargs) for im in images]

    def normalize_output(
        self,
        raw_predictions: list[RawPrediction],
        image_id: str,
        model_source: str,
        class_name_overrides: dict[str, str] | None = None,
    ) -> list[NormalizedAnnotation]:
        """Convert framework predictions into universal NormalizedAnnotation objects."""
        ts = utc_now_iso()
        normalized: list[NormalizedAnnotation] = []
        overrides = class_name_overrides or {}

        for pred in raw_predictions:
            mapped_name = overrides.get(pred.class_name) or overrides.get(str(pred.class_id)) or pred.class_name
            default_provider = {
                AdapterType.YOLO_DETECTION: ProviderType.YOLO.value,
                AdapterType.YOLO_SEGMENTATION: ProviderType.YOLO.value,
                AdapterType.ONNX: ProviderType.ONNX.value,
                AdapterType.CUSTOM_PYTORCH: ProviderType.PYTORCH.value,
                AdapterType.SAM2: ProviderType.SAM2_REFINED.value,
                AdapterType.MOBILE_SAM: ProviderType.SAM2_REFINED.value,
                AdapterType.GPT_VISION: ProviderType.GPT.value,
                AdapterType.GEMINI_VISION: ProviderType.GEMINI.value,
                AdapterType.OLLAMA_VISION: ProviderType.OLLAMA.value,
            }.get(self.adapter_type, ProviderType.YOLO.value)

            normalized.append(
                NormalizedAnnotation(
                    image_id=image_id,
                    class_id=int(pred.class_id),
                    class_name=str(mapped_name),
                    confidence=round(float(pred.confidence), 5),
                    bbox=[round(float(v), 2) for v in pred.bbox] if pred.bbox else None,
                    polygon=pred.polygon,
                    keypoints=pred.keypoints,
                    obb=pred.obb,
                    model_source=model_source,
                    predicted_at=ts,
                    review_status=pred.review_status or ReviewStatus.AI_GENERATED,
                    task_type=pred.task_type,
                    source=AnnotationSource.AI,
                    provider_type=pred.provider_type or default_provider,
                    metadata=dict(pred.metadata),
                )
            )
        return normalized

    @abstractmethod
    def unload(self) -> None:
        """Release model weights/sessions and reclaim memory."""

    def _release_python_and_torch_memory(self) -> None:
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
