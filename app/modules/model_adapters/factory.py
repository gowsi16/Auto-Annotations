"""Extensible model adapter factory and weights introspection utility."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from app.core.annotation_types import TaskType
from app.core.exceptions import ModelError
from app.modules.model_adapters.base import AdapterType, BaseModelAdapter
from app.modules.gemini_vision.gemini_vision_adapter import GeminiVisionAdapter
from app.modules.gpt_vision.gpt_vision_adapter import GptVisionAdapter
from app.modules.model_adapters.onnx_adapter import OnnxModelAdapter
from app.modules.model_adapters.pytorch_adapter import CustomPyTorchAdapter
from app.modules.model_adapters.sam_adapter import MobileSamAdapter, Sam2Adapter
from app.modules.model_adapters.ultralytics_adapter import (
    UltralyticsDetectionAdapter,
    UltralyticsSegmentationAdapter,
)


class ModelAdapterFactory:
    """Registry mapping adapter_type strings to BaseModelAdapter subclasses."""

    _REGISTRY: dict[str, type[BaseModelAdapter]] = {
        AdapterType.YOLO_DETECTION.value: UltralyticsDetectionAdapter,
        AdapterType.YOLO_SEGMENTATION.value: UltralyticsSegmentationAdapter,
        AdapterType.CUSTOM_PYTORCH.value: CustomPyTorchAdapter,
        AdapterType.ONNX.value: OnnxModelAdapter,
        AdapterType.SAM2.value: Sam2Adapter,
        AdapterType.MOBILE_SAM.value: MobileSamAdapter,
        AdapterType.GPT_VISION.value: GptVisionAdapter,
        AdapterType.GEMINI_VISION.value: GeminiVisionAdapter,
    }

    @classmethod
    def register(cls, adapter_type: str, adapter_cls: type[BaseModelAdapter]) -> None:
        """Register an additional model adapter dynamically."""
        cls._REGISTRY[adapter_type] = adapter_cls

    @classmethod
    def supported_types(cls) -> list[str]:
        return list(cls._REGISTRY.keys())

    @classmethod
    def create(
        cls,
        adapter_type: str,
        weights_path: Path,
        config: dict[str, Any] | None = None,
    ) -> BaseModelAdapter:
        adapter_cls = cls._REGISTRY.get(adapter_type)
        if adapter_cls is None:
            raise ModelError(f"Unsupported model adapter type '{adapter_type}'.")
        return adapter_cls(weights_path=weights_path, config=config)


def inspect_weights_file(weights_path: Path) -> dict[str, Any]:
    """Inspect a weights file safely to suggest adapter_type, task_type, classes, and input_size."""
    path = Path(weights_path)
    if not path.exists():
        raise ModelError(f"Weights file does not exist: {path}")

    suffix = path.suffix.lower()
    name_lower = path.name.lower()

    if suffix == ".onnx":
        info: dict[str, Any] = {
            "adapter_type": AdapterType.ONNX.value,
            "task_type": TaskType.DETECTION.value,
            "class_names": {},
            "input_size": [640, 640],
        }
        try:
            import onnxruntime as ort  # type: ignore

            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
                info["input_size"] = [int(inp.shape[2]), int(inp.shape[3])]
            meta = sess.get_modelmeta().custom_metadata_map or {}
            if "task" in meta:
                t = meta["task"].lower()
                info["task_type"] = {
                    "detect": TaskType.DETECTION.value,
                    "segment": TaskType.SEGMENTATION.value,
                    "classify": TaskType.CLASSIFICATION.value,
                    "pose": TaskType.POSE.value,
                    "obb": TaskType.OBB.value,
                }.get(t, TaskType.DETECTION.value)
            elif len(sess.get_outputs()) >= 2 and len(sess.get_outputs()[1].shape) == 4:
                info["task_type"] = TaskType.SEGMENTATION.value
            if "names" in meta:
                parsed = ast.literal_eval(meta["names"])
                if isinstance(parsed, dict):
                    info["class_names"] = {str(k): str(v) for k, v in parsed.items()}
                elif isinstance(parsed, list):
                    info["class_names"] = {str(i): str(v) for i, v in enumerate(parsed)}
            del sess
        except Exception:
            pass
        return info

    if "sam2" in name_lower:
        return {
            "adapter_type": AdapterType.SAM2.value,
            "task_type": TaskType.SEGMENTATION.value,
            "class_names": {},
            "input_size": [1024, 1024],
        }

    if "mobile_sam" in name_lower or "mobilesam" in name_lower:
        return {
            "adapter_type": AdapterType.MOBILE_SAM.value,
            "task_type": TaskType.SEGMENTATION.value,
            "class_names": {},
            "input_size": [1024, 1024],
        }

    # Try Ultralytics YOLO inspection first for .pt
    if suffix in {".pt", ".pth"}:
        try:
            from ultralytics import YOLO  # type: ignore

            model = YOLO(str(path))
            task_raw = str(getattr(model, "task", "detect")).lower()
            raw_names = getattr(model, "names", {}) or {}
            names = (
                {str(i): str(n) for i, n in enumerate(raw_names)}
                if isinstance(raw_names, list)
                else {str(k): str(v) for k, v in raw_names.items()}
            )
            if task_raw == "segment":
                return {
                    "adapter_type": AdapterType.YOLO_SEGMENTATION.value,
                    "task_type": TaskType.SEGMENTATION.value,
                    "class_names": names,
                    "input_size": [640, 640],
                }
            if task_raw == "detect":
                return {
                    "adapter_type": AdapterType.YOLO_DETECTION.value,
                    "task_type": TaskType.DETECTION.value,
                    "class_names": names,
                    "input_size": [640, 640],
                }
        except Exception:
            pass

    return {
        "adapter_type": AdapterType.CUSTOM_PYTORCH.value,
        "task_type": TaskType.DETECTION.value,
        "class_names": {},
        "input_size": [224, 224],
    }
