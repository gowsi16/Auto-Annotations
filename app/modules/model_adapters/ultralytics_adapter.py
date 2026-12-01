"""Ultralytics YOLO Detection and Segmentation model adapters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.core.annotation_types import TaskType
from app.core.exceptions import InferenceError, ModelCompatibilityError, ModelError
from app.core.logging_config import get_logger
from app.modules.model_adapters.base import (
    AdapterType,
    BaseModelAdapter,
    ModelCapabilities,
    RawPrediction,
)

logger = get_logger("modules.model_adapters.ultralytics")


def resolve_torch_device(requested: str = "auto") -> str:
    """Resolve 'auto', 'cpu', or 'cuda' safely."""
    req = (requested or "auto").lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch  # type: ignore

        if req == "cuda":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class _BaseUltralyticsAdapter(BaseModelAdapter):
    """Shared lifecycle for Ultralytics YOLO models."""

    expected_yolo_task: str
    supported_task: TaskType

    def __init__(self, weights_path: Path, config: dict[str, Any] | None = None) -> None:
        super().__init__(weights_path, config)
        self._model: Any = None
        self._names: dict[int, str] = {}
        self._device: str = "cpu"

    def load(self) -> None:
        if not self.weights_path.exists():
            raise ModelError(f"Model weights not found: {self.weights_path}")
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise ModelError("Ultralytics package is not installed.") from exc

        try:
            self._device = resolve_torch_device(str(self.config.get("device", "auto")))
            model = YOLO(str(self.weights_path), task=self.expected_yolo_task)
            actual_task = getattr(model, "task", self.expected_yolo_task)
            if actual_task != self.expected_yolo_task:
                raise ModelCompatibilityError(
                    f"Weights '{self.weights_path.name}' have Ultralytics task '{actual_task}', "
                    f"expected '{self.expected_yolo_task}'."
                )
            raw_names = getattr(model, "names", {}) or {}
            if isinstance(raw_names, list):
                self._names = {i: str(n) for i, n in enumerate(raw_names)}
            else:
                self._names = {int(k): str(v) for k, v in raw_names.items()}
            self._model = model
            self._loaded = True
            logger.info("Loaded %s (%s) on %s", self.weights_path.name, self.adapter_type.value, self._device)
        except ModelCompatibilityError:
            raise
        except Exception as exc:
            raise ModelError(f"Failed loading Ultralytics model '{self.weights_path.name}': {exc}") from exc

    def capabilities(self) -> ModelCapabilities:
        imgsz = int(self.config.get("imgsz", 640))
        return ModelCapabilities(
            supported_tasks=[self.supported_task],
            class_names=dict(self._names),
            supports_prompts=False,
            supports_batch=True,
            input_size=(imgsz, imgsz),
            framework="ultralytics",
            device=self._device,
        )

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[RawPrediction]:
        return self.predict_batch([image], **kwargs)[0]

    def predict_batch(self, images: list[np.ndarray], **kwargs: Any) -> list[list[RawPrediction]]:
        if not self._loaded or self._model is None:
            self.load()
        if not images:
            return []

        conf = float(kwargs.get("conf", self.config.get("conf", 0.25)))
        iou = float(kwargs.get("iou", self.config.get("iou", 0.45)))
        imgsz = int(kwargs.get("imgsz", self.config.get("imgsz", 640)))
        max_det = int(kwargs.get("max_det", self.config.get("max_det", 300)))

        try:
            results = self._model.predict(
                source=images,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                max_det=max_det,
                device=self._device,
                verbose=False,
            )
            return [self._extract_result(res) for res in results]
        except Exception as exc:
            raise InferenceError(f"Ultralytics inference error: {exc}") from exc

    def _extract_result(self, res: Any) -> list[RawPrediction]:
        raise NotImplementedError

    def unload(self) -> None:
        self._model = None
        self._loaded = False
        self._release_python_and_torch_memory()
        logger.info("Unloaded Ultralytics model '%s'", self.weights_path.name)


class UltralyticsDetectionAdapter(_BaseUltralyticsAdapter):
    """Adapter for Ultralytics YOLO object detection (.pt) weights."""

    adapter_type = AdapterType.YOLO_DETECTION
    expected_yolo_task = "detect"
    supported_task = TaskType.DETECTION

    def _extract_result(self, res: Any) -> list[RawPrediction]:
        preds: list[RawPrediction] = []
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return preds

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for box, score, cid in zip(xyxy_arr, conf_arr, cls_arr):
            cname = self._names.get(int(cid), f"class_{int(cid)}")
            preds.append(
                RawPrediction(
                    class_id=int(cid),
                    class_name=cname,
                    confidence=float(score),
                    bbox=[float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    task_type=TaskType.DETECTION,
                )
            )
        return preds


class UltralyticsSegmentationAdapter(_BaseUltralyticsAdapter):
    """Adapter for Ultralytics YOLO instance segmentation (.pt) weights."""

    adapter_type = AdapterType.YOLO_SEGMENTATION
    expected_yolo_task = "segment"
    supported_task = TaskType.SEGMENTATION

    def _extract_result(self, res: Any) -> list[RawPrediction]:
        preds: list[RawPrediction] = []
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return preds

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        masks = getattr(res, "masks", None)
        poly_list = getattr(masks, "xy", None) if masks is not None else None

        for idx, (box, score, cid) in enumerate(zip(xyxy_arr, conf_arr, cls_arr)):
            cname = self._names.get(int(cid), f"class_{int(cid)}")
            polygon: list[list[list[float]]] | None = None
            if poly_list is not None and idx < len(poly_list):
                pts = poly_list[idx]
                if pts is not None and len(pts) >= 3:
                    ring = [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
                    polygon = [ring]
            preds.append(
                RawPrediction(
                    class_id=int(cid),
                    class_name=cname,
                    confidence=float(score),
                    bbox=[float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    polygon=polygon,
                    task_type=TaskType.SEGMENTATION,
                )
            )
        return preds
