"""YOLO detection and segmentation adapters and inference engine for V2."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
from typing import Any

import numpy as np

from core.exceptions import InferenceError, ModelError
from core.geometry import binary_mask_to_polygons
from core.logging_config import get_logger
from core.types import ModelFamily, ModelPrediction, TaskType

logger = get_logger("engines.yolo")


def resolve_device(requested: str = "auto") -> str:
    """Resolve requested CPU/CUDA device safely."""
    req = (requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return req if req.startswith("cuda") else "cuda:0"
        return "cpu"
    except Exception:
        return "cpu"


def release_torch_memory() -> None:
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@dataclass(slots=True)
class YoloCapabilities:
    task_type: TaskType
    family: ModelFamily
    class_names: dict[int, str]
    default_imgsz: int = 640
    device: str = "cpu"


@dataclass(slots=True)
class YoloInferenceResult:
    image_index: int
    predictions: list[ModelPrediction] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class _BaseYoloAdapter:
    """Shared lifecycle for Ultralytics YOLO detection and segmentation models."""

    expected_yolo_task: str
    task_type: TaskType
    family: ModelFamily

    def __init__(self, weights_path: Path, version: str = "1.0", device: str = "auto", imgsz: int = 640) -> None:
        self.weights_path = Path(weights_path)
        self.version = version
        self.requested_device = device
        self.default_imgsz = int(imgsz)
        self._device = "cpu"
        self._model: Any = None
        self._names: dict[int, str] = {}
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    def load(self) -> None:
        if not self.weights_path.is_file():
            raise ModelError(f"YOLO checkpoint not found: {self.weights_path}")
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise ModelError("Ultralytics package is required for YOLO inference.") from exc

        try:
            self._device = resolve_device(self.requested_device)
            model = YOLO(str(self.weights_path), task=self.expected_yolo_task)
            actual = str(getattr(model, "task", self.expected_yolo_task)).lower()
            if actual != self.expected_yolo_task:
                raise ModelError(
                    f"Checkpoint '{self.weights_path.name}' has task '{actual}', expected '{self.expected_yolo_task}'."
                )
            raw_names = getattr(model, "names", {}) or {}
            if isinstance(raw_names, list):
                self._names = {i: str(n) for i, n in enumerate(raw_names)}
            else:
                self._names = {int(k): str(v) for k, v in raw_names.items()}
            self._model = model
            self._loaded = True
            logger.info("Loaded YOLO %s (%s) on %s", self.weights_path.name, self.expected_yolo_task, self._device)
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"Failed loading YOLO weights '{self.weights_path.name}': {exc}") from exc

    def capabilities(self) -> YoloCapabilities:
        if not self.is_loaded:
            self.load()
        return YoloCapabilities(
            task_type=self.task_type,
            family=self.family,
            class_names=dict(self._names),
            default_imgsz=self.default_imgsz,
            device=self._device,
        )

    def predict_batch(
        self,
        images_bgr: list[np.ndarray],
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int | None = None,
        max_det: int = 300,
    ) -> list[YoloInferenceResult]:
        if not self.is_loaded:
            self.load()
        if not images_bgr:
            return []
        eff_imgsz = int(imgsz or self.default_imgsz)
        try:
            results = self._model.predict(
                source=images_bgr,
                conf=float(conf),
                iou=float(iou),
                imgsz=eff_imgsz,
                max_det=int(max_det),
                device=self._device,
                retina_masks=(self.task_type == TaskType.SEGMENTATION),
                verbose=False,
            )
            outputs: list[YoloInferenceResult] = []
            for idx, res in enumerate(results):
                preds = self._extract_predictions(res, conf=float(conf), iou=float(iou), imgsz=eff_imgsz)
                outputs.append(
                    YoloInferenceResult(
                        image_index=idx,
                        predictions=preds,
                        metadata={
                            "model_name": self.weights_path.stem,
                            "model_version": self.version,
                            "weights_path": str(self.weights_path),
                            "task_type": self.task_type.value,
                            "imgsz": eff_imgsz,
                            "conf": float(conf),
                            "iou": float(iou),
                            "device": self._device,
                            "count": len(preds),
                        },
                    )
                )
            return outputs
        except Exception as exc:
            raise InferenceError(f"YOLO inference failed: {exc}") from exc

    def predict(self, image_bgr: np.ndarray, **kwargs: Any) -> YoloInferenceResult:
        return self.predict_batch([image_bgr], **kwargs)[0]

    def _extract_predictions(self, res: Any, *, conf: float, iou: float, imgsz: int) -> list[ModelPrediction]:
        raise NotImplementedError

    def unload(self) -> None:
        self._model = None
        self._loaded = False
        release_torch_memory()


class YoloDetectionAdapter(_BaseYoloAdapter):
    """YOLO object detection adapter (boxes + classes + confidences)."""

    expected_yolo_task = "detect"
    task_type = TaskType.DETECTION
    family = ModelFamily.YOLO_DETECTION

    def _extract_predictions(self, res: Any, *, conf: float, iou: float, imgsz: int) -> list[ModelPrediction]:
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        preds: list[ModelPrediction] = []
        for box, score, cid in zip(xyxy_arr, conf_arr, cls_arr):
            cname = self._names.get(int(cid), f"class_{int(cid)}")
            preds.append(
                ModelPrediction(
                    class_id=int(cid),
                    class_name=cname,
                    confidence=float(score),
                    bbox=[round(float(v), 2) for v in box[:4]],
                    task_type=TaskType.DETECTION,
                    model_name=self.weights_path.stem,
                    model_version=self.version,
                    metadata={"imgsz": imgsz, "conf_threshold": conf, "iou_threshold": iou, "device": self._device},
                )
            )
        return preds


class YoloSegmentationAdapter(_BaseYoloAdapter):
    """YOLO instance segmentation adapter (boxes + binary masks + polygons + classes)."""

    expected_yolo_task = "segment"
    task_type = TaskType.SEGMENTATION
    family = ModelFamily.YOLO_SEGMENTATION

    def _extract_predictions(self, res: Any, *, conf: float, iou: float, imgsz: int) -> list[ModelPrediction]:
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        masks_obj = getattr(res, "masks", None)
        mask_data = masks_obj.data.cpu().numpy() if masks_obj is not None and getattr(masks_obj, "data", None) is not None else None
        poly_xy = getattr(masks_obj, "xy", None) if masks_obj is not None else None

        orig_h, orig_w = res.orig_shape[:2] if hasattr(res, "orig_shape") else (0, 0)
        preds: list[ModelPrediction] = []
        for idx, (box, score, cid) in enumerate(zip(xyxy_arr, conf_arr, cls_arr)):
            cname = self._names.get(int(cid), f"class_{int(cid)}")
            bin_mask: np.ndarray | None = None
            polygon: list[list[list[float]]] | None = None

            if mask_data is not None and idx < len(mask_data):
                raw_mask = mask_data[idx]
                bin_mask = (raw_mask > 0.5).astype(np.uint8)
                if orig_h > 0 and orig_w > 0 and bin_mask.shape[:2] != (orig_h, orig_w):
                    import cv2

                    bin_mask = cv2.resize(bin_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                polygon = binary_mask_to_polygons(bin_mask, simplify_epsilon=1.5)

            if polygon is None and poly_xy is not None and idx < len(poly_xy):
                pts = poly_xy[idx]
                if pts is not None and len(pts) >= 3:
                    polygon = [[[round(float(x), 2), round(float(y), 2)] for x, y in pts]]

            preds.append(
                ModelPrediction(
                    class_id=int(cid),
                    class_name=cname,
                    confidence=float(score),
                    bbox=[round(float(v), 2) for v in box[:4]],
                    polygon=polygon,
                    mask=bin_mask,
                    task_type=TaskType.SEGMENTATION,
                    model_name=self.weights_path.stem,
                    model_version=self.version,
                    metadata={"imgsz": imgsz, "conf_threshold": conf, "iou_threshold": iou, "device": self._device},
                )
            )
        return preds


class YoloEngine:
    """Manages active YOLO detection or segmentation adapter with single-model memory safety."""

    def __init__(self) -> None:
        self._active_key: tuple[str, str, str] | None = None
        self._active_adapter: _BaseYoloAdapter | None = None

    def get_adapter(
        self,
        weights_path: Path,
        *,
        task_type: str = TaskType.SEGMENTATION.value,
        version: str = "1.0",
        device: str = "auto",
        imgsz: int = 640,
    ) -> _BaseYoloAdapter:
        key = (str(Path(weights_path).resolve()), task_type, device)
        if self._active_key == key and self._active_adapter is not None and self._active_adapter.is_loaded:
            return self._active_adapter
        self.unload()
        adapter: _BaseYoloAdapter
        if task_type == TaskType.DETECTION.value:
            adapter = YoloDetectionAdapter(weights_path, version=version, device=device, imgsz=imgsz)
        elif task_type == TaskType.SEGMENTATION.value:
            adapter = YoloSegmentationAdapter(weights_path, version=version, device=device, imgsz=imgsz)
        else:
            raise ModelError(f"Unsupported YOLO task type: {task_type}")
        adapter.load()
        self._active_key = key
        self._active_adapter = adapter
        return adapter

    def predict_batch(
        self,
        weights_path: Path,
        images_bgr: list[np.ndarray],
        *,
        task_type: str = TaskType.SEGMENTATION.value,
        version: str = "1.0",
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
        max_det: int = 300,
    ) -> list[YoloInferenceResult]:
        adapter = self.get_adapter(weights_path, task_type=task_type, version=version, device=device, imgsz=imgsz)
        return adapter.predict_batch(images_bgr, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det)

    def unload(self) -> None:
        if self._active_adapter is not None:
            self._active_adapter.unload()
        self._active_adapter = None
        self._active_key = None
