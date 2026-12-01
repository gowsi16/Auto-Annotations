"""ONNX Runtime model adapter supporting detection, segmentation, and classification ONNX models."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.annotation_types import TaskType
from app.core.exceptions import InferenceError, ModelError
from app.core.logging_config import get_logger
from app.modules.model_adapters.base import (
    AdapterType,
    BaseModelAdapter,
    ModelCapabilities,
    RawPrediction,
)

logger = get_logger("modules.model_adapters.onnx")


class OnnxModelAdapter(BaseModelAdapter):
    """Universal ONNX Runtime inference adapter with Ultralytics metadata & custom schema support."""

    adapter_type = AdapterType.ONNX

    def __init__(self, weights_path: Path, config: dict[str, Any] | None = None) -> None:
        super().__init__(weights_path, config)
        self._session: Any = None
        self._input_name: str = ""
        self._input_shape: tuple[int, int] = (640, 640)
        self._names: dict[int, str] = {}
        self._task: TaskType = TaskType.DETECTION
        self._provider: str = "CPUExecutionProvider"

    def load(self) -> None:
        if not self.weights_path.exists():
            raise ModelError(f"ONNX weights not found: {self.weights_path}")
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise ModelError("onnxruntime package is not installed.") from exc

        try:
            available = ort.get_available_providers()
            req_dev = str(self.config.get("device", "auto")).lower()
            providers = ["CPUExecutionProvider"]
            if req_dev in {"auto", "cuda"} and "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            elif req_dev in {"auto", "dml", "directml"} and "DmlExecutionProvider" in available:
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"]

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(self.weights_path), sess_options=sess_opts, providers=providers)
            self._session = session
            self._provider = session.get_providers()[0]

            inp = session.get_inputs()[0]
            self._input_name = inp.name
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int) and shape[2] > 0:
                self._input_shape = (int(shape[2]), int(shape[3]))
            else:
                cfg_size = self.config.get("input_size", [640, 640])
                self._input_shape = (int(cfg_size[0]), int(cfg_size[1]))

            # Inspect ONNX custom metadata (e.g., Ultralytics exported ONNX)
            meta = session.get_modelmeta().custom_metadata_map or {}
            self._names = self._resolve_class_names(meta)
            self._task = self._resolve_task(meta, session.get_outputs())
            self._loaded = True
            logger.info(
                "Loaded ONNX '%s' task=%s input=%s provider=%s classes=%d",
                self.weights_path.name,
                self._task.value,
                self._input_shape,
                self._provider,
                len(self._names),
            )
        except Exception as exc:
            raise ModelError(f"Failed loading ONNX model '{self.weights_path.name}': {exc}") from exc

    def _resolve_class_names(self, meta: dict[str, str]) -> dict[int, str]:
        cfg_names = self.config.get("class_names")
        if isinstance(cfg_names, dict):
            return {int(k): str(v) for k, v in cfg_names.items()}
        if isinstance(cfg_names, list):
            return {i: str(v) for i, v in enumerate(cfg_names)}

        raw_names = meta.get("names")
        if raw_names:
            try:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
                if isinstance(parsed, list):
                    return {i: str(v) for i, v in enumerate(parsed)}
            except Exception:
                pass
        return {}

    def _resolve_task(self, meta: dict[str, str], outputs: list[Any]) -> TaskType:
        cfg_task = self.config.get("task_type")
        if cfg_task:
            return TaskType(str(cfg_task))
        meta_task = str(meta.get("task", "")).lower()
        if meta_task == "segment":
            return TaskType.SEGMENTATION
        if meta_task == "classify":
            return TaskType.CLASSIFICATION
        if meta_task == "pose":
            return TaskType.POSE
        if meta_task == "obb":
            return TaskType.OBB
        if len(outputs) >= 2:
            # Heuristic: 2 outputs often indicate YOLO segmentation (dets + mask protos)
            out1_shape = outputs[1].shape
            if len(out1_shape) == 4:
                return TaskType.SEGMENTATION
        if len(outputs) == 1 and len(outputs[0].shape) == 2:
            return TaskType.CLASSIFICATION
        return TaskType.DETECTION

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            supported_tasks=[self._task],
            class_names=dict(self._names),
            supports_prompts=False,
            supports_batch=False,
            input_size=self._input_shape,
            framework="onnxruntime",
            device=self._provider,
        )

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[RawPrediction]:
        if not self._loaded or self._session is None:
            self.load()

        conf_thresh = float(kwargs.get("conf", self.config.get("conf", 0.25)))
        iou_thresh = float(kwargs.get("iou", self.config.get("iou", 0.45)))

        h0, w0 = image.shape[:2]
        in_h, in_w = self._input_shape
        tensor, scale, pad_x, pad_y = _letterbox_preprocess(image, (in_h, in_w))

        try:
            outputs = self._session.run(None, {self._input_name: tensor})
        except Exception as exc:
            raise InferenceError(f"ONNX Runtime inference failed: {exc}") from exc

        if self._task == TaskType.CLASSIFICATION:
            return self._decode_classification(outputs[0])

        if self._task == TaskType.OBB:
            return self._decode_yolo_obb(
                outputs[0],
                orig_shape=(h0, w0),
                scale=scale,
                pad=(pad_x, pad_y),
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
            )

        if self._task == TaskType.SEGMENTATION and len(outputs) >= 2:
            return self._decode_yolo_segmentation(
                outputs[0],
                outputs[1],
                orig_shape=(h0, w0),
                input_shape=(in_h, in_w),
                scale=scale,
                pad=(pad_x, pad_y),
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
            )

        return self._decode_yolo_detection(
            outputs[0],
            orig_shape=(h0, w0),
            scale=scale,
            pad=(pad_x, pad_y),
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
        )

    def _decode_classification(self, logits: np.ndarray) -> list[RawPrediction]:
        vec = np.asarray(logits).reshape(-1).astype(np.float32)
        exps = np.exp(vec - np.max(vec))
        probs = exps / np.sum(exps)
        cid = int(np.argmax(probs))
        cname = self._names.get(cid, f"class_{cid}")
        return [
            RawPrediction(
                class_id=cid,
                class_name=cname,
                confidence=float(probs[cid]),
                task_type=TaskType.CLASSIFICATION,
            )
        ]

    def _decode_yolo_detection(
        self,
        raw_out: np.ndarray,
        orig_shape: tuple[int, int],
        scale: float,
        pad: tuple[float, float],
        conf_thresh: float,
        iou_thresh: float,
    ) -> list[RawPrediction]:
        arr = np.asarray(raw_out)
        if arr.ndim == 3:
            arr = arr[0]

        # Case A: End-to-end exported ONNX shape (N, 6): [x1, y1, x2, y2, conf, cls]
        if arr.ndim == 2 and arr.shape[1] == 6:
            return self._decode_end2end_boxes(arr, orig_shape, scale, pad, conf_thresh, task=TaskType.DETECTION)

        # Case B: Standard Ultralytics ONNX shape (4 + C, N) -> transpose to (N, 4 + C)
        if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
            arr = arr.T

        if arr.ndim != 2 or arr.shape[1] < 5:
            return []

        boxes_xywh = arr[:, :4]
        scores_mat = arr[:, 4:]
        class_ids = np.argmax(scores_mat, axis=1)
        confidences = scores_mat[np.arange(len(arr)), class_ids]

        mask = confidences >= conf_thresh
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        xyxy = _xywh_to_xyxy_unpadded(boxes_xywh, scale, pad, orig_shape)
        keep = _class_aware_nms(xyxy, confidences, class_ids, iou_thresh)

        preds: list[RawPrediction] = []
        for idx in keep:
            cid = int(class_ids[idx])
            preds.append(
                RawPrediction(
                    class_id=cid,
                    class_name=self._names.get(cid, f"class_{cid}"),
                    confidence=float(confidences[idx]),
                    bbox=[float(v) for v in xyxy[idx]],
                    task_type=TaskType.DETECTION,
                )
            )
        return preds

    def _decode_yolo_obb(
        self,
        raw_out: np.ndarray,
        orig_shape: tuple[int, int],
        scale: float,
        pad: tuple[float, float],
        conf_thresh: float,
        iou_thresh: float,
    ) -> list[RawPrediction]:
        arr = np.asarray(raw_out)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
            arr = arr.T
        # Standard Ultralytics OBB format: [xc, yc, w, h, cls0..clsN, angle]
        if arr.ndim != 2 or arr.shape[1] < 6:
            return []

        nc = arr.shape[1] - 5
        boxes_xywh = arr[:, :4]
        scores_mat = arr[:, 4 : 4 + nc]
        angles = arr[:, 4 + nc]
        cids = np.argmax(scores_mat, axis=1)
        confs = scores_mat[np.arange(len(arr)), cids]
        mask = confs >= conf_thresh
        if not np.any(mask):
            return []

        xywh_f = boxes_xywh[mask]
        confs_f = confs[mask]
        cids_f = cids[mask]
        ang_f = angles[mask]
        xyxy = _xywh_to_xyxy_unpadded(xywh_f, scale, pad, orig_shape)
        keep = _class_aware_nms(xyxy, confs_f, cids_f, iou_thresh)
        px, py = pad

        preds: list[RawPrediction] = []
        for idx in keep:
            cid = int(cids_f[idx])
            xc = float((xywh_f[idx, 0] - px) / max(scale, 1e-6))
            yc = float((xywh_f[idx, 1] - py) / max(scale, 1e-6))
            bw = float(xywh_f[idx, 2] / max(scale, 1e-6))
            bh = float(xywh_f[idx, 3] / max(scale, 1e-6))
            preds.append(
                RawPrediction(
                    class_id=cid,
                    class_name=self._names.get(cid, f"class_{cid}"),
                    confidence=float(confs_f[idx]),
                    bbox=[float(v) for v in xyxy[idx]],
                    obb=[round(xc, 2), round(yc, 2), round(bw, 2), round(bh, 2), round(float(ang_f[idx]), 4)],
                    task_type=TaskType.OBB,
                )
            )
        return preds

    def _decode_yolo_segmentation(
        self,
        det_out: np.ndarray,
        proto_out: np.ndarray,
        orig_shape: tuple[int, int],
        input_shape: tuple[int, int],
        scale: float,
        pad: tuple[float, float],
        conf_thresh: float,
        iou_thresh: float,
    ) -> list[RawPrediction]:
        arr = np.asarray(det_out)
        if arr.ndim == 3:
            arr = arr[0]

        protos = np.asarray(proto_out)
        if protos.ndim == 4:
            protos = protos[0]  # (nm, mh, mw)
        nm, mh, mw = protos.shape

        # End-to-end seg ONNX (N, 6 + nm) vs classic (4 + C + nm, N)
        if arr.ndim == 2 and arr.shape[1] == 6 + nm:
            rows = arr[arr[:, 4] >= conf_thresh]
            if len(rows) == 0:
                return []
            xyxy = _clip_xyxy_unpadded(rows[:, :4], scale, pad, orig_shape)
            confs = rows[:, 4]
            cids = rows[:, 5].astype(int)
            mask_coeffs = rows[:, 6:]
            keep = list(range(len(rows)))
        else:
            if arr.shape[0] < arr.shape[1]:
                arr = arr.T
            nc = arr.shape[1] - 4 - nm
            if nc <= 0:
                return []
            boxes_xywh = arr[:, :4]
            cls_scores = arr[:, 4 : 4 + nc]
            coeff_all = arr[:, 4 + nc :]
            cids = np.argmax(cls_scores, axis=1)
            confs = cls_scores[np.arange(len(arr)), cids]
            valid = confs >= conf_thresh
            if not np.any(valid):
                return []
            xyxy = _xywh_to_xyxy_unpadded(boxes_xywh[valid], scale, pad, orig_shape)
            confs = confs[valid]
            cids = cids[valid]
            mask_coeffs = coeff_all[valid]
            keep = _class_aware_nms(xyxy, confs, cids, iou_thresh)

        h0, w0 = orig_shape
        in_h, in_w = input_shape
        pad_x, pad_y = pad
        preds: list[RawPrediction] = []
        protos_flat = protos.reshape(nm, -1)

        for idx in keep:
            cid = int(cids[idx])
            box = xyxy[idx]
            coeffs = mask_coeffs[idx]
            raw_mask = 1.0 / (1.0 + np.exp(-np.clip(coeffs @ protos_flat, -40.0, 40.0)))
            raw_mask = raw_mask.reshape(mh, mw)
            up_mask = cv2.resize(raw_mask, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            x_start = max(0, int(round(pad_x)))
            y_start = max(0, int(round(pad_y)))
            x_end = max(x_start + 1, int(round(in_w - pad_x)))
            y_end = max(y_start + 1, int(round(in_h - pad_y)))
            cropped = up_mask[y_start:y_end, x_start:x_end]
            full_mask = cv2.resize(cropped, (w0, h0), interpolation=cv2.INTER_LINEAR)

            bin_mask = (full_mask > 0.5).astype(np.uint8)
            bx1, by1, bx2, by2 = [int(round(v)) for v in box]
            roi_mask = np.zeros_like(bin_mask)
            roi_mask[max(0, by1) : min(h0, by2), max(0, bx1) : min(w0, bx2)] = bin_mask[
                max(0, by1) : min(h0, by2), max(0, bx1) : min(w0, bx2)
            ]
            polygon = _mask_to_polygon(roi_mask)
            preds.append(
                RawPrediction(
                    class_id=cid,
                    class_name=self._names.get(cid, f"class_{cid}"),
                    confidence=float(confs[idx]),
                    bbox=[float(v) for v in box],
                    polygon=polygon,
                    task_type=TaskType.SEGMENTATION,
                )
            )
        return preds

    def _decode_end2end_boxes(
        self,
        arr: np.ndarray,
        orig_shape: tuple[int, int],
        scale: float,
        pad: tuple[float, float],
        conf_thresh: float,
        task: TaskType,
    ) -> list[RawPrediction]:
        rows = arr[arr[:, 4] >= conf_thresh]
        if len(rows) == 0:
            return []
        xyxy = _clip_xyxy_unpadded(rows[:, :4], scale, pad, orig_shape)
        preds: list[RawPrediction] = []
        for row, box in zip(rows, xyxy):
            cid = int(row[5])
            preds.append(
                RawPrediction(
                    class_id=cid,
                    class_name=self._names.get(cid, f"class_{cid}"),
                    confidence=float(row[4]),
                    bbox=[float(v) for v in box],
                    task_type=task,
                )
            )
        return preds

    def unload(self) -> None:
        self._session = None
        self._loaded = False
        self._release_python_and_torch_memory()
        logger.info("Unloaded ONNX model '%s'", self.weights_path.name)


def _letterbox_preprocess(image: np.ndarray, target_hw: tuple[int, int]) -> tuple[np.ndarray, float, float, float]:
    h0, w0 = image.shape[:2]
    th, tw = target_hw
    scale = min(tw / max(1, w0), th / max(1, h0))
    new_w, new_h = int(round(w0 * scale)), int(round(h0 * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (tw - new_w) / 2.0
    pad_h = (th - new_h) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    nchw = np.transpose(rgb, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(nchw), scale, pad_w, pad_h


def _clip_xyxy_unpadded(boxes: np.ndarray, scale: float, pad: tuple[float, float], orig_shape: tuple[int, int]) -> np.ndarray:
    h0, w0 = orig_shape
    px, py = pad
    out = boxes.copy().astype(np.float32)
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - px) / max(scale, 1e-6), 0, w0)
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - py) / max(scale, 1e-6), 0, h0)
    return out


def _xywh_to_xyxy_unpadded(xywh: np.ndarray, scale: float, pad: tuple[float, float], orig_shape: tuple[int, int]) -> np.ndarray:
    xyxy = np.empty_like(xywh, dtype=np.float32)
    xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2.0
    xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2.0
    xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2.0
    xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2.0
    return _clip_xyxy_unpadded(xyxy, scale, pad, orig_shape)


def _class_aware_nms(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    keep_all: list[int] = []
    for cid in np.unique(class_ids):
        idxs = np.where(class_ids == cid)[0]
        b = boxes[idxs]
        s = scores[idxs]
        order = np.argsort(-s)
        while len(order) > 0:
            i = order[0]
            keep_all.append(int(idxs[i]))
            if len(order) == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(b[i, 0], b[rest, 0])
            yy1 = np.maximum(b[i, 1], b[rest, 1])
            xx2 = np.minimum(b[i, 2], b[rest, 2])
            yy2 = np.minimum(b[i, 3], b[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = np.maximum(0.0, b[i, 2] - b[i, 0]) * np.maximum(0.0, b[i, 3] - b[i, 1])
            area_r = np.maximum(0.0, b[rest, 2] - b[rest, 0]) * np.maximum(0.0, b[rest, 3] - b[rest, 1])
            iou = inter / np.maximum(area_i + area_r - inter, 1e-6)
            order = rest[iou <= iou_thresh]
    keep_all.sort(key=lambda idx: float(scores[idx]), reverse=True)
    return keep_all


def _mask_to_polygon(mask: np.ndarray, simplify_eps: float = 1.5) -> list[list[list[float]]] | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 4.0:
        return None
    approx = cv2.approxPolyDP(largest, simplify_eps, True)
    pts = approx.reshape(-1, 2)
    if len(pts) < 3:
        return None
    return [[[round(float(x), 2), round(float(y), 2)] for x, y in pts]]
