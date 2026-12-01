"""Custom PyTorch & TorchScript model adapter."""

from __future__ import annotations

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
from app.modules.model_adapters.ultralytics_adapter import resolve_torch_device

logger = get_logger("modules.model_adapters.pytorch")


class CustomPyTorchAdapter(BaseModelAdapter):
    """Adapter for TorchScript (.pt/.pth) or serialized nn.Module PyTorch models."""

    adapter_type = AdapterType.CUSTOM_PYTORCH

    def __init__(self, weights_path: Path, config: dict[str, Any] | None = None) -> None:
        super().__init__(weights_path, config)
        self._module: Any = None
        self._device: str = "cpu"
        self._task: TaskType = TaskType.DETECTION
        self._names: dict[int, str] = {}
        self._input_size: tuple[int, int] = (224, 224)

    def load(self) -> None:
        if not self.weights_path.exists():
            raise ModelError(f"PyTorch model file not found: {self.weights_path}")
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise ModelError("PyTorch package is not installed.") from exc

        self._device = resolve_torch_device(str(self.config.get("device", "auto")))
        cfg_names = self.config.get("class_names")
        if isinstance(cfg_names, dict):
            self._names = {int(k): str(v) for k, v in cfg_names.items()}
        elif isinstance(cfg_names, list):
            self._names = {i: str(v) for i, v in enumerate(cfg_names)}

        cfg_size = self.config.get("input_size")
        if isinstance(cfg_size, (list, tuple)) and len(cfg_size) == 2:
            self._input_size = (int(cfg_size[0]), int(cfg_size[1]))

        if "task_type" in self.config:
            self._task = TaskType(str(self.config["task_type"]))

        try:
            try:
                module = torch.jit.load(str(self.weights_path), map_location=self._device)
                module.eval()
                self._module = module
                self._loaded = True
                logger.info("Loaded TorchScript model '%s' on %s", self.weights_path.name, self._device)
                return
            except Exception:
                pass

            obj = torch.load(str(self.weights_path), map_location=self._device, weights_only=False)
            if isinstance(obj, torch.nn.Module):
                obj.eval()
                if hasattr(obj, "names") and not self._names:
                    raw = getattr(obj, "names")
                    if isinstance(raw, dict):
                        self._names = {int(k): str(v) for k, v in raw.items()}
                    elif isinstance(raw, list):
                        self._names = {i: str(v) for i, v in enumerate(raw)}
                self._module = obj
                self._loaded = True
                logger.info("Loaded PyTorch nn.Module '%s' on %s", self.weights_path.name, self._device)
                return

            if isinstance(obj, dict):
                raise ModelError(
                    f"'{self.weights_path.name}' is a state/checkpoint dictionary ({list(obj.keys())[:5]}) "
                    "without a serialized TorchScript/nn.Module graph. Export to TorchScript or ONNX for inference."
                )

            raise ModelError(f"Unsupported PyTorch object type in '{self.weights_path.name}': {type(obj).__name__}")
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"Failed loading PyTorch model '{self.weights_path.name}': {exc}") from exc

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            supported_tasks=[self._task],
            class_names=dict(self._names),
            supports_prompts=False,
            supports_batch=False,
            input_size=self._input_size,
            framework="pytorch",
            device=self._device,
        )

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[RawPrediction]:
        if not self._loaded or self._module is None:
            self.load()

        import torch  # type: ignore

        conf_thresh = float(kwargs.get("conf", self.config.get("conf", 0.25)))
        mode = str(self.config.get("output_mode", "auto")).lower()
        input_format = str(self.config.get("input_format", "auto")).lower()

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if mode == "torchvision_detector" or self._task == TaskType.DETECTION:
            target_h, target_w = self._input_size
            if self.config.get("resize_input", False):
                proc = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                sx = image.shape[1] / float(target_w)
                sy = image.shape[0] / float(target_h)
            else:
                proc = rgb
                sx, sy = 1.0, 1.0
            tensor = torch.from_numpy(proc).permute(2, 0, 1).float().div(255.0).to(self._device)
            if input_format == "list_of_tensors":
                inp: Any = [tensor]
            else:
                inp = tensor.unsqueeze(0)
        else:
            target_h, target_w = self._input_size
            proc = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            arr = proc.astype(np.float32) / 255.0
            mean = np.array(self.config.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
            std = np.array(self.config.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
            arr = (arr - mean) / std
            inp = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0).to(self._device)
            sx, sy = 1.0, 1.0

        try:
            with torch.no_grad():
                try:
                    out = self._module(inp)
                except RuntimeError as rt_exc:
                    # Fallback cleanly if a torchvision detector expects list[Tensor]
                    if input_format == "auto" and isinstance(inp, torch.Tensor) and "list" in str(rt_exc).lower():
                        out = self._module([inp.squeeze(0)])
                    else:
                        raise
        except Exception as exc:
            raise InferenceError(f"PyTorch inference failed: {exc}") from exc

        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], list):
            out = out[1]

        if isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict) and "boxes" in out[0]:
            det = out[0]
            boxes = det["boxes"].detach().cpu().numpy()
            scores = det["scores"].detach().cpu().numpy()
            labels = det["labels"].detach().cpu().numpy().astype(int)
            preds: list[RawPrediction] = []
            for box, score, cid in zip(boxes, scores, labels):
                if float(score) < conf_thresh:
                    continue
                preds.append(
                    RawPrediction(
                        class_id=int(cid),
                        class_name=self._names.get(int(cid), f"class_{int(cid)}"),
                        confidence=float(score),
                        bbox=[
                            float(box[0] * sx),
                            float(box[1] * sy),
                            float(box[2] * sx),
                            float(box[3] * sy),
                        ],
                        task_type=TaskType.DETECTION,
                    )
                )
            return preds

        if hasattr(out, "detach"):
            arr = out.detach().cpu().numpy()
            if arr.ndim == 2 and arr.shape[0] == 1:
                vec = arr[0].astype(np.float32)
                exps = np.exp(vec - np.max(vec))
                probs = exps / np.sum(exps)
                cid = int(np.argmax(probs))
                return [
                    RawPrediction(
                        class_id=cid,
                        class_name=self._names.get(cid, f"class_{cid}"),
                        confidence=float(probs[cid]),
                        task_type=TaskType.CLASSIFICATION,
                    )
                ]
            if arr.ndim == 3 and arr.shape[2] >= 6:
                rows = arr[0]
                preds = []
                for r in rows:
                    if float(r[4]) < conf_thresh:
                        continue
                    cid = int(r[5])
                    preds.append(
                        RawPrediction(
                            class_id=cid,
                            class_name=self._names.get(cid, f"class_{cid}"),
                            confidence=float(r[4]),
                            bbox=[float(r[0] * sx), float(r[1] * sy), float(r[2] * sx), float(r[3] * sy)],
                            task_type=TaskType.DETECTION,
                        )
                    )
                return preds

        raise InferenceError(f"Unrecognized PyTorch model output structure: {type(out).__name__}")

    def unload(self) -> None:
        self._module = None
        self._loaded = False
        self._release_python_and_torch_memory()
        logger.info("Unloaded PyTorch model '%s'", self.weights_path.name)
