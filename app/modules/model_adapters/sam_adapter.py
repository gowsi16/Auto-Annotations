"""SAM2 and MobileSAM promptable segmentation adapters (supporting SAM2.1 hiera & Ultralytics checkpoints)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
from app.utils.geometry import bbox_from_polygon, binary_mask_to_polygon

logger = get_logger("modules.model_adapters.sam")


class _BaseSamAdapter(BaseModelAdapter):
    """Shared Ultralytics SAM/SAM2/SAM2.1 promptable segmentation adapter."""

    framework_label: str = "sam"

    def __init__(self, weights_path: Path, config: dict[str, Any] | None = None) -> None:
        super().__init__(weights_path, config)
        self._model: Any = None
        self._predictor: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        if not self.weights_path.exists():
            raise ModelError(f"SAM weights file not found: {self.weights_path}")
        try:
            from ultralytics import SAM  # type: ignore
        except ImportError as exc:
            raise ModelError("Ultralytics SAM support is not installed.") from exc

        self._device = resolve_torch_device(str(self.config.get("device", "auto")))
        try:
            self._model = SAM(str(self.weights_path))
            self._predictor = None
            self._loaded = True
            logger.info("Loaded %s (%s) on %s", self.weights_path.name, self.adapter_type.value, self._device)
            return
        except FileNotFoundError:
            # Support native SAM2/SAM2.1 checkpoint filenames such as sam2.1_hiera_tiny.pt / sam2.1_hiera_small.pt
            pass
        except Exception as exc:
            raise ModelError(f"Failed loading SAM model '{self.weights_path.name}': {exc}") from exc

        try:
            from ultralytics.models.sam.build import (  # type: ignore
                build_sam2_b,
                build_sam2_l,
                build_sam2_s,
                build_sam2_t,
            )
            from ultralytics.models.sam.predict import SAM2Predictor  # type: ignore

            lname = self.weights_path.name.lower()
            if "tiny" in lname or "_t." in lname:
                builder = build_sam2_t
            elif "small" in lname or "_s." in lname:
                builder = build_sam2_s
            elif "large" in lname or "_l." in lname:
                builder = build_sam2_l
            else:
                builder = build_sam2_b

            sam_module = builder(str(self.weights_path))
            sam_module = sam_module.to(self._device)
            predictor = SAM2Predictor(overrides={"save": False, "verbose": False, "device": self._device})
            predictor.setup_model(sam_module, verbose=False)
            self._model = sam_module
            self._predictor = predictor
            self._loaded = True
            logger.info("Loaded SAM2.1 hiera checkpoint '%s' on %s", self.weights_path.name, self._device)
        except Exception as exc:
            raise ModelError(f"Failed loading SAM2 checkpoint '{self.weights_path.name}': {exc}") from exc

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            supported_tasks=[TaskType.SEGMENTATION],
            class_names={0: "object"},
            supports_prompts=True,
            supports_batch=False,
            input_size=(1024, 1024),
            framework=self.framework_label,
            device=self._device,
        )

    def predict(self, image: np.ndarray, **kwargs: Any) -> list[RawPrediction]:
        if not self._loaded or self._model is None:
            self.load()

        bboxes = kwargs.get("bboxes")
        points = kwargs.get("points")
        labels = kwargs.get("labels")
        simplify_eps = float(kwargs.get("simplify_epsilon", self.config.get("polygon_simplify_epsilon", 1.5)))

        call_kwargs: dict[str, Any] = {"verbose": False}
        if bboxes is not None and len(bboxes) > 0:
            call_kwargs["bboxes"] = bboxes
        if points is not None and len(points) > 0:
            call_kwargs["points"] = points
            call_kwargs["labels"] = labels if labels is not None else [1] * len(points)

        try:
            if self._predictor is not None:
                results = self._predictor(image, **call_kwargs)
            else:
                call_kwargs["device"] = self._device
                call_kwargs["save"] = False
                results = self._model(image, **call_kwargs)
        except Exception as exc:
            raise InferenceError(f"SAM inference error: {exc}") from exc

        if not results:
            return []

        res = results[0]
        masks_obj = getattr(res, "masks", None)
        if masks_obj is None or masks_obj.data is None:
            return []

        mask_tensors = masks_obj.data.cpu().numpy()
        preds: list[RawPrediction] = []
        for idx, raw_mask in enumerate(mask_tensors):
            bin_mask = (raw_mask > 0.5).astype(np.uint8)
            polygon = binary_mask_to_polygon(bin_mask, simplify_epsilon=simplify_eps)
            if polygon is None:
                continue
            box = (
                [float(v) for v in bboxes[idx]]
                if bboxes is not None and idx < len(bboxes)
                else bbox_from_polygon(polygon)
            )
            preds.append(
                RawPrediction(
                    class_id=0,
                    class_name="object",
                    confidence=1.0,
                    bbox=box,
                    polygon=polygon,
                    mask=bin_mask,
                    task_type=TaskType.SEGMENTATION,
                )
            )
        return preds

    def unload(self) -> None:
        self._predictor = None
        self._model = None
        self._loaded = False
        self._release_python_and_torch_memory()
        logger.info("Unloaded SAM model '%s'", self.weights_path.name)


class Sam2Adapter(_BaseSamAdapter):
    """Segment Anything Model 2 / 2.1 (SAM2) adapter."""

    adapter_type = AdapterType.SAM2
    framework_label = "sam2"


class MobileSamAdapter(_BaseSamAdapter):
    """Lightweight MobileSAM adapter for CPU/low-RAM segmentation refinement."""

    adapter_type = AdapterType.MOBILE_SAM
    framework_label = "mobile_sam"
