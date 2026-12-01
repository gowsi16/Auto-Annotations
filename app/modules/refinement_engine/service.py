"""Refines bounding boxes or point prompts into segmentation polygons and disk masks via SAM2/MobileSAM."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np

from app.core.annotation_types import NormalizedAnnotation, TaskType
from app.core.config import AppConfig
from app.core.exceptions import ModelError
from app.core.logging_config import get_logger
from app.database.models import AnnotationRecord, ImageRecord
from app.modules.model_adapters.base import AdapterType, BaseModelAdapter
from app.modules.model_adapters.factory import ModelAdapterFactory
from app.modules.model_registry.service import ModelRegistry
from app.utils.image_utils import load_image_bgr

logger = get_logger("modules.refinement_engine")


class RefinementEngine:
    """Manages promptable SAM2 / MobileSAM adapters with memory-safe lifecycle."""

    def __init__(self, app_config: AppConfig, model_registry: ModelRegistry) -> None:
        self.app_config = app_config
        self.registry = model_registry
        self._lock = threading.RLock()
        self._active_sam_id: str | None = None
        self._active_adapter: BaseModelAdapter | None = None

    def _get_adapter(self, model_id: str | None = None) -> BaseModelAdapter:
        with self._lock:
            target_id = model_id or self._find_default_sam_model_id()
            if target_id is None:
                raise ModelError("No SAM2 or MobileSAM model is registered.")

            if self._active_sam_id == target_id and self._active_adapter is not None and self._active_adapter.is_loaded:
                return self._active_adapter

            self.unload()
            rec = self.registry.get_model(target_id)
            if rec.adapter_type not in {AdapterType.SAM2.value, AdapterType.MOBILE_SAM.value}:
                raise ModelError(f"Model '{rec.name}' ({rec.adapter_type}) is not a SAM refinement model.")

            cfg = dict(rec.config)
            cfg.setdefault("device", self.app_config.default_device)
            adapter = ModelAdapterFactory.create(rec.adapter_type, Path(rec.weights_path), cfg)
            adapter.load()
            self._active_sam_id = target_id
            self._active_adapter = adapter
            return adapter

    def _find_default_sam_model_id(self) -> str | None:
        for m in self.registry.list_models():
            if m.adapter_type in {AdapterType.SAM2.value, AdapterType.MOBILE_SAM.value} and m.is_available:
                return m.id
        return None

    def unload(self) -> None:
        with self._lock:
            if self._active_adapter is not None:
                try:
                    self._active_adapter.unload()
                except Exception as exc:
                    logger.warning("Error unloading SAM adapter: %s", exc)
            self._active_adapter = None
            self._active_sam_id = None

    def save_mask_png(
        self,
        binary_mask: np.ndarray,
        project_id: str,
        image_id: str,
        annotation_id: str,
        bgr_color: tuple[int, int, int] = (56, 189, 248),
    ) -> str:
        """Save an RGBA mask overlay PNG on disk outside SQLite and return its path."""
        out_dir = self.app_config.masks_dir / project_id / image_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{annotation_id}.png"

        h, w = binary_mask.shape[:2]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        fg = binary_mask > 0
        # OpenCV expects BGRA for imencode PNG
        rgba[fg, 0] = bgr_color[2]
        rgba[fg, 1] = bgr_color[1]
        rgba[fg, 2] = bgr_color[0]
        rgba[fg, 3] = 160
        ok, buf = cv2.imencode(".png", rgba)
        if ok:
            buf.tofile(str(out_path))
            return str(out_path)
        return ""

    def refine_annotations_on_image(
        self,
        image_bgr: np.ndarray,
        project_id: str,
        image_id: str,
        annotations: list[AnnotationRecord],
        sam_model_id: str,
        simplify_epsilon: float = 1.5,
        save_masks: bool = True,
    ) -> int:
        """Refine bounding-box annotations into polygons + disk masks in-place on records."""
        targets = [a for a in annotations if a.bbox and len(a.bbox) == 4 and not a.is_deleted]
        if not targets:
            return 0

        adapter = self._get_adapter(sam_model_id)
        refined_count = 0
        bboxes = [a.bbox for a in targets if a.bbox is not None]

        # Run SAM per box or small group to keep peak RAM bounded
        for ann, box in zip(targets, bboxes):
            preds = adapter.predict(image_bgr, bboxes=[box], simplify_epsilon=simplify_epsilon)
            if not preds:
                continue
            pred = preds[0]
            if pred.polygon:
                ann.polygon = pred.polygon
                ann.task_type = TaskType.SEGMENTATION.value
                if save_masks and pred.mask is not None:
                    ann.mask_path = self.save_mask_png(pred.mask, project_id, image_id, ann.id)
                refined_count += 1
        return refined_count

    def refine_annotation_record(
        self,
        image_rec: ImageRecord,
        ann: AnnotationRecord,
        sam_model_id: str | None = None,
    ) -> tuple[list[list[list[float]]], str] | None:
        """Refine a single annotation bounding box into a polygon and saved mask PNG."""
        if not ann.bbox or len(ann.bbox) != 4:
            return None
        bgr = load_image_bgr(Path(image_rec.file_path))
        if bgr is None:
            return None
        adapter = self._get_adapter(sam_model_id)
        preds = adapter.predict(bgr, bboxes=[ann.bbox])
        if not preds or not preds[0].polygon:
            return None
        mask_path = ""
        if preds[0].mask is not None:
            mask_path = self.save_mask_png(preds[0].mask, image_rec.project_id, image_rec.id, ann.id)
        return preds[0].polygon, mask_path

    def segment_from_point(
        self,
        image_rec: ImageRecord,
        point: tuple[float, float],
        sam_model_id: str | None = None,
    ) -> tuple[list[float], list[list[list[float]]], str] | None:
        """Generate bbox, polygon, and mask PNG from a single interactive click prompt."""
        bgr = load_image_bgr(Path(image_rec.file_path))
        if bgr is None:
            return None
        adapter = self._get_adapter(sam_model_id)
        preds = adapter.predict(bgr, points=[[point[0], point[1]]], labels=[1])
        if not preds or not preds[0].polygon or not preds[0].bbox:
            return None
        pred = preds[0]
        from app.core.annotation_types import new_uuid

        tmp_id = new_uuid()
        mask_path = ""
        if pred.mask is not None:
            mask_path = self.save_mask_png(pred.mask, image_rec.project_id, image_rec.id, tmp_id)
        return pred.bbox, pred.polygon, mask_path
