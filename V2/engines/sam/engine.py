"""SAM2 / MobileSAM promptable mask refinement engine with quality gating for V2."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.exceptions import InferenceError, ModelError
from core.geometry import (
    bbox_from_polygon,
    binary_mask_to_polygons,
    compute_mask_iou,
    mask_quality_metrics,
    polygon_to_binary_mask,
)
from core.logging_config import get_logger
from core.types import ModelPrediction, TaskType
from engines.yolo.engine import release_torch_memory, resolve_device

logger = get_logger("engines.sam")


@dataclass(slots=True)
class SamRefinementCriteria:
    """Configurable acceptance thresholds ensuring SAM never degrades good YOLO masks."""

    min_area_px: float = 16.0
    min_box_iou: float = 0.30
    min_yolo_sam_mask_iou: float = 0.35
    min_quality_score: float = 0.35
    max_yolo_quality_margin: float = 0.08
    simplify_epsilon: float = 1.5
    prompt_mode: str = "box"  # "box", "box_plus_point", or "point"


@dataclass(slots=True)
class SamRefinedProposal:
    """Output of SAM refinement for a single YOLO proposal (never drops class mapping)."""

    yolo_prediction: ModelPrediction
    accepted_over_yolo: bool
    sam_confidence: float
    bbox: list[float] | None
    polygon: list[list[list[float]]] | None
    mask: np.ndarray | None
    quality_metrics: dict[str, Any] = field(default_factory=dict)
    yolo_vs_sam_mask_iou: float | None = None
    fallback_reason: str = ""
    needs_review: bool = False


class SamEngine:
    """Promptable SAM2 / SAM2.1 / MobileSAM adapter and YOLO-to-SAM refinement coordinator."""

    def __init__(self, device: str = "auto", imgsz: int = 1024) -> None:
        self.requested_device = device
        self.imgsz = int(imgsz)
        self._device = "cpu"
        self._weights_path: Path | None = None
        self._model: Any = None
        self._predictor: Any = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self._model is not None

    def load(self, weights_path: Path) -> None:
        resolved = Path(weights_path).expanduser().resolve()
        if self._loaded and self._weights_path == resolved and self._model is not None:
            return
        self.unload()
        if not resolved.is_file():
            raise ModelError(f"SAM checkpoint not found: {resolved}")

        try:
            from ultralytics import SAM  # type: ignore
        except ImportError as exc:
            raise ModelError("Ultralytics SAM support is not installed.") from exc

        self._device = resolve_device(self.requested_device)
        try:
            self._model = SAM(str(resolved))
            self._predictor = None
            self._weights_path = resolved
            self._loaded = True
            logger.info("Loaded SAM model '%s' on %s", resolved.name, self._device)
            return
        except FileNotFoundError:
            pass
        except Exception as exc:
            raise ModelError(f"Failed loading SAM checkpoint '{resolved.name}': {exc}") from exc

        try:
            from ultralytics.models.sam.build import (  # type: ignore
                build_sam2_b,
                build_sam2_l,
                build_sam2_s,
                build_sam2_t,
            )
            from ultralytics.models.sam.predict import SAM2Predictor  # type: ignore

            lname = resolved.name.lower()
            if "tiny" in lname or "_t." in lname:
                builder = build_sam2_t
            elif "small" in lname or "_s." in lname:
                builder = build_sam2_s
            elif "large" in lname or "_l." in lname:
                builder = build_sam2_l
            else:
                builder = build_sam2_b

            sam_module = builder(str(resolved)).to(self._device)
            predictor = SAM2Predictor(
                overrides={
                    "save": False,
                    "verbose": False,
                    "device": self._device,
                    "imgsz": self.imgsz,
                    "task": "segment",
                    "retina_masks": True,
                }
            )
            predictor.setup_model(sam_module, verbose=False)
            self._model = sam_module
            self._predictor = predictor
            self._weights_path = resolved
            self._loaded = True
            logger.info("Loaded SAM2.1 hiera checkpoint '%s' on %s (imgsz=%d)", resolved.name, self._device, self.imgsz)
        except Exception as exc:
            raise ModelError(f"Failed loading SAM2.1 checkpoint '{resolved.name}': {exc}") from exc

    def predict_raw(
        self,
        weights_path: Path,
        image_bgr: np.ndarray,
        *,
        bboxes: list[list[float]] | None = None,
        points: list[list[float]] | None = None,
        labels: list[int] | None = None,
    ) -> list[tuple[np.ndarray, float]]:
        """Run raw SAM prompt inference and return `(binary_mask, sam_confidence)` pairs."""
        self.load(weights_path)
        call_kwargs: dict[str, Any] = {"verbose": False}
        if bboxes:
            call_kwargs["bboxes"] = bboxes
        if points:
            call_kwargs["points"] = points
            call_kwargs["labels"] = labels if labels is not None else [1] * len(points)
        if "bboxes" not in call_kwargs and "points" not in call_kwargs:
            return []

        try:
            if self._predictor is not None:
                results = self._predictor(image_bgr, **call_kwargs)
            else:
                call_kwargs["device"] = self._device
                call_kwargs["save"] = False
                call_kwargs["retina_masks"] = True
                results = self._model(image_bgr, **call_kwargs)
        except Exception as exc:
            raise InferenceError(f"SAM inference error: {exc}") from exc

        if not results:
            return []
        res = results[0]
        masks_obj = getattr(res, "masks", None)
        if masks_obj is None or getattr(masks_obj, "data", None) is None:
            return []

        mask_arr = masks_obj.data.cpu().numpy()
        boxes_obj = getattr(res, "boxes", None)
        confs = boxes_obj.conf.cpu().numpy() if boxes_obj is not None and getattr(boxes_obj, "conf", None) is not None else None
        h, w = image_bgr.shape[:2]

        out: list[tuple[np.ndarray, float]] = []
        for idx, raw_mask in enumerate(mask_arr):
            bin_mask = (raw_mask > 0.5).astype(np.uint8)
            if bin_mask.shape[:2] != (h, w):
                bin_mask = cv2.resize(bin_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            score = float(confs[idx]) if confs is not None and idx < len(confs) else 0.75
            out.append((bin_mask, max(0.0, min(1.0, score))))
        return out

    def refine_yolo_proposals(
        self,
        weights_path: Path,
        image_bgr: np.ndarray,
        yolo_predictions: list[ModelPrediction],
        *,
        criteria: SamRefinementCriteria | None = None,
    ) -> list[SamRefinedProposal]:
        """Refine YOLO detection/segmentation proposals with SAM quality comparisons and safe fallback."""
        if not yolo_predictions:
            return []
        self.load(weights_path)
        crit = criteria or SamRefinementCriteria()
        h, w = image_bgr.shape[:2]

        # Encode image once on SAM2Predictor when supported to avoid repeated image embedding work
        used_cached_image = False
        if self._predictor is not None and hasattr(self._predictor, "set_image"):
            try:
                self._predictor.set_image(image_bgr)
                used_cached_image = True
            except Exception:
                used_cached_image = False

        proposals: list[SamRefinedProposal] = []
        try:
            for yolo_pred in yolo_predictions:
                proposals.append(self._refine_single(weights_path, image_bgr, yolo_pred, w, h, crit))
        finally:
            if used_cached_image and self._predictor is not None and hasattr(self._predictor, "reset_image"):
                try:
                    self._predictor.reset_image()
                except Exception:
                    pass
        return proposals

    def _refine_single(
        self,
        weights_path: Path,
        image_bgr: np.ndarray,
        yolo_pred: ModelPrediction,
        width: int,
        height: int,
        crit: SamRefinementCriteria,
    ) -> SamRefinedProposal:
        box = yolo_pred.bbox or bbox_from_polygon(yolo_pred.polygon)
        yolo_mask = yolo_pred.mask
        if yolo_mask is None and yolo_pred.polygon:
            yolo_mask = polygon_to_binary_mask(yolo_pred.polygon, width, height)
        yolo_metrics = mask_quality_metrics(yolo_mask, prompt_bbox=box) if yolo_mask is not None else None

        prompt_bboxes: list[list[float]] | None = [box] if box and crit.prompt_mode in {"box", "box_plus_point"} else None
        prompt_points: list[list[float]] | None = None
        if crit.prompt_mode in {"point", "box_plus_point"} or prompt_bboxes is None:
            pt = self._derive_prompt_point(box, yolo_mask)
            if pt is not None:
                prompt_points = [pt]

        if not prompt_bboxes and not prompt_points:
            return self._fallback_proposal(yolo_pred, yolo_mask, yolo_metrics, "Missing box or point prompt for SAM.")

        try:
            sam_outputs = self.predict_raw(
                weights_path,
                image_bgr,
                bboxes=prompt_bboxes,
                points=prompt_points,
                labels=[1] * len(prompt_points) if prompt_points else None,
            )
        except Exception as exc:
            return self._fallback_proposal(yolo_pred, yolo_mask, yolo_metrics, f"SAM inference error: {exc}")

        if not sam_outputs:
            return self._fallback_proposal(yolo_pred, yolo_mask, yolo_metrics, "SAM returned no mask.")

        sam_mask, sam_conf = sam_outputs[0]
        sam_metrics = mask_quality_metrics(sam_mask, prompt_bbox=box)
        sam_polys = binary_mask_to_polygons(
            sam_mask,
            simplify_epsilon=crit.simplify_epsilon,
            min_area=crit.min_area_px,
        )
        if sam_metrics["is_empty"] or sam_metrics["area_px"] < crit.min_area_px or not sam_polys:
            return self._fallback_proposal(
                yolo_pred, yolo_mask, yolo_metrics,
                "SAM produced empty or degenerate polygon.", sam_conf=sam_conf, sam_metrics=sam_metrics,
            )

        if box is not None and sam_metrics["box_iou"] < crit.min_box_iou:
            return self._fallback_proposal(
                yolo_pred, yolo_mask, yolo_metrics,
                f"SAM mask box IoU {sam_metrics['box_iou']:.2f} below {crit.min_box_iou:.2f}.",
                sam_conf=sam_conf, sam_metrics=sam_metrics,
            )

        if sam_metrics["quality_score"] < crit.min_quality_score:
            return self._fallback_proposal(
                yolo_pred, yolo_mask, yolo_metrics,
                f"SAM mask quality {sam_metrics['quality_score']:.2f} below {crit.min_quality_score:.2f}.",
                sam_conf=sam_conf, sam_metrics=sam_metrics,
            )

        yolo_sam_iou: float | None = None
        if yolo_mask is not None and yolo_metrics is not None and not yolo_metrics["is_empty"]:
            yolo_sam_iou = round(compute_mask_iou(yolo_mask, sam_mask), 4)
            if yolo_sam_iou < crit.min_yolo_sam_mask_iou:
                return self._fallback_proposal(
                    yolo_pred, yolo_mask, yolo_metrics,
                    f"SAM mask diverges from YOLO mask (IoU={yolo_sam_iou:.2f}).",
                    sam_conf=sam_conf, sam_metrics=sam_metrics, yolo_sam_iou=yolo_sam_iou,
                )
            if (yolo_metrics["quality_score"] - sam_metrics["quality_score"]) > crit.max_yolo_quality_margin:
                return self._fallback_proposal(
                    yolo_pred, yolo_mask, yolo_metrics,
                    f"Preserved higher-quality YOLO mask ({yolo_metrics['quality_score']:.2f} vs SAM {sam_metrics['quality_score']:.2f}).",
                    sam_conf=sam_conf, sam_metrics=sam_metrics, yolo_sam_iou=yolo_sam_iou,
                )

        refined_box = bbox_from_polygon(sam_polys) or box
        return SamRefinedProposal(
            yolo_prediction=yolo_pred,
            accepted_over_yolo=True,
            sam_confidence=sam_conf,
            bbox=refined_box,
            polygon=sam_polys,
            mask=sam_mask,
            quality_metrics=sam_metrics,
            yolo_vs_sam_mask_iou=yolo_sam_iou,
            fallback_reason="",
            needs_review=False,
        )

    def _fallback_proposal(
        self,
        yolo_pred: ModelPrediction,
        yolo_mask: np.ndarray | None,
        yolo_metrics: dict[str, Any] | None,
        reason: str,
        *,
        sam_conf: float = 0.0,
        sam_metrics: dict[str, Any] | None = None,
        yolo_sam_iou: float | None = None,
    ) -> SamRefinedProposal:
        box = yolo_pred.bbox or bbox_from_polygon(yolo_pred.polygon)
        poly = yolo_pred.polygon
        if poly is None and box is not None and yolo_pred.task_type == TaskType.DETECTION:
            # Keep box-only detection intact rather than inventing fake SAM polygons on failure
            poly = None
        return SamRefinedProposal(
            yolo_prediction=yolo_pred,
            accepted_over_yolo=False,
            sam_confidence=sam_conf,
            bbox=box,
            polygon=poly,
            mask=yolo_mask,
            quality_metrics=yolo_metrics or sam_metrics or {},
            yolo_vs_sam_mask_iou=yolo_sam_iou,
            fallback_reason=reason,
            needs_review=True,
        )

    def _derive_prompt_point(self, box: list[float] | None, mask: np.ndarray | None) -> list[float] | None:
        if mask is not None:
            ys, xs = np.where(mask > 0)
            if len(xs) > 0:
                return [float(np.median(xs)), float(np.median(ys))]
        if box and len(box) == 4:
            return [0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])]
        return None

    def save_mask_png(
        self,
        mask: np.ndarray,
        masks_dir: Path,
        project_id: str,
        image_id: str,
        annotation_id: str,
        bgr_color: tuple[int, int, int] = (56, 189, 248),
    ) -> str:
        out_dir = masks_dir / project_id / image_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{annotation_id}.png"
        h, w = mask.shape[:2]
        bgra = np.zeros((h, w, 4), dtype=np.uint8)
        fg = mask > 0
        bgra[fg, 0] = bgr_color[0]
        bgra[fg, 1] = bgr_color[1]
        bgra[fg, 2] = bgr_color[2]
        bgra[fg, 3] = 160
        ok, buf = cv2.imencode(".png", bgra)
        if ok and buf is not None:
            buf.tofile(str(out_path))
            return str(out_path)
        return ""

    def unload(self) -> None:
        self._predictor = None
        self._model = None
        self._weights_path = None
        self._loaded = False
        release_torch_memory()
