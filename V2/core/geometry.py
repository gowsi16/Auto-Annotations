"""Geometric, IoU, polygon validation, and mask quality helpers for Auto-Annotations V2."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute pixel IoU between two binary HxW masks."""
    if mask_a.shape[:2] != mask_b.shape[:2]:
        return 0.0
    a = mask_a > 0
    b = mask_b > 0
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(a, b).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def clip_bbox(bbox: list[float] | None, width: int, height: int, min_side: float = 1.0) -> list[float] | None:
    """Clip [x1, y1, x2, y2] to [0, width] x [0, height]; return None if invalid."""
    if bbox is None or len(bbox) != 4 or width <= 0 or height <= 0:
        return None
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in bbox):
        return None
    x1 = max(0.0, min(float(width), float(bbox[0])))
    y1 = max(0.0, min(float(height), float(bbox[1])))
    x2 = max(0.0, min(float(width), float(bbox[2])))
    y2 = max(0.0, min(float(height), float(bbox[3])))
    if (x2 - x1) < min_side or (y2 - y1) < min_side:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def polygon_area(polygon: list[list[list[float]]] | None) -> float:
    """Compute total positive area across valid polygon rings."""
    if not polygon:
        return 0.0
    total = 0.0
    for ring in polygon:
        if len(ring) >= 3:
            pts = np.asarray(ring, dtype=np.float32)
            total += float(cv2.contourArea(pts))
    return total


def clip_polygon(
    polygon: list[list[list[float]]] | None,
    width: int,
    height: int,
    min_area: float = 4.0,
) -> list[list[list[float]]] | None:
    """Clip polygon points to [0, width] x [0, height] and drop degenerate rings."""
    if not polygon or width <= 0 or height <= 0:
        return None
    valid: list[list[list[float]]] = []
    for ring in polygon:
        if not ring or len(ring) < 3:
            continue
        clipped: list[list[float]] = []
        for pt in ring:
            if len(pt) < 2:
                continue
            px, py = float(pt[0]), float(pt[1])
            if not (math.isfinite(px) and math.isfinite(py)):
                continue
            clipped.append(
                [
                    round(max(0.0, min(float(width), px)), 2),
                    round(max(0.0, min(float(height), py)), 2),
                ]
            )
        if len(clipped) < 3:
            continue
        if float(cv2.contourArea(np.asarray(clipped, dtype=np.float32))) >= min_area:
            valid.append(clipped)
    return valid or None


def bbox_from_polygon(polygon: list[list[list[float]]] | None) -> list[float] | None:
    """Return tightly enclosing [x1, y1, x2, y2] box for polygon rings."""
    if not polygon:
        return None
    xs = [float(pt[0]) for ring in polygon for pt in ring if len(pt) >= 2]
    ys = [float(pt[1]) for ring in polygon for pt in ring if len(pt) >= 2]
    if not xs or not ys:
        return None
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def polygon_to_binary_mask(
    polygon: list[list[list[float]]] | None,
    width: int,
    height: int,
) -> np.ndarray:
    """Rasterize polygon rings into a uint8 HxW binary mask."""
    mask = np.zeros((max(1, height), max(1, width)), dtype=np.uint8)
    if not polygon or width <= 0 or height <= 0:
        return mask
    for ring in polygon:
        if len(ring) >= 3:
            pts = np.round(np.asarray(ring, dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)
    return mask


def binary_mask_to_polygons(
    mask: np.ndarray,
    simplify_epsilon: float = 1.5,
    min_area: float = 4.0,
    keep_largest_only: bool = False,
) -> list[list[list[float]]] | None:
    """Extract valid simplified exterior polygon rings from a binary uint8 mask."""
    if mask is None or mask.size == 0:
        return None
    bin_mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if keep_largest_only:
        sorted_contours = sorted_contours[:1]

    rings: list[list[list[float]]] = []
    for cnt in sorted_contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        approx = cv2.approxPolyDP(cnt, simplify_epsilon, True)
        pts = approx.reshape(-1, 2)
        if len(pts) < 3:
            pts = cnt.reshape(-1, 2)
        if len(pts) < 3:
            continue
        rings.append([[round(float(x), 2), round(float(y), 2)] for x, y in pts])
    return rings or None


def mask_quality_metrics(mask: np.ndarray, prompt_bbox: list[float] | None = None) -> dict[str, Any]:
    """Compute geometric mask quality indicators for SAM refinement and Active Learning."""
    if mask is None or mask.size == 0:
        return {
            "is_empty": True,
            "area_px": 0.0,
            "solidity": 0.0,
            "component_count": 0,
            "compactness": 0.0,
            "box_iou": 0.0,
            "quality_score": 0.0,
        }

    bin_mask = (mask > 0).astype(np.uint8)
    area = float(bin_mask.sum())
    if area <= 0.0:
        return {
            "is_empty": True,
            "area_px": 0.0,
            "solidity": 0.0,
            "component_count": 0,
            "compactness": 0.0,
            "box_iou": 0.0,
            "quality_score": 0.0,
        }

    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    non_trivial = [c for c in contours if cv2.contourArea(c) >= 4.0]
    component_count = len(non_trivial) if non_trivial else len(contours)
    largest = max(contours, key=cv2.contourArea) if contours else None

    solidity = 0.0
    compactness = 0.0
    if largest is not None:
        largest_area = float(cv2.contourArea(largest))
        hull = cv2.convexHull(largest)
        hull_area = float(cv2.contourArea(hull))
        if hull_area > 1e-6:
            solidity = min(1.0, largest_area / hull_area)
        perim = float(cv2.arcLength(largest, True))
        if perim > 1e-6:
            compactness = min(1.0, (4.0 * math.pi * largest_area) / (perim * perim))

    ys, xs = np.where(bin_mask > 0)
    mask_box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
    box_iou = compute_iou(mask_box, prompt_bbox) if prompt_bbox and len(prompt_bbox) == 4 else 1.0
    frag_penalty = 1.0 if component_count <= 1 else max(0.25, 1.0 / float(component_count))

    quality_score = round(
        max(0.0, min(1.0, 0.40 * solidity + 0.20 * compactness + 0.25 * box_iou + 0.15 * frag_penalty)),
        4,
    )
    return {
        "is_empty": False,
        "area_px": round(area, 2),
        "solidity": round(solidity, 4),
        "component_count": int(component_count),
        "compactness": round(compactness, 4),
        "box_iou": round(box_iou, 4),
        "quality_score": quality_score,
    }


def validate_geometry(
    bbox: list[float] | None,
    polygon: list[list[list[float]]] | None,
    width: int,
    height: int,
    *,
    require_polygon: bool = False,
    min_area: float = 4.0,
) -> list[str]:
    """Validate bbox and polygon geometry against image bounds."""
    errors: list[str] = []
    if width <= 0 or height <= 0:
        errors.append("Invalid image dimensions.")
        return errors

    if bbox is not None:
        if len(bbox) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in bbox):
            errors.append("Bounding box must have 4 finite numbers.")
        else:
            x1, y1, x2, y2 = (float(v) for v in bbox)
            if x2 <= x1 or y2 <= y1:
                errors.append("Bounding box has non-positive width or height.")
            if x1 < -0.5 or y1 < -0.5 or x2 > width + 0.5 or y2 > height + 0.5:
                errors.append("Bounding box coordinates exceed image bounds.")
            if (x2 - x1) * (y2 - y1) < min_area:
                errors.append(f"Bounding box area below minimum ({min_area} px).")

    if polygon is not None:
        if not polygon:
            errors.append("Polygon list is empty.")
        else:
            ring_valid = False
            for r_idx, ring in enumerate(polygon):
                if len(ring) < 3:
                    errors.append(f"Polygon ring {r_idx} has fewer than 3 vertices.")
                    continue
                for pt in ring:
                    if len(pt) < 2 or not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))):
                        errors.append(f"Polygon ring {r_idx} contains invalid coordinates.")
                        break
                    if float(pt[0]) < -0.5 or float(pt[1]) < -0.5 or float(pt[0]) > width + 0.5 or float(pt[1]) > height + 0.5:
                        errors.append(f"Polygon ring {r_idx} extends outside image bounds.")
                        break
                else:
                    area = float(cv2.contourArea(np.asarray(ring, dtype=np.float32)))
                    if area < min_area:
                        errors.append(f"Polygon ring {r_idx} area ({area:.2f}) below minimum ({min_area} px).")
                    else:
                        ring_valid = True
            if not ring_valid and not errors:
                errors.append("Polygon contains no valid ring.")
    elif require_polygon:
        errors.append("Segmentation polygon is missing.")

    if bbox is None and polygon is None:
        errors.append("Annotation has neither bbox nor polygon geometry.")
    return errors
