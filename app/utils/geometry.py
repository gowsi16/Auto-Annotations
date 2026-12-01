"""Shared geometric, IoU, polygon, and mask utility functions."""

from __future__ import annotations

import cv2
import numpy as np


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def clip_bbox(bbox: list[float], width: int, height: int) -> list[float] | None:
    """Clip [x1, y1, x2, y2] to image bounds and return None if degenerate."""
    if len(bbox) != 4:
        return None
    x1 = max(0.0, min(float(width), float(bbox[0])))
    y1 = max(0.0, min(float(height), float(bbox[1])))
    x2 = max(0.0, min(float(width), float(bbox[2])))
    y2 = max(0.0, min(float(height), float(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def clip_polygon(
    polygon: list[list[list[float]]] | None,
    width: int,
    height: int,
    min_area: float = 4.0,
) -> list[list[list[float]]] | None:
    """Clip polygon coordinates to [0, width] x [0, height] and drop degenerate rings."""
    if not polygon:
        return None
    valid_rings: list[list[list[float]]] = []
    for ring in polygon:
        if len(ring) < 3:
            continue
        clipped = [
            [
                round(max(0.0, min(float(width), float(pt[0]))), 2),
                round(max(0.0, min(float(height), float(pt[1]))), 2),
            ]
            for pt in ring
            if len(pt) >= 2
        ]
        if len(clipped) < 3:
            continue
        arr = np.array(clipped, dtype=np.float32)
        area = float(cv2.contourArea(arr))
        if area >= min_area:
            valid_rings.append(clipped)
    return valid_rings or None


def bbox_from_polygon(polygon: list[list[list[float]]]) -> list[float] | None:
    """Derive tightly enclosing [x1, y1, x2, y2] box from polygon rings."""
    xs = [pt[0] for ring in polygon for pt in ring]
    ys = [pt[1] for ring in polygon for pt in ring]
    if not xs or not ys:
        return None
    return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]


def binary_mask_to_polygon(mask: np.ndarray, simplify_epsilon: float = 1.5) -> list[list[list[float]]] | None:
    """Extract largest valid exterior contour from a binary uint8 mask."""
    bin_mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 4.0:
        return None
    approx = cv2.approxPolyDP(largest, simplify_epsilon, True)
    pts = approx.reshape(-1, 2)
    if len(pts) < 3:
        pts = largest.reshape(-1, 2)
    if len(pts) < 3:
        return None
    return [[[round(float(x), 2), round(float(y), 2)] for x, y in pts]]
