"""Geometry-aware dataset augmentation for YOLO Detection and Segmentation datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.utils.file_utils import atomic_write_text
from app.utils.image_utils import load_image_bgr


@dataclass(slots=True)
class AugmentationConfig:
    """Augmentation transforms applied during training dataset preparation."""

    horizontal_flip: bool = True
    vertical_flip: bool = False
    brightness_contrast: bool = True
    gaussian_blur: bool = False
    rotate_90: bool = False


def augment_yolo_split_directory(
    dataset_root: Path,
    split: str = "train",
    task_type: str = "detection",
    cfg: AugmentationConfig | None = None,
) -> int:
    """Generate non-destructive augmented copies inside an exported YOLO training directory."""
    config = cfg or AugmentationConfig()
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        return 0

    transforms: list[str] = []
    if config.horizontal_flip:
        transforms.append("hflip")
    if config.vertical_flip:
        transforms.append("vflip")
    if config.brightness_contrast:
        transforms.append("bright")
    if config.gaussian_blur:
        transforms.append("blur")
    if config.rotate_90:
        transforms.append("rot90")

    if not transforms:
        return 0

    orig_images = [p for p in sorted(img_dir.iterdir()) if p.is_file() and "_aug_" not in p.stem]
    created = 0

    for img_path in orig_images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        lbl_lines = (
            [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lbl_path.exists()
            else []
        )
        bgr = load_image_bgr(img_path)
        if bgr is None:
            continue

        for t_name in transforms:
            aug_img, aug_lines = _apply_transform(bgr, lbl_lines, t_name, task_type)
            out_stem = f"{img_path.stem}_aug_{t_name}"
            out_img = img_dir / f"{out_stem}.jpg"
            out_lbl = lbl_dir / f"{out_stem}.txt"
            ok, encoded = cv2.imencode(".jpg", aug_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok:
                encoded.tofile(str(out_img))
                atomic_write_text(out_lbl, "\n".join(aug_lines) + ("\n" if aug_lines else ""))
                created += 1

    return created


def _apply_transform(
    bgr: np.ndarray,
    lines: list[str],
    t_name: str,
    task_type: str,
) -> tuple[np.ndarray, list[str]]:
    if t_name == "hflip":
        aug_img = cv2.flip(bgr, 1)
        return aug_img, [_transform_yolo_line(ln, "hflip", task_type) for ln in lines]
    if t_name == "vflip":
        aug_img = cv2.flip(bgr, 0)
        return aug_img, [_transform_yolo_line(ln, "vflip", task_type) for ln in lines]
    if t_name == "rot90":
        aug_img = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        return aug_img, [_transform_yolo_line(ln, "rot90", task_type) for ln in lines]
    if t_name == "bright":
        aug_img = cv2.convertScaleAbs(bgr, alpha=1.12, beta=14)
        return aug_img, list(lines)
    if t_name == "blur":
        aug_img = cv2.GaussianBlur(bgr, (3, 3), 0)
        return aug_img, list(lines)
    return bgr.copy(), list(lines)


def _transform_yolo_line(line: str, mode: str, task_type: str) -> str:
    tokens = line.split()
    if len(tokens) < 5:
        return line
    cls_tok = tokens[0]
    vals = [float(x) for x in tokens[1:]]

    if len(vals) == 4 and task_type != "segmentation":
        xc, yc, bw, bh = vals
        if mode == "hflip":
            xc = 1.0 - xc
        elif mode == "vflip":
            yc = 1.0 - yc
        elif mode == "rot90":
            # 90 deg clockwise: (x, y) -> (1 - y, x), swap w & h
            xc, yc = 1.0 - yc, xc
            bw, bh = bh, bw
        return f"{cls_tok} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"

    # Polygon coordinates x1 y1 x2 y2 ...
    out_coords: list[str] = []
    for i in range(0, len(vals) - 1, 2):
        x, y = vals[i], vals[i + 1]
        if mode == "hflip":
            x = 1.0 - x
        elif mode == "vflip":
            y = 1.0 - y
        elif mode == "rot90":
            x, y = 1.0 - y, x
        out_coords.append(f"{max(0.0, min(1.0, x)):.6f} {max(0.0, min(1.0, y)):.6f}")
    return f"{cls_tok} " + " ".join(out_coords)
