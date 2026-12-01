"""Image verification, dimension inspection, perceptual hashing, and thumbnail helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


@dataclass(slots=True)
class ImageProbeResult:
    """Result of validating and reading image metadata without retaining full pixels."""

    is_valid: bool
    width: int = 0
    height: int = 0
    channels: int = 0
    error: str | None = None


def probe_image(image_path: Path) -> ImageProbeResult:
    """Verify image readability and read dimensions safely."""
    if not image_path.exists() or not image_path.is_file():
        return ImageProbeResult(is_valid=False, error="File does not exist")

    if image_path.stat().st_size == 0:
        return ImageProbeResult(is_valid=False, error="Empty zero-byte file")

    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            width, height = img.size
            mode_channels = len(img.getbands())
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ImageProbeResult(is_valid=False, error=f"Corrupt or unreadable image: {exc}")

    # Double-check decoding with OpenCV on unicode-safe buffer
    arr = load_image_bgr(image_path)
    if arr is None or arr.size == 0:
        return ImageProbeResult(is_valid=False, error="OpenCV failed to decode image")

    h, w = arr.shape[:2]
    c = 1 if arr.ndim == 2 else arr.shape[2]
    return ImageProbeResult(is_valid=True, width=w or width, height=h or height, channels=c or mode_channels)


def load_image_bgr(image_path: Path) -> np.ndarray | None:
    """Read an image into BGR numpy array safely across Windows Unicode paths."""
    try:
        raw = np.fromfile(str(image_path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception:
        return None


def compute_dhash(image_path: Path, hash_size: int = 8) -> str | None:
    """Compute a 64-bit difference hash (dhash) hex string for near-duplicate detection."""
    img = load_image_bgr(image_path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def generate_thumbnail(image_path: Path, thumb_path: Path, max_px: int = 320) -> Path | None:
    """Create a downscaled JPEG thumbnail on disk for fast low-memory browsing."""
    if thumb_path.exists():
        return thumb_path
    img = load_image_bgr(image_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > max_px:
        scale = max_px / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    encoded.tofile(str(thumb_path))
    return thumb_path
