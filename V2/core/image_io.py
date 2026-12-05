"""EXIF-safe image loading, probing, hashing, ZIP extraction, and atomic writes for V2."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.exceptions import DatasetError

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(slots=True)
class ImageProbeResult:
    is_valid: bool
    width: int = 0
    height: int = 0
    channels: int = 3
    error: str = ""


def is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def load_image_bgr(path: Path) -> np.ndarray | None:
    """Load an image in BGR uint8 format with consistent EXIF orientation handling."""
    if not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        try:
            raw = np.fromfile(str(path), dtype=np.uint8)
            if raw.size == 0:
                return None
            return cv2.imdecode(raw, cv2.IMREAD_COLOR)
        except Exception:
            return None


def probe_image(path: Path) -> ImageProbeResult:
    """Verify image readability, dimensions (after EXIF transpose), and channel count."""
    if not path.is_file():
        return ImageProbeResult(is_valid=False, error=f"Missing image file: {path}")
    if path.stat().st_size == 0:
        return ImageProbeResult(is_valid=False, error="Zero-byte image file")
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            transposed = ImageOps.exif_transpose(im)
            w, h = transposed.size
        bgr = load_image_bgr(path)
        if bgr is None or bgr.size == 0:
            return ImageProbeResult(is_valid=False, error="Image buffer failed to decode")
        bh, bw = bgr.shape[:2]
        ch = int(bgr.shape[2]) if bgr.ndim == 3 else 1
        return ImageProbeResult(is_valid=True, width=int(bw or w), height=int(bh or h), channels=ch)
    except Exception as exc:
        return ImageProbeResult(is_valid=False, error=str(exc))


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(path: Path, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (hex string) for near-duplicate detection."""
    bgr = load_image_bgr(path)
    if bgr is None or bgr.size == 0:
        return ""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def generate_thumbnail(src_path: Path, dst_path: Path, max_px: int = 320) -> bool:
    """Generate a JPEG/PNG thumbnail preserving aspect ratio and EXIF orientation."""
    bgr = load_image_bgr(src_path)
    if bgr is None or bgr.size == 0:
        return False
    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_px) / float(max(w, h)))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    thumb = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok or buf is None:
        return False
    buf.tofile(str(dst_path))
    return True


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract a ZIP archive preventing path traversal (Zip-Slip)."""
    if not zip_path.is_file():
        raise DatasetError(f"ZIP archive does not exist: {zip_path}")
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (dest_resolved / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise DatasetError(f"Blocked unsafe ZIP entry path: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))
