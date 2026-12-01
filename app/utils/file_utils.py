"""Safe filesystem, hashing, archive extraction, and atomic write helpers."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from app.core.exceptions import DatasetError

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4"})


def is_supported_image(path: Path) -> bool:
    """Return True if path has a supported image extension."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def is_supported_video(path: Path) -> bool:
    """Return True if path has a supported video extension."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(target: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically using a temporary file in the target directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(content)
        tmp_path.replace(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def safe_extract_zip(zip_path: Path, destination: Path) -> Path:
    """Extract a ZIP archive safely without Zip-Slip path traversal."""
    if not zip_path.exists() or not zipfile.is_zipfile(zip_path):
        raise DatasetError(f"Invalid ZIP archive: {zip_path}")

    dest_resolved = destination.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_target = (dest_resolved / member.filename).resolve()
            if dest_resolved != member_target and dest_resolved not in member_target.parents:
                raise DatasetError(f"Unsafe archive entry path detected: {member.filename}")
        zf.extractall(dest_resolved)

    return dest_resolved


def copy_file_preserving_name(src: Path, dest_dir: Path, relative_hint: Path | None = None) -> Path:
    """Copy src into dest_dir non-destructively, avoiding overwrites on collisions."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if relative_hint is not None:
        candidate = dest_dir / relative_hint
    else:
        candidate = dest_dir / src.name

    candidate.parent.mkdir(parents=True, exist_ok=True)
    if candidate.exists():
        stem = candidate.stem
        suffix = candidate.suffix
        counter = 1
        while candidate.exists():
            candidate = candidate.parent / f"{stem}_{counter}{suffix}"
            counter += 1

    shutil.copy2(src, candidate)
    return candidate
