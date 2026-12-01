"""Pytest fixtures for AUTO-ANNOTATIONS."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image
import pytest

from app.core.context import AppContext


@pytest.fixture()
def storage_dir(tmp_path: Path) -> Path:
    d = tmp_path / "app_data"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture()
def app_ctx(storage_dir: Path) -> Iterator[AppContext]:
    ctx = AppContext(storage_root=storage_dir, persist_bootstrap=False)
    try:
        yield ctx
    finally:
        ctx.shutdown()


def make_synthetic_image(path: Path, width: int = 160, height: int = 120, color: tuple[int, int, int] = (40, 120, 200)) -> Path:
    """Create a real valid image file on disk for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = color
    arr[20:60, 30:90] = (230, 180, 30)
    Image.fromarray(arr).save(path)
    return path
