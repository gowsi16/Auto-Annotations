"""Configuration and isolated directory management for Auto-Annotations V2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any

from core.exceptions import ConfigurationError


def get_v2_root() -> Path:
    """Return the root directory of the independent V2 application."""
    return Path(__file__).resolve().parents[1]


def get_v1_shared_models_dir() -> Path | None:
    """Return optional read-only path to sibling V1 local YOLO/SAM checkpoints if present."""
    candidate = get_v2_root().parent / "models"
    return candidate if candidate.is_dir() else None


def resolve_default_workspace_root() -> Path:
    """Resolve the default V2 writable workspace root without touching V1 storage."""
    override = os.environ.get("AUTO_ANNOTATIONS_V2_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return get_v2_root().resolve()


@dataclass(slots=True)
class V2Config:
    """Isolated runtime configuration for Auto-Annotations V2."""

    workspace_root: Path
    app_name: str = "AUTO-ANNOTATIONS V2"
    version: str = "2.0.0"
    default_device: str = "auto"
    default_imgsz: int = 640
    sam_imgsz: int = 1024
    default_confidence: float = 0.25
    default_iou: float = 0.45
    high_confidence_threshold: float = 0.85
    medium_confidence_threshold: float = 0.45
    auto_approve_high_confidence: bool = False
    no_detection_policy: str = "queue_for_inspection"
    sam_min_box_iou: float = 0.30
    sam_min_mask_iou: float = 0.35
    sam_min_area_px: float = 16.0
    polygon_simplify_epsilon: float = 1.5
    duplicate_iou_threshold: float = 0.85
    max_ram_mb: int = 4096
    unload_after_job: bool = True
    batch_size: int = 4
    thumbnail_max_px: int = 320
    pixmap_cache_mb: int = 128

    @property
    def data_dir(self) -> Path:
        return self.workspace_root / "data"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "v2_annotations.sqlite3"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def thumbnails_dir(self) -> Path:
        return self.data_dir / "thumbnails"

    @property
    def masks_dir(self) -> Path:
        return self.data_dir / "masks"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def models_dir(self) -> Path:
        return self.workspace_root / "models"

    @property
    def projects_dir(self) -> Path:
        return self.workspace_root / "projects"

    @property
    def reports_dir(self) -> Path:
        return self.workspace_root / "reports"

    @property
    def exports_dir(self) -> Path:
        return self.workspace_root / "exports"

    @property
    def settings_file(self) -> Path:
        return self.data_dir / "v2_settings.json"

    def ensure_directories(self) -> None:
        """Ensure all independent V2 directories exist."""
        for folder in (
            self.workspace_root,
            self.data_dir,
            self.datasets_dir,
            self.thumbnails_dir,
            self.masks_dir,
            self.logs_dir,
            self.models_dir,
            self.projects_dir,
            self.reports_dir,
            self.exports_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["workspace_root"] = str(self.workspace_root)
        return payload


class ConfigManager:
    """Loads, validates, and persists V2Config independently from V1."""

    def __init__(self, workspace_root: Path | None = None) -> None:
        self._v2_root = get_v2_root()
        resolved = (
            Path(workspace_root).expanduser().resolve()
            if workspace_root is not None
            else resolve_default_workspace_root()
        )
        self.config = self._load(resolved)
        self.config.ensure_directories()

    def _load(self, workspace_root: Path) -> V2Config:
        raw: dict[str, Any] = {}
        default_json = self._v2_root / "config" / "default_config.json"
        if default_json.is_file():
            try:
                raw.update(json.loads(default_json.read_text(encoding="utf-8")))
            except Exception as exc:
                raise ConfigurationError(f"Invalid V2 default_config.json: {exc}") from exc

        user_json = workspace_root / "data" / "v2_settings.json"
        if user_json.is_file():
            try:
                raw.update(json.loads(user_json.read_text(encoding="utf-8")))
            except Exception as exc:
                raise ConfigurationError(f"Invalid V2 user settings file: {exc}") from exc

        return V2Config(
            workspace_root=workspace_root,
            app_name=str(raw.get("app_name", "AUTO-ANNOTATIONS V2")),
            version=str(raw.get("version", "2.0.0")),
            default_device=str(raw.get("default_device", "auto")),
            default_imgsz=int(raw.get("default_imgsz", 640)),
            sam_imgsz=int(raw.get("sam_imgsz", 1024)),
            default_confidence=float(raw.get("default_confidence", 0.25)),
            default_iou=float(raw.get("default_iou", 0.45)),
            high_confidence_threshold=float(raw.get("high_confidence_threshold", 0.85)),
            medium_confidence_threshold=float(raw.get("medium_confidence_threshold", 0.45)),
            auto_approve_high_confidence=bool(raw.get("auto_approve_high_confidence", False)),
            no_detection_policy=str(raw.get("no_detection_policy", "queue_for_inspection")),
            sam_min_box_iou=float(raw.get("sam_min_box_iou", 0.30)),
            sam_min_mask_iou=float(raw.get("sam_min_mask_iou", 0.35)),
            sam_min_area_px=float(raw.get("sam_min_area_px", 16.0)),
            polygon_simplify_epsilon=float(raw.get("polygon_simplify_epsilon", 1.5)),
            duplicate_iou_threshold=float(raw.get("duplicate_iou_threshold", 0.85)),
            max_ram_mb=int(raw.get("max_ram_mb", 4096)),
            unload_after_job=bool(raw.get("unload_after_job", True)),
            batch_size=int(raw.get("batch_size", 4)),
            thumbnail_max_px=int(raw.get("thumbnail_max_px", 320)),
            pixmap_cache_mb=int(raw.get("pixmap_cache_mb", 128)),
        )

    def save(self) -> None:
        self.config.ensure_directories()
        tmp = self.config.settings_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(self.config.settings_file)
