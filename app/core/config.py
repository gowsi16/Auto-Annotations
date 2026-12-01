"""Configuration management with configurable external storage paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any

from app.core.exceptions import ConfigurationError


def get_app_root() -> Path:
    """Return the application installation root (or PyInstaller bundle root)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parents[2]


def get_install_dir() -> Path:
    """Return the writable or installation base directory."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def get_bootstrap_file() -> Path:
    """Return the tiny per-user bootstrap pointer storing the chosen storage root."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "Auto-Annotations" / "bootstrap.json"
    return Path.home() / ".auto_annotations" / "bootstrap.json"


def resolve_default_storage_root(install_dir: Path | None = None) -> Path:
    """Choose a writable storage root for source and packaged launches."""
    env_override = os.environ.get("AUTO_ANNOTATIONS_DATA_DIR")
    if env_override:
        return Path(env_override).expanduser().resolve()

    bootstrap = get_bootstrap_file()
    if bootstrap.exists():
        try:
            payload = json.loads(bootstrap.read_text(encoding="utf-8"))
            saved = payload.get("storage_root")
            if saved:
                return Path(saved).expanduser().resolve()
        except Exception:
            pass

    base = (install_dir or get_install_dir()).resolve()
    if not getattr(sys, "frozen", False):
        return base / "data"

    sibling_data = base.parent / "Auto-Annotations-Data"
    try:
        sibling_data.mkdir(parents=True, exist_ok=True)
        probe = sibling_data / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return sibling_data
    except OSError:
        return (Path.home() / "Auto-Annotations-Data").resolve()


@dataclass(slots=True)
class AppConfig:
    """Runtime settings for AUTO-ANNOTATIONS."""

    storage_root: Path
    app_name: str = "AUTO-ANNOTATIONS"
    version: str = "1.0.0"
    default_device: str = "auto"
    max_ram_usage_mb: int = 4096
    unload_model_after_job: bool = True
    thumbnail_max_px: int = 320
    pixmap_cache_mb: int = 128
    default_batch_size: int = 8
    default_confidence_threshold: float = 0.25
    default_iou_threshold: float = 0.45
    default_duplicate_iou_threshold: float = 0.85
    auto_save_review: bool = True
    theme: str = "dark_industrial"

    @property
    def database_path(self) -> Path:
        return self.storage_root / "auto_annotations.sqlite3"

    @property
    def datasets_dir(self) -> Path:
        return self.storage_root / "datasets"

    @property
    def thumbnails_dir(self) -> Path:
        return self.storage_root / "thumbnails"

    @property
    def masks_dir(self) -> Path:
        return self.storage_root / "masks"

    @property
    def exports_dir(self) -> Path:
        return self.storage_root / "exports"

    @property
    def logs_dir(self) -> Path:
        return self.storage_root / "logs"

    @property
    def backups_dir(self) -> Path:
        return self.storage_root / "backups"

    @property
    def tmp_dir(self) -> Path:
        return self.storage_root / "tmp"

    @property
    def models_dir(self) -> Path:
        return self.storage_root / "models"

    @property
    def projects_dir(self) -> Path:
        return self.storage_root / "projects"

    def ensure_directories(self) -> None:
        """Create all external storage directories safely."""
        for folder in (
            self.storage_root,
            self.datasets_dir,
            self.thumbnails_dir,
            self.masks_dir,
            self.exports_dir,
            self.logs_dir,
            self.backups_dir,
            self.tmp_dir,
            self.models_dir,
            self.projects_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration with string paths."""
        data = asdict(self)
        data["storage_root"] = str(self.storage_root)
        return data


class ConfigManager:
    """Loads, validates, and persists AppConfig cleanly."""

    def __init__(self, storage_root: Path | None = None, persist_bootstrap: bool = True) -> None:
        self._app_root = get_app_root()
        self._install_dir = get_install_dir()
        self._persist_bootstrap = persist_bootstrap
        resolved_root = (
            Path(storage_root).expanduser().resolve()
            if storage_root is not None
            else resolve_default_storage_root(self._install_dir)
        )
        self.config = self._load_initial_config(resolved_root)
        self.config.ensure_directories()

    def _load_initial_config(self, storage_root: Path) -> AppConfig:
        defaults_path = self._app_root / "configs" / "default_settings.json"
        raw: dict[str, Any] = {}
        if defaults_path.exists():
            try:
                raw = json.loads(defaults_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ConfigurationError(f"Failed to parse default settings: {exc}") from exc

        local_settings_path = storage_root / "settings.json"
        if local_settings_path.exists():
            try:
                raw.update(json.loads(local_settings_path.read_text(encoding="utf-8")))
            except Exception as exc:
                raise ConfigurationError(f"Failed to parse user settings: {exc}") from exc

        return AppConfig(
            storage_root=storage_root,
            app_name=str(raw.get("app_name", "AUTO-ANNOTATIONS")),
            version=str(raw.get("version", "1.0.0")),
            default_device=str(raw.get("default_device", "auto")),
            max_ram_usage_mb=int(raw.get("max_ram_usage_mb", 4096)),
            unload_model_after_job=bool(raw.get("unload_model_after_job", True)),
            thumbnail_max_px=int(raw.get("thumbnail_max_px", 320)),
            pixmap_cache_mb=int(raw.get("pixmap_cache_mb", 128)),
            default_batch_size=int(raw.get("default_batch_size", 8)),
            default_confidence_threshold=float(raw.get("default_confidence_threshold", 0.25)),
            default_iou_threshold=float(raw.get("default_iou_threshold", 0.45)),
            default_duplicate_iou_threshold=float(raw.get("default_duplicate_iou_threshold", 0.85)),
            auto_save_review=bool(raw.get("auto_save_review", True)),
            theme=str(raw.get("theme", "dark_industrial")),
        )

    def save(self) -> None:
        """Persist user configuration inside storage_root and update bootstrap pointer."""
        self.config.ensure_directories()
        settings_path = self.config.storage_root / "settings.json"
        settings_path.write_text(
            json.dumps(self.config.to_dict(), indent=2),
            encoding="utf-8",
        )
        if self._persist_bootstrap and not os.environ.get("AUTO_ANNOTATIONS_DATA_DIR"):
            bootstrap = get_bootstrap_file()
            bootstrap.parent.mkdir(parents=True, exist_ok=True)
            bootstrap.write_text(
                json.dumps({"storage_root": str(self.config.storage_root)}, indent=2),
                encoding="utf-8",
            )

    def set_storage_root(self, new_root: Path) -> AppConfig:
        """Update storage root to a new directory and ensure folders exist."""
        target = Path(new_root).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        self.config.storage_root = target
        self.config.ensure_directories()
        self.save()
        return self.config
