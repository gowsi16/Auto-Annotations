"""Project CRUD, independent per-project configuration, and JSON config save/reload."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from app.core.annotation_types import TaskType
from app.core.config import AppConfig
from app.core.exceptions import ProjectError, ValidationError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager
from app.database.models import ClassDefinition, Project
from app.database.repositories import ProjectRepository
from app.modules.class_manager.service import ClassManager
from app.utils.file_utils import atomic_write_text

logger = get_logger("modules.project_manager")


@dataclass(slots=True)
class ProjectConfig:
    """Complete per-project configuration independent of other projects."""

    task_type: str = TaskType.DETECTION.value
    dataset_path: str = ""
    model_config: dict[str, Any] = field(
        default_factory=lambda: {
            "primary_model_id": None,
            "device": "auto",
            "batch_size": 8,
            "imgsz": 640,
        }
    )
    pipeline_config: dict[str, Any] = field(
        default_factory=lambda: {
            "active_pipeline_id": None,
            "skip_existing_approved": True,
            "save_masks_to_disk": True,
        }
    )
    confidence_thresholds: dict[str, Any] = field(
        default_factory=lambda: {
            "default": 0.25,
            "per_class": {},
        }
    )
    post_processing: dict[str, Any] = field(
        default_factory=lambda: {
            "nms_enabled": True,
            "nms_iou_threshold": 0.45,
            "class_agnostic_nms": False,
            "duplicate_removal_enabled": True,
            "duplicate_iou_threshold": 0.85,
            "min_box_area_px": 16,
        }
    )
    refinement: dict[str, Any] = field(
        default_factory=lambda: {
            "enabled": False,
            "refinement_model_id": None,
            "prompt_mode": "box",
            "polygon_simplify_epsilon": 1.5,
        }
    )
    review_settings: dict[str, Any] = field(
        default_factory=lambda: {
            "auto_save": True,
            "show_rejected": False,
            "show_confidence": True,
            "default_mask_opacity": 0.35,
        }
    )
    export_settings: dict[str, Any] = field(
        default_factory=lambda: {
            "default_format": "yolo_detection",
            "trusted_statuses": ["approved", "corrected", "manual", "verified_ground_truth"],
            "train_ratio": 0.7,
            "val_ratio": 0.2,
            "test_ratio": 0.1,
            "create_zip": False,
        }
    )
    reference_settings: dict[str, Any] = field(
        default_factory=lambda: {
            "target_reference_count": 25,
            "workflow_mode": "train_from_reference",
            "skip_verified_reference_in_auto": True,
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectConfig:
        defaults = cls()
        for key in (
            "model_config",
            "pipeline_config",
            "confidence_thresholds",
            "post_processing",
            "refinement",
            "review_settings",
            "export_settings",
            "reference_settings",
        ):
            if isinstance(data.get(key), dict):
                merged = dict(getattr(defaults, key))
                merged.update(data[key])
                setattr(defaults, key, merged)
        if "task_type" in data:
            defaults.task_type = str(data["task_type"])
        if "dataset_path" in data:
            defaults.dataset_path = str(data["dataset_path"])
        return defaults


class ProjectManager:
    """Manages project creation, class binding, configuration persistence, and summaries."""

    def __init__(self, db: DatabaseManager, app_config: AppConfig) -> None:
        self.db = db
        self.app_config = app_config
        self.repo = ProjectRepository(db)
        self.class_manager = ClassManager(db)

    def create_project(
        self,
        name: str,
        task_type: str = TaskType.DETECTION.value,
        description: str = "",
        dataset_root: str = "",
        class_names: list[str] | None = None,
        config: ProjectConfig | None = None,
    ) -> Project:
        clean_name = name.strip()
        if not clean_name:
            raise ValidationError("Project name is required.")
        if self.repo.get_by_name(clean_name) is not None:
            raise ProjectError(f"A project named '{clean_name}' already exists.")

        valid_tasks = {t.value for t in TaskType}
        if task_type not in valid_tasks:
            raise ValidationError(f"Unsupported task type '{task_type}'. Must be one of {sorted(valid_tasks)}.")

        cfg = config or ProjectConfig(task_type=task_type, dataset_path=dataset_root)
        cfg.task_type = task_type
        if dataset_root:
            cfg.dataset_path = dataset_root

        project = Project(
            name=clean_name,
            description=description.strip(),
            task_type=task_type,
            dataset_root=dataset_root.strip(),
            config=cfg.to_dict(),
        )
        self.repo.create(project)

        if class_names:
            self.class_manager.ensure_classes(project.id, class_names)

        self._write_project_config_file(project)
        logger.info("Created project '%s' (%s) task=%s", project.name, project.id, project.task_type)
        return project

    def get_project(self, project_id: str) -> Project:
        project = self.repo.get(project_id)
        if project is None:
            raise ProjectError(f"Project '{project_id}' not found.")
        return project

    def list_projects(self) -> list[Project]:
        return self.repo.list_all()

    def get_project_config(self, project_id: str) -> ProjectConfig:
        project = self.get_project(project_id)
        cfg = ProjectConfig.from_dict(project.config)
        cfg.task_type = project.task_type
        if project.dataset_root and not cfg.dataset_path:
            cfg.dataset_path = project.dataset_root
        return cfg

    def update_project_config(self, project_id: str, config: ProjectConfig, name: str | None = None, description: str | None = None) -> Project:
        project = self.get_project(project_id)
        if name is not None:
            clean = name.strip()
            if not clean:
                raise ValidationError("Project name cannot be empty.")
            conflict = self.repo.get_by_name(clean)
            if conflict is not None and conflict.id != project_id:
                raise ProjectError(f"Another project named '{clean}' already exists.")
            project.name = clean
        if description is not None:
            project.description = description.strip()

        project.task_type = config.task_type
        if config.dataset_path:
            project.dataset_root = config.dataset_path
        project.config = config.to_dict()
        updated = self.repo.update(project)
        self._write_project_config_file(updated)
        return updated

    def save_config_to_file(self, project_id: str, file_path: Path) -> Path:
        """Save portable project configuration + class list to a user-chosen JSON file."""
        project = self.get_project(project_id)
        classes = self.class_manager.list_classes(project_id)
        payload = {
            "project_name": project.name,
            "description": project.description,
            "task_type": project.task_type,
            "dataset_root": project.dataset_root,
            "config": project.config,
            "classes": [
                {"class_index": c.class_index, "name": c.name, "color_hex": c.color_hex, "is_active": c.is_active}
                for c in classes
            ],
        }
        atomic_write_text(file_path, json.dumps(payload, indent=2))
        return file_path

    def load_config_from_file(self, project_id: str, file_path: Path) -> Project:
        """Reload configuration (and missing classes) into an existing project from JSON."""
        if not file_path.exists():
            raise ProjectError(f"Configuration file not found: {file_path}")
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ProjectError(f"Invalid configuration JSON: {exc}") from exc

        project = self.get_project(project_id)
        cfg_data = payload.get("config", payload)
        cfg = ProjectConfig.from_dict(cfg_data)
        if "task_type" in payload:
            cfg.task_type = str(payload["task_type"])
        if "dataset_root" in payload and payload["dataset_root"]:
            cfg.dataset_path = str(payload["dataset_root"])

        if isinstance(payload.get("classes"), list):
            for entry in payload["classes"]:
                cname = str(entry.get("name", "")).strip()
                if not cname:
                    continue
                if self.class_manager.repo.get_by_name(project_id, cname) is None:
                    self.class_manager.add_class(
                        project_id,
                        cname,
                        color_hex=entry.get("color_hex"),
                    )

        return self.update_project_config(
            project_id,
            cfg,
            description=payload.get("description", project.description),
        )

    def delete_project(self, project_id: str) -> None:
        project = self.get_project(project_id)
        self.repo.delete(project_id)
        cfg_file = self.app_config.projects_dir / f"{project_id}.project.json"
        cfg_file.unlink(missing_ok=True)
        logger.info("Deleted project '%s' (%s)", project.name, project_id)

    def project_summary(self, project_id: str) -> dict[str, Any]:
        """Compute live metrics for a project."""
        classes: list[ClassDefinition] = self.class_manager.list_classes(project_id)
        img_row = self.db.query_one(
            """
            SELECT
                COUNT(*) AS total_images,
                SUM(CASE WHEN annotation_status != 'unannotated' AND annotation_status != 'failed' THEN 1 ELSE 0 END) AS processed_images,
                SUM(CASE WHEN annotation_status = 'approved' THEN 1 ELSE 0 END) AS approved_images,
                SUM(CASE WHEN is_corrupt = 1 THEN 1 ELSE 0 END) AS corrupt_images
            FROM images WHERE project_id = ?;
            """,
            (project_id,),
        )
        ann_row = self.db.query_one(
            """
            SELECT
                COUNT(*) AS total_annotations,
                SUM(CASE WHEN review_status = 'ai_generated' THEN 1 ELSE 0 END) AS pending_reviews,
                SUM(CASE WHEN review_status IN ('approved', 'corrected', 'manual') THEN 1 ELSE 0 END) AS trusted_annotations
            FROM annotations WHERE project_id = ? AND is_deleted = 0;
            """,
            (project_id,),
        )
        return {
            "class_count": len(classes),
            "total_images": int(img_row["total_images"] or 0) if img_row else 0,
            "processed_images": int(img_row["processed_images"] or 0) if img_row else 0,
            "approved_images": int(img_row["approved_images"] or 0) if img_row else 0,
            "corrupt_images": int(img_row["corrupt_images"] or 0) if img_row else 0,
            "total_annotations": int(ann_row["total_annotations"] or 0) if ann_row else 0,
            "pending_reviews": int(ann_row["pending_reviews"] or 0) if ann_row else 0,
            "trusted_annotations": int(ann_row["trusted_annotations"] or 0) if ann_row else 0,
        }

    def _write_project_config_file(self, project: Project) -> None:
        cfg_file = self.app_config.projects_dir / f"{project.id}.project.json"
        atomic_write_text(
            cfg_file,
            json.dumps(
                {
                    "id": project.id,
                    "name": project.name,
                    "task_type": project.task_type,
                    "dataset_root": project.dataset_root,
                    "config": project.config,
                    "updated_at": project.updated_at,
                },
                indent=2,
            ),
        )
