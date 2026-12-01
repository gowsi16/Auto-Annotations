"""Application service container and reactive state signals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThreadPool, Signal

from app.core.annotation_types import DatasetRole
from app.core.config import AppConfig, ConfigManager, get_install_dir
from app.core.logging_config import configure_logging
from app.database.connection import DatabaseManager
from app.database.migrations.migrator import MigrationRunner
from app.database.repositories import SettingsRepository
from app.modules.annotation_engine.service import AnnotationEngine
from app.modules.class_manager.service import ClassManager
from app.modules.dataset_inspector.service import DatasetInspector
from app.modules.dataset_manager.service import DatasetManager
from app.modules.export_engine.service import ExportEngine
from app.modules.gemini_vision.gemini_settings import (
    GeminiSettingsManager,
    resolve_default_gemini_key_file,
)
from app.modules.gpt_vision.combined_predictor import CombinedPredictionEngine
from app.modules.gpt_vision.gpt_cost_tracker import GptCostTracker
from app.modules.gpt_vision.gpt_settings import GptSettingsManager, resolve_default_api_key_file
from app.modules.hardware_manager.hardware_service import HardwareManager
from app.modules.inference_engine.service import InferenceEngine
from app.modules.model_registry.service import ModelRegistry
from app.modules.project_manager.service import ProjectManager
from app.modules.reference_engine.service import ReferenceAnnotationEngine
from app.modules.refinement_engine.service import RefinementEngine
from app.modules.review_engine.service import ReviewEngine
from app.modules.training_engine.service import TrainingEngine


class AppStateSignals(QObject):
    """Cross-page Qt signals emitted when projects, datasets, models, or annotations change."""

    active_project_changed = Signal(str)
    projects_updated = Signal()
    datasets_updated = Signal(str)  # project_id
    models_updated = Signal()
    jobs_updated = Signal()
    annotations_updated = Signal(str)  # project_id
    settings_updated = Signal()


class AppContext:
    """Dependency container tying together infrastructure, data, AI, and application layers."""

    def __init__(
        self,
        storage_root: Path | None = None,
        persist_bootstrap: bool = True,
        auto_discover_models: bool = False,
        api_key_file: Path | None = None,
        gemini_api_key_file: Path | None = None,
    ) -> None:
        self.config_manager = ConfigManager(storage_root=storage_root, persist_bootstrap=persist_bootstrap)
        self.config: AppConfig = self.config_manager.config
        configure_logging(self.config.logs_dir)

        self.db = DatabaseManager(self.config.database_path)
        self.migrator = MigrationRunner(self.db)
        self.migrator.apply_pending()

        eff_key_file = api_key_file if api_key_file is not None else (resolve_default_api_key_file() if persist_bootstrap else None)
        eff_gem_file = (
            gemini_api_key_file
            if gemini_api_key_file is not None
            else (resolve_default_gemini_key_file() if persist_bootstrap else None)
        )
        self.settings_repo = SettingsRepository(self.db)
        self.gpt_settings_manager = GptSettingsManager(self.settings_repo, api_key_file=eff_key_file)
        self.gemini_settings_manager = GeminiSettingsManager(self.settings_repo, api_key_file=eff_gem_file)
        self.gpt_cost_tracker = GptCostTracker(self.db)

        self.hardware_manager = HardwareManager()
        self.project_manager = ProjectManager(self.db, self.config)
        self.class_manager = ClassManager(self.db)
        self.dataset_manager = DatasetManager(self.db, self.config)
        self.dataset_inspector = DatasetInspector(self.db)

        self.signals = AppStateSignals()
        self.thread_pool = QThreadPool.globalInstance()
        self.thread_pool.setMaxThreadCount(2)  # Conservative for 8 GB RAM laptops

        self.active_project_id: str | None = None
        self.active_dataset_id: str | None = None
        self.active_reference_dataset_id: str | None = None
        self.active_target_dataset_id: str | None = None

        self.model_registry = ModelRegistry(self.db)
        self.inference_engine = InferenceEngine(
            self.db,
            self.config,
            self.model_registry,
            gpt_settings_manager=self.gpt_settings_manager,
            gemini_settings_manager=self.gemini_settings_manager,
        )
        self.refinement_engine = RefinementEngine(self.config, self.model_registry)
        self.review_engine = ReviewEngine(self.db)
        self.annotation_engine = AnnotationEngine(
            self.db,
            self.config,
            self.inference_engine,
            self.refinement_engine,
            gpt_cost_tracker=self.gpt_cost_tracker,
            gpt_settings_manager=self.gpt_settings_manager,
        )
        self.export_engine = ExportEngine(self.db, self.config)
        self.reference_engine = ReferenceAnnotationEngine(
            self.db,
            self.project_manager,
            self.review_engine,
            self.export_engine,
        )
        self.combined_predictor = CombinedPredictionEngine(
            db=self.db,
            app_config=self.config,
            model_registry=self.model_registry,
            inference_engine=self.inference_engine,
            refinement_engine=self.refinement_engine,
            reference_engine=self.reference_engine,
            settings_manager=self.gpt_settings_manager,
            cost_tracker=self.gpt_cost_tracker,
            gemini_settings_manager=self.gemini_settings_manager,
        )
        self.training_engine = TrainingEngine(
            self.db,
            self.config,
            self.export_engine,
            self.annotation_engine,
        )

        if auto_discover_models:
            self.discover_default_models()

        projects = self.project_manager.list_projects()
        if projects:
            self.active_project_id = projects[0].id
            self.sync_role_datasets(projects[0].id)

    def sync_role_datasets(self, project_id: str | None) -> None:
        """Select sensible active reference, target, and fallback dataset IDs for `project_id`."""
        self.active_dataset_id = None
        self.active_reference_dataset_id = None
        self.active_target_dataset_id = None
        if not project_id:
            return
        datasets = self.dataset_manager.list_datasets(project_id)
        if not datasets:
            return
        refs = [d for d in datasets if getattr(d, "role", DatasetRole.TARGET.value) == DatasetRole.REFERENCE.value]
        targets = [d for d in datasets if getattr(d, "role", DatasetRole.TARGET.value) == DatasetRole.TARGET.value]
        self.active_reference_dataset_id = refs[0].id if refs else None
        self.active_target_dataset_id = targets[0].id if targets else None
        self.active_dataset_id = targets[0].id if targets else datasets[0].id

    def discover_default_models(self) -> None:
        """Register local bundled weights in `models/` and the GPT/Gemini Vision API providers."""
        models_dir = get_install_dir() / "models"
        if models_dir.exists():
            self.model_registry.discover_local_models(models_dir)
        gpt_cfg = self.gpt_settings_manager.load()
        self.model_registry.register_gpt_vision_provider(model_id=gpt_cfg.model_id)
        gem_cfg = self.gemini_settings_manager.load()
        self.model_registry.register_gemini_vision_provider(model_id=gem_cfg.model_id)

    def set_active_project(self, project_id: str | None) -> None:
        if project_id == self.active_project_id:
            return
        self.active_project_id = project_id
        self.sync_role_datasets(project_id)
        self.signals.active_project_changed.emit(project_id or "")

    def shutdown(self) -> None:
        """Unload models, wait briefly for worker threads, and close database connections."""
        if self.inference_engine is not None:
            try:
                self.inference_engine.unload_all()
            except Exception:
                pass
        if getattr(self, "refinement_engine", None) is not None:
            try:
                self.refinement_engine.unload()
            except Exception:
                pass
        self.thread_pool.waitForDone(3000)
        self.db.close_all()
