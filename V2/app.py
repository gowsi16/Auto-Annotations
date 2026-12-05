"""V2ApplicationContext tying together all local YOLO + SAM + Active Learning engines."""

from __future__ import annotations

from pathlib import Path
import sys

_V2_DIR = Path(__file__).resolve().parent
if str(_V2_DIR) not in sys.path:
    sys.path.insert(0, str(_V2_DIR))

from PySide6.QtCore import QObject, QThreadPool, Signal

from active_learning.sampler import ActiveLearningEngine
from annotation.final_annotator import FinalAutoAnnotator
from annotation.intelligence import AnnotationIntelligenceEngine
from config.settings import ConfigManager, V2Config
from core.database import V2Database
from core.logging_config import configure_logging
from core.project_service import ProjectService
from dataset.importer import DatasetManager
from dataset.inspector import DatasetInspector
from engines.registry import ModelRegistry
from engines.sam.engine import SamEngine
from engines.yolo.engine import YoloEngine
from evaluation.comparator import RoundComparator
from evaluation.validator import DatasetValidator
from export.yolo_exporter import YoloDatasetExporter
from review.service import ReviewService
from training.retrainer import ActiveLearningRetrainer
from training.seed_preparer import SeedDatasetPreparer
from training.trainer import YoloTrainer


class V2Signals(QObject):
    """Cross-page reactive Qt signals."""

    project_changed = Signal(str)
    datasets_updated = Signal(str)
    models_updated = Signal()
    annotations_updated = Signal(str)
    training_updated = Signal(str)
    reports_updated = Signal(str)


class V2ApplicationContext:
    """Isolated dependency container for Auto-Annotations V2 (YOLO + SAM + Active Learning only)."""

    def __init__(self, workspace_root: Path | None = None, auto_discover_models: bool = True) -> None:
        self.config_manager = ConfigManager(workspace_root=workspace_root)
        self.config: V2Config = self.config_manager.config
        configure_logging(self.config.logs_dir)

        self.db = V2Database(self.config.database_path)
        self.signals = V2Signals()
        self.thread_pool = QThreadPool.globalInstance()
        self.thread_pool.setMaxThreadCount(2)

        self.projects = ProjectService(self.db)
        self.datasets = DatasetManager(self.db, self.config)
        self.inspector = DatasetInspector(self.db, self.datasets)
        self.models = ModelRegistry(self.db, self.config)

        self.yolo_engine = YoloEngine()
        self.sam_engine = SamEngine(device=self.config.default_device, imgsz=self.config.sam_imgsz)
        self.intelligence = AnnotationIntelligenceEngine(self.db, self.config, self.yolo_engine, self.sam_engine)
        self.final_annotator = FinalAutoAnnotator(self.db, self.config, self.intelligence)

        self.seed_preparer = SeedDatasetPreparer(self.db, self.config)
        self.trainer = YoloTrainer(self.db, self.config, self.models)
        self.comparator = RoundComparator(self.db, self.config, self.trainer)
        self.retrainer = ActiveLearningRetrainer(self.db, self.config, self.seed_preparer, self.trainer, self.comparator)

        self.active_learning = ActiveLearningEngine(self.db, self.config)
        self.review = ReviewService(self.db)
        self.exporter = YoloDatasetExporter(self.db, self.datasets)
        self.validator = DatasetValidator()

        self.active_project_id: str | None = None
        self.active_reference_dataset_id: str | None = None
        self.active_target_dataset_id: str | None = None
        self.active_round1_prepared: object | None = None
        self.active_round1_result: object | None = None
        self.active_best_checkpoint: str | None = None
        self.active_review_queue_ids: list[str] = []

        if auto_discover_models:
            self.models.discover_local_models(include_shared_models=True)

        existing_projects = self.projects.list_projects()
        if existing_projects:
            self.set_active_project(existing_projects[0].id)

    def set_active_project(self, project_id: str | None) -> None:
        self.active_project_id = project_id
        self.active_reference_dataset_id = None
        self.active_target_dataset_id = None
        self.active_round1_prepared = None
        self.active_round1_result = None
        self.active_best_checkpoint = None
        if project_id:
            refs = self.datasets.list_datasets(project_id, role="reference")
            tgts = self.datasets.list_datasets(project_id, role="target")
            self.active_reference_dataset_id = refs[0].id if refs else None
            self.active_target_dataset_id = tgts[0].id if tgts else None
            self._restore_project_training_state(project_id)
        self.signals.project_changed.emit(project_id or "")

    def _restore_project_training_state(self, project_id: str) -> None:
        """Restore latest prepared Round 1 dataset and completed training rounds across restarts."""
        import json
        from training.seed_preparer import PreparedDatasetVersion
        from training.trainer import TrainingRoundResult

        ds_root = self.config.projects_dir / project_id / "datasets"
        if ds_root.is_dir():
            r1_dirs = sorted(
                (p for p in ds_root.glob("round_1_*") if (p / "manifest.json").is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if r1_dirs:
                vdir = r1_dirs[0]
                try:
                    m = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
                    members = m.get("members", [])
                    self.active_round1_prepared = PreparedDatasetVersion(
                        round_number=1,
                        version_dir=str(vdir),
                        data_yaml=str(vdir / "data.yaml"),
                        manifest_path=str(vdir / "manifest.json"),
                        validation_digest=str(m.get("validation_digest", "")),
                        train_images=sum(1 for x in members if x.get("split") == "train"),
                        val_images=sum(1 for x in members if x.get("split") == "val"),
                        total_annotations=0,
                        dropped_images=dict(m.get("dropped_images", {})),
                    )
                except Exception:
                    pass

        rounds = self.trainer.list_rounds(project_id)
        completed = [r for r in rounds if r.get("status") == "completed" and r.get("best_checkpoint")]
        for r in completed:
            if r["round_number"] == 1:
                self.active_round1_result = TrainingRoundResult(
                    round_id=r["id"],
                    round_number=1,
                    project_id=project_id,
                    status=r["status"],
                    save_dir=r["artifacts"].get("save_dir", ""),
                    best_checkpoint=r["best_checkpoint"],
                    last_checkpoint=r["last_checkpoint"],
                    metrics=r["metrics"],
                    validation_digest=r["validation_digest"],
                    dataset_version_dir=r["dataset_version_dir"],
                )
        if completed:
            self.active_best_checkpoint = completed[-1]["best_checkpoint"]

    def shutdown(self) -> None:
        try:
            self.yolo_engine.unload()
        except Exception:
            pass
        try:
            self.sam_engine.unload()
        except Exception:
            pass
        self.thread_pool.waitForDone(3000)
        self.db.close_all()
