"""Round 2 active-learning retraining coordinator for V2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from config.settings import V2Config
from core.database import V2Database
from core.types import TaskType
from core.workers import CancellationToken
from evaluation.comparator import RoundComparator, RoundComparisonReport
from training.seed_preparer import PreparedDatasetVersion, SeedDatasetPreparer
from training.trainer import TrainingConfig, TrainingRoundResult, YoloTrainer


@dataclass(slots=True)
class Round2RetrainOutput:
    prepared_dataset: PreparedDatasetVersion
    round2_result: TrainingRoundResult
    comparison: RoundComparisonReport


class ActiveLearningRetrainer:
    """Builds Round 2 dataset from reviewed corrections, fine-tunes from Round 1, and compares fairly."""

    def __init__(
        self,
        db: V2Database,
        config: V2Config,
        preparer: SeedDatasetPreparer,
        trainer: YoloTrainer,
        comparator: RoundComparator,
    ) -> None:
        self.db = db
        self.config = config
        self.preparer = preparer
        self.trainer = trainer
        self.comparator = comparator

    def run_round2(
        self,
        *,
        project_id: str,
        dataset_ids: list[str],
        round1_prepared: PreparedDatasetVersion,
        round1_result: TrainingRoundResult,
        task_type: str = TaskType.SEGMENTATION.value,
        epochs: int = 10,
        imgsz: int = 640,
        batch: int = 4,
        learning_rate: float = 0.005,
        device: str = "auto",
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> Round2RetrainOutput:
        if progress_cb:
            progress_cb(0, epochs + 2, "Preparing Round 2 dataset with frozen validation set...")

        prep2 = self.preparer.prepare_round_dataset(
            project_id=project_id,
            dataset_ids=dataset_ids,
            round_number=2,
            task_type=task_type,
            previous_version_dir=Path(round1_prepared.version_dir),
        )

        round2_res = self.trainer.train_round(
            project_id=project_id,
            prepared=prep2,
            train_cfg=TrainingConfig(
                model_weights=Path(round1_result.best_checkpoint),
                task_type=task_type,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                learning_rate=learning_rate,
                device=device,
                workers=0,
            ),
            progress_cb=progress_cb,
            token=token,
        )

        if progress_cb:
            progress_cb(epochs + 1, epochs + 2, "Evaluating Round 1 vs Round 2 on frozen validation set...")

        comparison = self.comparator.compare_rounds(
            project_id=project_id,
            round1=round1_result,
            round2=round2_res,
            frozen_data_yaml=Path(round1_prepared.data_yaml),
            frozen_version_dir=Path(round1_prepared.version_dir),
            expected_validation_digest=round1_prepared.validation_digest,
            task_type=task_type,
            imgsz=imgsz,
            device=device,
            token=token,
        )
        if progress_cb:
            progress_cb(epochs + 2, epochs + 2, comparison.reason)
        return Round2RetrainOutput(prepared_dataset=prep2, round2_result=round2_res, comparison=comparison)
