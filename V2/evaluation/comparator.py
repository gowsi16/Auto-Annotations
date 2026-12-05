"""Round 1 vs Round 2 evaluation comparator on a frozen validation set for V2."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from config.settings import V2Config
from core.database import V2Database
from core.exceptions import ValidationError
from core.image_io import atomic_write_json, atomic_write_text
from core.types import TaskType, new_uuid, utc_now_iso
from core.workers import CancellationToken
from training.seed_preparer import compute_validation_digest
from training.trainer import TrainingRoundResult, YoloTrainer


@dataclass(slots=True)
class RoundComparisonReport:
    project_id: str
    task_type: str
    validation_digest: str
    primary_metric: str
    round1_metrics: dict[str, float]
    round2_metrics: dict[str, float]
    deltas: dict[str, float]
    best_round: int
    best_checkpoint: str
    round2_improved: bool
    reason: str
    report_json_path: str = ""
    report_csv_path: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RoundComparator:
    """Evaluates Round 1 and Round 2 on the identical validation digest and preserves the winner."""

    def __init__(self, db: V2Database, config: V2Config, trainer: YoloTrainer) -> None:
        self.db = db
        self.config = config
        self.trainer = trainer

    def compare_rounds(
        self,
        *,
        project_id: str,
        round1: TrainingRoundResult,
        round2: TrainingRoundResult,
        frozen_data_yaml: Path,
        frozen_version_dir: Path,
        expected_validation_digest: str,
        task_type: str = TaskType.SEGMENTATION.value,
        imgsz: int = 640,
        device: str = "auto",
        token: CancellationToken | None = None,
    ) -> RoundComparisonReport:
        actual_digest = compute_validation_digest(Path(frozen_version_dir))
        if actual_digest != expected_validation_digest:
            raise ValidationError("Frozen validation set digest changed; cannot compare rounds fairly.")

        eval_root = self.config.projects_dir / project_id / "evaluations"
        eval_root.mkdir(parents=True, exist_ok=True)

        r1_metrics = self.trainer.evaluate_checkpoint(
            weights_path=Path(round1.best_checkpoint),
            data_yaml=frozen_data_yaml,
            task_type=task_type,
            imgsz=imgsz,
            device=device,
            eval_dir=eval_root / f"round1_{new_uuid()[:6]}",
            token=token,
        )
        r2_metrics = self.trainer.evaluate_checkpoint(
            weights_path=Path(round2.best_checkpoint),
            data_yaml=frozen_data_yaml,
            task_type=task_type,
            imgsz=imgsz,
            device=device,
            eval_dir=eval_root / f"round2_{new_uuid()[:6]}",
            token=token,
        )

        primary = "seg_mAP50-95" if (task_type == TaskType.SEGMENTATION.value and "seg_mAP50-95" in r1_metrics and "seg_mAP50-95" in r2_metrics) else "mAP50-95"
        r1_primary = float(r1_metrics.get(primary, r1_metrics.get("mAP50", 0.0)))
        r2_primary = float(r2_metrics.get(primary, r2_metrics.get("mAP50", 0.0)))
        r1_tie = float(r1_metrics.get("seg_mAP50" if primary.startswith("seg_") else "mAP50", 0.0))
        r2_tie = float(r2_metrics.get("seg_mAP50" if primary.startswith("seg_") else "mAP50", 0.0))

        # Strictly require Round 2 to exceed or tie-break higher; never assume Round 2 is better
        round2_improved = (r2_primary > r1_primary + 1e-6) or (
            abs(r2_primary - r1_primary) <= 1e-6 and r2_tie > r1_tie + 1e-6
        )
        if round2_improved:
            best_round = 2
            best_ckpt = round2.best_checkpoint
            reason = f"Round 2 improved {primary}: {r1_primary:.4f} -> {r2_primary:.4f}."
        else:
            best_round = 1
            best_ckpt = round1.best_checkpoint
            reason = f"Preserved Round 1 checkpoint ({primary}: Round 1={r1_primary:.4f} vs Round 2={r2_primary:.4f})."

        all_keys = sorted(set(r1_metrics) | set(r2_metrics))
        deltas = {k: round(float(r2_metrics.get(k, 0.0)) - float(r1_metrics.get(k, 0.0)), 4) for k in all_keys}

        stamp = new_uuid()[:8]
        json_path = self.config.reports_dir / f"round_comparison_{stamp}.json"
        csv_path = self.config.reports_dir / f"round_comparison_{stamp}.csv"

        report = RoundComparisonReport(
            project_id=project_id,
            task_type=task_type,
            validation_digest=expected_validation_digest,
            primary_metric=primary,
            round1_metrics=r1_metrics,
            round2_metrics=r2_metrics,
            deltas=deltas,
            best_round=best_round,
            best_checkpoint=best_ckpt,
            round2_improved=round2_improved,
            reason=reason,
            report_json_path=str(json_path),
            report_csv_path=str(csv_path),
        )
        atomic_write_json(json_path, report.to_dict())

        metric_cols = [
            "mAP50", "mAP50-95", "precision", "recall",
            "seg_mAP50", "seg_mAP50-95", "seg_precision", "seg_recall",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["round", "checkpoint", *metric_cols])
            w.writerow([1, round1.best_checkpoint, *(r1_metrics.get(m, "") for m in metric_cols)])
            w.writerow([2, round2.best_checkpoint, *(r2_metrics.get(m, "") for m in metric_cols)])

        self.db.execute(
            "INSERT INTO reports (id, project_id, report_type, file_path, summary_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (new_uuid(), project_id, "round_comparison", str(json_path), json.dumps(report.to_dict()), utc_now_iso()),
        )
        return report
