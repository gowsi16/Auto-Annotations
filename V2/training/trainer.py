"""YOLO Round 1 / Round 2 training and frozen-validation evaluator for V2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

from config.settings import V2Config
from core.database import V2Database
from core.exceptions import JobCancelledError, ValidationError
from core.image_io import atomic_write_json, atomic_write_text
from core.logging_config import get_logger
from core.types import JobStatus, TaskType, new_uuid, utc_now_iso
from core.workers import CancellationToken
from engines.registry import ModelRegistry
from engines.yolo.engine import release_torch_memory, resolve_device
from training.seed_preparer import PreparedDatasetVersion, compute_validation_digest

logger = get_logger("training.trainer")


@dataclass(slots=True)
class TrainingConfig:
    model_weights: Path
    task_type: str = TaskType.SEGMENTATION.value
    epochs: int = 10
    imgsz: int = 640
    batch: int = 4
    learning_rate: float = 0.01
    device: str = "auto"
    optimizer: str = "auto"
    patience: int = 50
    workers: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["model_weights"] = str(self.model_weights)
        return payload


@dataclass(slots=True)
class TrainingRoundResult:
    round_id: str
    round_number: int
    project_id: str
    status: str
    save_dir: str
    best_checkpoint: str
    last_checkpoint: str
    metrics: dict[str, float] = field(default_factory=dict)
    validation_digest: str = ""
    dataset_version_dir: str = ""
    model_record_id: str = ""


def extract_ultralytics_metrics(res: Any) -> dict[str, float]:
    """Extract detection and segmentation metrics cleanly from Ultralytics Train/Val outputs."""
    metrics: dict[str, float] = {}
    raw_dict = getattr(res, "results_dict", None)
    if isinstance(raw_dict, dict):
        for k, v in raw_dict.items():
            try:
                metrics[str(k)] = round(float(v), 4)
            except (TypeError, ValueError):
                pass

    box = getattr(res, "box", None)
    if box is not None:
        for src, dst in (("map50", "mAP50"), ("map", "mAP50-95"), ("mp", "precision"), ("mr", "recall")):
            val = getattr(box, src, None)
            if val is not None:
                metrics[dst] = round(float(val), 4)

    seg = getattr(res, "seg", None)
    if seg is not None:
        for src, dst in (
            ("map50", "seg_mAP50"),
            ("map", "seg_mAP50-95"),
            ("mp", "seg_precision"),
            ("mr", "seg_recall"),
        ):
            val = getattr(seg, src, None)
            if val is not None:
                metrics[dst] = round(float(val), 4)
    return metrics


class YoloTrainer:
    """Runs YOLO detection/segmentation training and frozen validation in background-safe mode."""

    def __init__(self, db: V2Database, config: V2Config, registry: ModelRegistry) -> None:
        self.db = db
        self.config = config
        self.registry = registry

    def train_round(
        self,
        *,
        project_id: str,
        prepared: PreparedDatasetVersion,
        train_cfg: TrainingConfig,
        progress_cb: Callable[[int, int, str], None] | None = None,
        token: CancellationToken | None = None,
    ) -> TrainingRoundResult:
        weights = Path(train_cfg.model_weights).expanduser().resolve()
        if not weights.is_file():
            raise ValidationError(f"Base YOLO weights not found: {weights}")
        yaml_path = Path(prepared.data_yaml)
        if not yaml_path.is_file():
            raise ValidationError(f"Prepared data.yaml not found: {yaml_path}")
        if compute_validation_digest(Path(prepared.version_dir)) != prepared.validation_digest:
            raise ValidationError("Validation files changed after dataset preparation.")

        token = token or CancellationToken()
        token.check_point()

        round_id = new_uuid()
        now = utc_now_iso()
        run_root = self.config.projects_dir / project_id / "training"
        run_name = f"round_{prepared.round_number}_{round_id[:8]}"
        run_root.mkdir(parents=True, exist_ok=True)

        self.db.execute(
            """
            INSERT INTO training_rounds (
                id, project_id, round_number, dataset_version_dir, validation_digest,
                base_checkpoint, task_type, status, config_json, created_at, started_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                round_id, project_id, prepared.round_number, prepared.version_dir,
                prepared.validation_digest, str(weights), train_cfg.task_type,
                JobStatus.RUNNING.value, json.dumps(train_cfg.to_dict()), now, now,
            ),
        )

        log_lines: list[str] = [
            f"Round {prepared.round_number} training started at {now}",
            f"Weights: {weights} | Task: {train_cfg.task_type} | Data: {yaml_path}",
            f"Config: {json.dumps(train_cfg.to_dict())}",
        ]
        try:
            from ultralytics import YOLO  # type: ignore

            eff_device = resolve_device(train_cfg.device)
            model = YOLO(str(weights))
            expected_task = "segment" if train_cfg.task_type == TaskType.SEGMENTATION.value else "detect"
            actual_task = str(getattr(model, "task", expected_task)).lower()
            if actual_task != expected_task:
                raise ValidationError(
                    f"Checkpoint '{weights.name}' task '{actual_task}' mismatches '{expected_task}'."
                )

            def on_epoch_end(trainer: Any) -> None:
                ep = int(getattr(trainer, "epoch", 0)) + 1
                msg = f"Round {prepared.round_number} Epoch {ep}/{train_cfg.epochs}"
                log_lines.append(f"{msg} | metrics={getattr(trainer, 'metrics', {})}")
                if progress_cb:
                    progress_cb(ep, train_cfg.epochs, msg)
                token.check_point()

            model.add_callback("on_fit_epoch_end", on_epoch_end)
            model.add_callback("on_train_batch_end", lambda _t: token.check_point())

            results = model.train(
                data=str(yaml_path),
                epochs=int(train_cfg.epochs),
                imgsz=int(train_cfg.imgsz),
                batch=int(train_cfg.batch),
                device=eff_device,
                lr0=float(train_cfg.learning_rate),
                optimizer=str(train_cfg.optimizer),
                patience=int(train_cfg.patience),
                workers=int(train_cfg.workers),
                project=str(run_root),
                name=run_name,
                exist_ok=False,
                verbose=False,
            )

            save_dir = Path(getattr(results, "save_dir", run_root / run_name))
            best_pt = save_dir / "weights" / "best.pt"
            last_pt = save_dir / "weights" / "last.pt"
            chosen = best_pt if best_pt.is_file() else last_pt
            if not chosen.is_file():
                raise ValidationError("Training completed without producing best.pt or last.pt.")

            metrics = extract_ultralytics_metrics(results)
            artifacts = {
                "save_dir": str(save_dir),
                "results_csv": str(save_dir / "results.csv"),
                "metrics_json": str(save_dir / "metrics.json"),
                "config_json": str(save_dir / "train_config.json"),
                "log_file": str(save_dir / "training.log"),
            }
            atomic_write_json(save_dir / "metrics.json", metrics)
            atomic_write_json(save_dir / "train_config.json", train_cfg.to_dict())
            atomic_write_text(save_dir / "training.log", "\n".join(log_lines) + "\n")

            model_rec = self.registry.register_checkpoint(
                chosen,
                name=f"Round {prepared.round_number} ({chosen.stem}_{round_id[:6]})",
                version=f"round-{prepared.round_number}",
            )

            finished = utc_now_iso()
            self.db.execute(
                """
                UPDATE training_rounds
                SET status = ?, best_checkpoint = ?, last_checkpoint = ?,
                    metrics_json = ?, artifacts_json = ?, finished_at = ?
                WHERE id = ?
                """,
                (
                    JobStatus.COMPLETED.value,
                    str(best_pt if best_pt.is_file() else chosen),
                    str(last_pt if last_pt.is_file() else chosen),
                    json.dumps(metrics),
                    json.dumps(artifacts),
                    finished,
                    round_id,
                ),
            )
            del model
            release_torch_memory()
            return TrainingRoundResult(
                round_id=round_id,
                round_number=prepared.round_number,
                project_id=project_id,
                status=JobStatus.COMPLETED.value,
                save_dir=str(save_dir),
                best_checkpoint=str(best_pt if best_pt.is_file() else chosen),
                last_checkpoint=str(last_pt if last_pt.is_file() else chosen),
                metrics=metrics,
                validation_digest=prepared.validation_digest,
                dataset_version_dir=prepared.version_dir,
                model_record_id=model_rec.id,
            )
        except Exception as exc:
            status = JobStatus.CANCELLED.value if isinstance(exc, JobCancelledError) else JobStatus.FAILED.value
            self.db.execute(
                "UPDATE training_rounds SET status = ?, notes = ?, finished_at = ? WHERE id = ?",
                (status, str(exc), utc_now_iso(), round_id),
            )
            raise

    def evaluate_checkpoint(
        self,
        *,
        weights_path: Path,
        data_yaml: Path,
        task_type: str = TaskType.SEGMENTATION.value,
        imgsz: int = 640,
        device: str = "auto",
        eval_dir: Path | None = None,
        token: CancellationToken | None = None,
    ) -> dict[str, float]:
        """Validate a trained checkpoint on a frozen YOLO dataset YAML."""
        ckpt = Path(weights_path).expanduser().resolve()
        if not ckpt.is_file():
            raise ValidationError(f"Checkpoint not found for evaluation: {ckpt}")
        if not Path(data_yaml).is_file():
            raise ValidationError(f"Evaluation data.yaml not found: {data_yaml}")

        token = token or CancellationToken()
        token.check_point()

        from ultralytics import YOLO  # type: ignore

        eff_device = resolve_device(device)
        model = YOLO(str(ckpt))
        expected = "segment" if task_type == TaskType.SEGMENTATION.value else "detect"
        if str(getattr(model, "task", expected)).lower() != expected:
            raise ValidationError(f"Checkpoint '{ckpt.name}' task does not match '{expected}'.")
        model.add_callback("on_val_batch_end", lambda _v: token.check_point())

        out_parent = eval_dir.parent if eval_dir else ckpt.parent.parent
        out_name = eval_dir.name if eval_dir else f"eval_{new_uuid()[:8]}"
        val_res = model.val(
            data=str(data_yaml),
            imgsz=int(imgsz),
            device=eff_device,
            workers=0,
            plots=False,
            verbose=False,
            project=str(out_parent),
            name=out_name,
            exist_ok=True,
        )
        metrics = extract_ultralytics_metrics(val_res)
        del model
        release_torch_memory()
        return metrics

    def list_rounds(self, project_id: str) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT * FROM training_rounds WHERE project_id = ? ORDER BY round_number ASC, created_at DESC",
            (project_id,),
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": str(r["id"]),
                    "round_number": int(r["round_number"]),
                    "status": str(r["status"]),
                    "dataset_version_dir": str(r["dataset_version_dir"]),
                    "validation_digest": str(r["validation_digest"]),
                    "best_checkpoint": str(r["best_checkpoint"]),
                    "last_checkpoint": str(r["last_checkpoint"]),
                    "metrics": json.loads(str(r["metrics_json"] or "{}")),
                    "config": json.loads(str(r["config_json"] or "{}")),
                    "artifacts": json.loads(str(r["artifacts_json"] or "{}")),
                    "created_at": str(r["created_at"]),
                }
            )
        return out
