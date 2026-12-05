"""Persistent, project-scoped dataset and active learning workflow."""

from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import psutil

from app.core.annotation_types import new_uuid, utc_now_iso
from app.core.exceptions import JobCancelledError, ValidationError
from app.modules.dataset_inspector.grouping import image_groups
from app.modules.dataset_inspector.preparation import (
    DatasetPreparation, validation_digest, write_csv, write_inspection, write_json,
)
from app.modules.training_engine.active_learning import rank_images
from app.workers.base_worker import CancellationToken


ROUND_STAGES = ("prepare", "train", "evaluate", "predict", "select", "review")
FINAL_STAGES = ("compare", "auto_annotate", "validate", "export")


class LearningPipeline:
    def __init__(self, context):
        self.ctx = context
        self.db = context.db
        self.training = context.training_engine
        self.preparation = DatasetPreparation(context)
        self.recover()

    def create(self, project_id, config):
        for role in ("reference", "target"):
            dataset = self.training.dataset_repo.get(config[f"{role}_id"])
            if dataset is None or dataset.project_id != project_id or dataset.role != role:
                raise ValidationError(f"Select a {role} dataset from the active project.")
        if config["task"] not in {"detection", "segmentation"}:
            raise ValidationError("Choose detection or segmentation.")
        identifier = new_uuid()
        with self.db.transaction() as conn:
            conn.execute("INSERT INTO learning_pipelines VALUES (?, ?, ?, ?)",
                         (identifier, project_id, json.dumps(config), utc_now_iso()))
        return identifier

    def list(self, project_id):
        return self.db.query_all(
            "SELECT * FROM learning_pipelines WHERE project_id=? ORDER BY created_at DESC", (project_id,)
        )

    def history(self, identifier):
        return self.db.query_all(
            "SELECT * FROM learning_stage_attempts WHERE pipeline_id=? ORDER BY started_at DESC", (identifier,)
        )

    def recover(self):
        """Release interrupted attempts while leaving jobs from live processes alone."""
        rows = self.db.query_all(
            """SELECT id,owner_pid,owner_started FROM learning_stage_attempts
               WHERE status IN ('QUEUED','RUNNING','PAUSED')"""
        )
        for row in rows:
            try:
                if row["owner_pid"] and psutil.Process(row["owner_pid"]).create_time() == row["owner_started"]:
                    continue
            except psutil.AccessDenied:
                continue
            except psutil.NoSuchProcess:
                pass
            with self.db.transaction() as conn:
                conn.execute(
                    """UPDATE learning_stage_attempts SET status='FAILED', finished_at=?, progress=?
                       WHERE id=? AND status IN ('QUEUED','RUNNING','PAUSED')""",
                    (utc_now_iso(), "Interrupted process. Retry this stage to continue.", row["id"]),
                )

    def result(self, identifier, number, stage, required=True):
        row = self.db.query_one(
            """SELECT result_json FROM learning_stage_attempts
               WHERE pipeline_id=? AND round_number=? AND stage=? AND status='COMPLETED'
               ORDER BY started_at DESC LIMIT 1""", (identifier, number, stage),
        )
        if row:
            return json.loads(row["result_json"])
        if required:
            raise ValidationError(f"Complete {stage.replace('_', ' ')} in round {number} first.")
        return None

    def run(self, identifier, number, stage, *, progress_cb=None, token=None):
        pipeline = self.db.query_one("SELECT * FROM learning_pipelines WHERE id=?", (identifier,))
        if not pipeline or stage not in ("inspect", *ROUND_STAGES, *FINAL_STAGES) or number < 1:
            raise ValidationError("Invalid pipeline, round, or stage.")
        number = 1 if stage == "inspect" else number
        existing = self.result(identifier, number, stage, required=False)
        if existing is not None:
            return existing
        attempt = new_uuid()
        token = token or CancellationToken()
        with self.db.transaction() as conn:
            conn.execute(
                """INSERT INTO learning_stage_attempts
                   (id,pipeline_id,round_number,stage,status,started_at,owner_pid,owner_started)
                   VALUES(?,?,?,?,'RUNNING',?,?,?)""",
                (attempt, identifier, number, stage, utc_now_iso(), os.getpid(), psutil.Process().create_time()),
            )
        path = (self.ctx.config.projects_dir / pipeline["project_id"] / "learning" / identifier
                / f"round-{number}" / f"{stage}-{attempt}")
        def update(status, message, result=None):
            with self.db.transaction() as conn:
                conn.execute(
                    """UPDATE learning_stage_attempts SET status=?,progress=?,
                       result_json=?,finished_at=? WHERE id=?""",
                    (status, message, json.dumps(result or {}),
                     None if status in {"RUNNING", "PAUSED"} else utc_now_iso(), attempt),
                )

        def report(current, total, message):
            update("RUNNING", f"{current}/{total} {message}")
            if progress_cb:
                progress_cb(current, total, message)

        try:
            path.mkdir(parents=True)
            token.check_point()
            output = self._execute(pipeline["project_id"], json.loads(pipeline["config_json"]),
                                   identifier, number, stage, path, report, token)
            output["directory"] = str(path)
            write_json(path / "stage_result.json", output)
            update("COMPLETED", "Completed", output)
            return output
        except Exception as exc:
            update("CANCELLED" if isinstance(exc, JobCancelledError) else "FAILED", str(exc),
                   {"directory": str(path)})
            raise

    def resume_round(self, identifier, number, *, progress_cb=None, token=None):
        """Run the unfinished round stages up to the human review boundary."""
        if self.result(identifier, 1, "inspect", required=False) is None:
            self.run(identifier, 1, "inspect", progress_cb=progress_cb, token=token)
        for stage in ROUND_STAGES[:-1]:
            self.run(identifier, number, stage, progress_cb=progress_cb, token=token)
        return self.result(identifier, number, "select")

    def _execute(self, project_id, config, identifier, number, stage, path, progress, token):
        ref, target, task = (config[key] for key in ("reference_id", "target_id", "task"))

        def result(stage_name, round_number=number):
            return self.result(identifier, round_number, stage_name)

        if stage == "inspect":
            reports = {}
            for index, (role, dataset_id) in enumerate((("reference", ref), ("target", target)), 1):
                token.check_point()
                reports[role] = self.ctx.dataset_inspector.inspect_dataset(dataset_id, reverify_files=True)
                progress(index, 2, f"Inspected {role} dataset")
            write_inspection(path, reports)
            return {"reports": {role: data.total_images for role, data in reports.items()}}
        if stage == "prepare":
            result("inspect", 1)
            previous, reviewed = None, []
            if number > 1:
                previous = Path(result("prepare", number - 1)["dataset_yaml"]).parent
                reviewed = result("review", number - 1)["image_ids"]
            return self.preparation.build(
                project_id, ref, target, task, path / "dataset", seed=int(config.get("seed", 42)),
                val_ratio=float(config.get("validation_fraction", 0.2)),
                image_size=int(config.get("letterbox_size", 0)), previous=previous,
                review_ids=reviewed, token=token,
            )
        if stage in {"train", "evaluate"}:
            prepared = result("prepare")
            yaml_file = Path(prepared["dataset_yaml"])
            if validation_digest(yaml_file.parent) != prepared["validation_digest"]:
                raise ValidationError("Validation images or labels changed after dataset preparation.")
            settings = dict(config.get("training", {}))
            if stage == "train":
                weights = config["weights"] if number == 1 else result("train", number - 1)["weights"]
                run = self.training.start_yolo_training(
                    project_id, ref, f"Round {number}", Path(weights), task_type=task,
                    data_yaml=yaml_file, progress_cb=progress, token=token, **settings,
                )
                record = self.ctx.model_registry.register_model(
                    f"Round {number} · {run.id[:8]}", run.artifact_path, adapter_type=f"yolo_{task}",
                    task_type=task, probe_capabilities=False,
                )
                return {"run_id": run.id, "weights": run.artifact_path, "model_id": record.id,
                        "artifacts": run.params}
            trained = result("train")
            run = self.training.validate_model_on_dataset(
                project_id, ref, Path(trained["weights"]), task_type=task, data_yaml=yaml_file,
                imgsz=settings.get("imgsz", 640), device=settings.get("device", "cpu"), token=token,
            )
            original_run = self.training.run_repo.get(trained["run_id"])
            output = {"run_id": run.id, "round": number, "validation_digest": prepared["validation_digest"],
                      "model_id": trained["model_id"], "metrics": run.metrics, "artifacts": run.params,
                      "weights_bytes": Path(trained["weights"]).stat().st_size,
                      "training_duration_sec": (
                          datetime.fromisoformat(original_run.finished_at)
                          - datetime.fromisoformat(original_run.started_at)
                      ).total_seconds()}
            write_json(path / "evaluation_report.json", output)
            (path / "evaluation_report.txt").write_text(json.dumps(output, indent=2), encoding="utf-8")
            return output
        if stage in {"predict", "auto_annotate"}:
            model_id = result("evaluate")["model_id"] if stage == "predict" else result("compare")["best_model_id"]
            return self._predict(project_id, ref, target, config, model_id, path, progress, token)
        if stage == "select":
            result("predict")
            counts = Counter(self.ctx.dataset_inspector.inspect_dataset(ref).class_distribution)
            ranked = rank_images(
                self.training.image_repo.list_by_dataset(target),
                self.training.ann_repo.list_by_image, config.get("strategy", "confidence"),
                int(config.get("review_limit", 25)), counts,
            )
            write_json(path / "review_queue.json", ranked)
            return {"image_ids": [row["image_id"] for row in ranked], "target_id": target}
        if stage == "review":
            selected = result("select")
            unresolved = []
            completed = []
            for image_id in selected["image_ids"]:
                image = self.training.image_repo.get(image_id)
                if image and image.annotation_status in {"approved", "rejected"}:
                    completed.append(image_id)
                else:
                    unresolved.append(image.file_name if image else image_id)
            if unresolved:
                raise ValidationError(f"Review {len(unresolved)} remaining images: {', '.join(unresolved[:5])}")
            return {"image_ids": completed}
        if stage == "compare":
            evaluations = [result("evaluate", index) for index in range(1, number + 1)]
            if len({item["validation_digest"] for item in evaluations}) != 1:
                raise ValidationError("Model comparison requires the same frozen validation set.")
            metric = "metrics/mAP50-95(M)" if task == "segmentation" else "mAP50-95"
            if any(metric not in item["metrics"] for item in evaluations):
                raise ValidationError(f"Evaluation did not provide {metric}.")
            best = max(evaluations, key=lambda item: item["metrics"][metric])
            keys = sorted({key for item in evaluations for key in item["metrics"]})
            write_csv(path / "model_comparison.csv", ["round", "model_id", *keys], (
                [item["round"], item["model_id"], *(item["metrics"].get(key) for key in keys)]
                for item in evaluations
            ))
            write_json(path / "evaluation_report.json", evaluations)
            return {"best_model_id": best["model_id"], "best_round": best["round"], "metric": metric}
        if stage == "validate":
            result("auto_annotate")
            report = self.ctx.dataset_inspector.inspect_dataset(target, reverify_files=True)
            write_inspection(path, {"target": report})
            invalid = report.corrupt_images + len(report.invalid_label_issues) + len(report.leakage_groups)
            (path / "validation_report.txt").write_text(
                f"Blocking issues: {invalid}\nImage statuses: {report.status_counts}\n", encoding="utf-8"
            )
            if invalid:
                raise ValidationError(f"Target validation found {invalid} issues. See dataset_report.json.")
            return {"image_statuses": report.status_counts}
        result("validate")
        trusted_ids = {image.id for image in self.training.image_repo.list_by_dataset(target)
                       if image.annotation_status == "approved" and not image.is_corrupt}
        if not trusted_ids:
            raise ValidationError("Review and approve target images before exporting.")
        record, report = self.ctx.export_engine.export_dataset(
            project_id, target, config.get("export_format", f"yolo_{task}"), path / "export",
            strict_types=True, image_ids=trusted_ids,
        )
        return {"export_id": record.id, "output": record.output_path, "report": report.to_dict()}

    def _predict(self, project_id, ref, target, config, model_id, path, progress, token):
        checkpoint = path.parent / f"{path.name.rsplit('-', 5)[0]}-prediction-checkpoint.json"
        completed = set()
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if saved["model_id"] == model_id:
                completed.update(saved["image_ids"])
        images = self.training.image_repo.list_by_dataset(target)
        candidates = [image for image in images if not image.is_corrupt and not image.is_reference
                      and not image.is_verified_ground_truth and image.annotation_status not in {"approved", "rejected"}]
        by_id = {image.id: image for image in candidates}
        selected = []
        for members in image_groups(candidates):
            seen = set()
            for image_id in members:
                digest = by_id[image_id].sha256 or image_id
                if digest not in seen and image_id not in completed:
                    selected.append(image_id)
                seen.add(digest)
        batch = max(1, int(config.get("batch", 1)))
        failures = {}
        for offset in range(0, len(selected), batch):
            token.check_point()
            summary = self.ctx.combined_predictor.run_prediction(
                project_id, target, mode=config.get("mode", "yolo_sam"), yolo_model_id=model_id,
                sam_model_id=config["sam_model_id"], reference_dataset_id=ref,
                target_image_ids=selected[offset:offset + batch], batch_size=batch, token=token,
                confidence_threshold=float(config.get("confidence", 0.25)),
                iou_threshold=float(config.get("iou", 0.45)), task_type=config["task"],
            )
            for item in summary.image_results:
                if item.error:
                    failures[item.image_id] = item.error
                else:
                    completed.add(item.image_id)
            temporary = checkpoint.with_suffix(".tmp")
            write_json(temporary, {"model_id": model_id, "image_ids": sorted(completed)})
            temporary.replace(checkpoint)
            progress(min(offset + batch, len(selected)), len(selected), "Annotating target images")
        write_json(path / "prediction_failures.json", failures)
        if failures:
            raise ValidationError(f"{len(failures)} images failed. Retry to process the remaining images.")
        return {"processed_image_ids": sorted(completed)}
