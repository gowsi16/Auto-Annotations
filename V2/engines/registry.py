"""Local-only YOLO and SAM model discovery and registry for Auto-Annotations V2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config.settings import V2Config, get_v1_shared_models_dir
from core.database import V2Database
from core.exceptions import ModelError
from core.logging_config import get_logger
from core.types import ModelFamily, ModelRecord, TaskType, new_uuid, utc_now_iso

logger = get_logger("engines.registry")


def classify_checkpoint(weights_path: Path) -> tuple[str, str, dict[str, Any]]:
    """Inspect a local .pt checkpoint and classify it strictly as YOLO or SAM."""
    path = Path(weights_path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() != ".pt":
        raise ModelError(f"Only local .pt YOLO/SAM checkpoints are supported in V2: {path}")

    lname = path.name.lower()
    if "sam2" in lname:
        return ModelFamily.SAM2.value, TaskType.SEGMENTATION.value, {"framework": "ultralytics-sam2", "imgsz": 1024}
    if "mobile_sam" in lname or "mobilesam" in lname or lname.startswith("sam_"):
        return ModelFamily.MOBILE_SAM.value, TaskType.SEGMENTATION.value, {"framework": "ultralytics-sam", "imgsz": 1024}

    try:
        from ultralytics import YOLO  # type: ignore

        model = YOLO(str(path))
        task = str(getattr(model, "task", "detect")).lower()
        names = getattr(model, "names", {}) or {}
        if isinstance(names, list):
            class_map = {str(i): str(n) for i, n in enumerate(names)}
        else:
            class_map = {str(int(k)): str(v) for k, v in names.items()}
        if task == "segment":
            return ModelFamily.YOLO_SEGMENTATION.value, TaskType.SEGMENTATION.value, {
                "framework": "ultralytics-yolo",
                "class_names": class_map,
            }
        if task == "detect":
            return ModelFamily.YOLO_DETECTION.value, TaskType.DETECTION.value, {
                "framework": "ultralytics-yolo",
                "class_names": class_map,
            }
        raise ModelError(f"Unsupported Ultralytics task '{task}' for '{path.name}'.")
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError(f"Checkpoint '{path.name}' is not a valid local YOLO or SAM model: {exc}") from exc


class ModelRegistry:
    """SQLite-backed registry strictly restricted to local YOLO and SAM checkpoints."""

    def __init__(self, db: V2Database, config: V2Config) -> None:
        self.db = db
        self.config = config

    def register_checkpoint(
        self,
        weights_path: Path,
        *,
        name: str | None = None,
        version: str = "1.0",
    ) -> ModelRecord:
        resolved = Path(weights_path).expanduser().resolve()
        existing = self.db.query_one("SELECT * FROM models WHERE weights_path = ?", (str(resolved),))
        if existing is not None:
            return self._row_to_model(existing)

        family, task_type, caps = classify_checkpoint(resolved)
        now = utc_now_iso()
        rec = ModelRecord(
            id=new_uuid(),
            name=(name or resolved.stem).strip(),
            family=family,
            task_type=task_type,
            weights_path=str(resolved),
            version=version,
            is_available=True,
            capabilities=caps,
            created_at=now,
            updated_at=now,
        )
        self.db.execute(
            """
            INSERT INTO models (id, name, family, task_type, weights_path, version, is_available, capabilities_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.id, rec.name, rec.family, rec.task_type, rec.weights_path,
                rec.version, 1, json.dumps(rec.capabilities), rec.created_at, rec.updated_at,
            ),
        )
        return rec

    def discover_local_models(self, include_shared_models: bool = True) -> list[ModelRecord]:
        """Discover .pt YOLO/SAM models in V2/models/ and optionally read-only sibling ../models/."""
        search_dirs = [self.config.models_dir]
        if include_shared_models:
            shared = get_v1_shared_models_dir()
            if shared and shared.resolve() != self.config.models_dir.resolve():
                search_dirs.append(shared)

        found: list[ModelRecord] = []
        for folder in search_dirs:
            if not folder.is_dir():
                continue
            for pt_file in sorted(folder.glob("*.pt")):
                try:
                    found.append(self.register_checkpoint(pt_file))
                except Exception as exc:
                    logger.warning("Skipping incompatible checkpoint '%s': %s", pt_file.name, exc)
        return found

    def list_models(self, *, family: str | None = None, task_type: str | None = None) -> list[ModelRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if family:
            clauses.append("family = ?")
            params.append(family)
        if task_type:
            clauses.append("task_type = ?")
            params.append(task_type)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.query_all(f"SELECT * FROM models {where} ORDER BY name ASC", tuple(params))
        return [self._row_to_model(r) for r in rows]

    def list_yolo_models(self, task_type: str | None = None) -> list[ModelRecord]:
        models = [
            m for m in self.list_models()
            if m.family in {ModelFamily.YOLO_DETECTION.value, ModelFamily.YOLO_SEGMENTATION.value}
        ]
        if task_type:
            models = [m for m in models if m.task_type == task_type]
        return models

    def list_sam_models(self) -> list[ModelRecord]:
        return [
            m for m in self.list_models()
            if m.family in {ModelFamily.SAM2.value, ModelFamily.MOBILE_SAM.value}
        ]

    def get_model(self, model_id: str) -> ModelRecord:
        row = self.db.query_one("SELECT * FROM models WHERE id = ?", (model_id,))
        if row is None:
            raise ModelError(f"Model '{model_id}' not found.")
        return self._row_to_model(row)

    def _row_to_model(self, row: Any) -> ModelRecord:
        return ModelRecord(
            id=str(row["id"]),
            name=str(row["name"]),
            family=str(row["family"]),
            task_type=str(row["task_type"]),
            weights_path=str(row["weights_path"]),
            version=str(row["version"]),
            is_available=bool(row["is_available"]) and Path(str(row["weights_path"])).is_file(),
            capabilities=json.loads(str(row["capabilities_json"] or "{}")),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )
