"""Repositories for registered AI models and pipeline configurations."""

from __future__ import annotations

import json

from app.core.annotation_types import utc_now_iso
from app.database.connection import DatabaseManager
from app.database.models import ModelRecord, PipelineRecord


class ModelRepository:
    """CRUD operations for registered AI models."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(self, model: ModelRecord) -> ModelRecord:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO models (
                    id, name, adapter_type, task_type, weights_path, config_json,
                    capabilities_json, is_available, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    model.id,
                    model.name,
                    model.adapter_type,
                    model.task_type,
                    model.weights_path,
                    json.dumps(model.config),
                    json.dumps(model.capabilities),
                    int(model.is_available),
                    model.notes,
                    model.created_at,
                    model.updated_at,
                ),
            )
        return model

    def get(self, model_id: str) -> ModelRecord | None:
        row = self.db.query_one("SELECT * FROM models WHERE id = ?;", (model_id,))
        return ModelRecord.from_row(row) if row else None

    def list_all(self) -> list[ModelRecord]:
        rows = self.db.query_all("SELECT * FROM models ORDER BY updated_at DESC, name ASC;")
        return [ModelRecord.from_row(r) for r in rows]

    def update(self, model: ModelRecord) -> ModelRecord:
        model.updated_at = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE models
                SET name = ?, adapter_type = ?, task_type = ?, weights_path = ?,
                    config_json = ?, capabilities_json = ?, is_available = ?, notes = ?, updated_at = ?
                WHERE id = ?;
                """,
                (
                    model.name,
                    model.adapter_type,
                    model.task_type,
                    model.weights_path,
                    json.dumps(model.config),
                    json.dumps(model.capabilities),
                    int(model.is_available),
                    model.notes,
                    model.updated_at,
                    model.id,
                ),
            )
        return model

    def delete(self, model_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM models WHERE id = ?;", (model_id,))

    def count(self) -> int:
        row = self.db.query_one("SELECT COUNT(*) AS c FROM models;")
        return int(row["c"]) if row else 0


class PipelineRepository:
    """CRUD operations for saved auto-annotation pipeline configurations."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(self, pipeline: PipelineRecord) -> PipelineRecord:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO pipelines (
                    id, project_id, name, model_id, refinement_model_id,
                    task_type, config_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    pipeline.id,
                    pipeline.project_id,
                    pipeline.name,
                    pipeline.model_id,
                    pipeline.refinement_model_id,
                    pipeline.task_type,
                    json.dumps(pipeline.config),
                    pipeline.created_at,
                    pipeline.updated_at,
                ),
            )
        return pipeline

    def get(self, pipeline_id: str) -> PipelineRecord | None:
        row = self.db.query_one("SELECT * FROM pipelines WHERE id = ?;", (pipeline_id,))
        return PipelineRecord.from_row(row) if row else None

    def list_by_project(self, project_id: str) -> list[PipelineRecord]:
        rows = self.db.query_all(
            "SELECT * FROM pipelines WHERE project_id = ? ORDER BY updated_at DESC;",
            (project_id,),
        )
        return [PipelineRecord.from_row(r) for r in rows]

    def update(self, pipeline: PipelineRecord) -> PipelineRecord:
        pipeline.updated_at = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE pipelines
                SET name = ?, model_id = ?, refinement_model_id = ?, task_type = ?,
                    config_json = ?, updated_at = ?
                WHERE id = ?;
                """,
                (
                    pipeline.name,
                    pipeline.model_id,
                    pipeline.refinement_model_id,
                    pipeline.task_type,
                    json.dumps(pipeline.config),
                    pipeline.updated_at,
                    pipeline.id,
                ),
            )
        return pipeline

    def delete(self, pipeline_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM pipelines WHERE id = ?;", (pipeline_id,))
