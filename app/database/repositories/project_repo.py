"""Repositories for projects, project classes, and persistent settings."""

from __future__ import annotations

import json
from typing import Any

from app.core.annotation_types import utc_now_iso
from app.database.connection import DatabaseManager
from app.database.models import ClassDefinition, Project


class ProjectRepository:
    """CRUD operations for annotation projects."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(self, project: Project) -> Project:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO projects (id, name, description, task_type, dataset_root, config_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    project.id,
                    project.name,
                    project.description,
                    project.task_type,
                    project.dataset_root,
                    json.dumps(project.config),
                    project.created_at,
                    project.updated_at,
                ),
            )
        return project

    def get(self, project_id: str) -> Project | None:
        row = self.db.query_one("SELECT * FROM projects WHERE id = ?;", (project_id,))
        return Project.from_row(row) if row else None

    def get_by_name(self, name: str) -> Project | None:
        row = self.db.query_one("SELECT * FROM projects WHERE name = ?;", (name,))
        return Project.from_row(row) if row else None

    def list_all(self) -> list[Project]:
        rows = self.db.query_all("SELECT * FROM projects ORDER BY updated_at DESC, name ASC;")
        return [Project.from_row(r) for r in rows]

    def update(self, project: Project) -> Project:
        project.updated_at = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE projects
                SET name = ?, description = ?, task_type = ?, dataset_root = ?, config_json = ?, updated_at = ?
                WHERE id = ?;
                """,
                (
                    project.name,
                    project.description,
                    project.task_type,
                    project.dataset_root,
                    json.dumps(project.config),
                    project.updated_at,
                    project.id,
                ),
            )
        return project

    def delete(self, project_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM projects WHERE id = ?;", (project_id,))

    def count(self) -> int:
        row = self.db.query_one("SELECT COUNT(*) AS c FROM projects;")
        return int(row["c"]) if row else 0


class ClassRepository:
    """CRUD operations for project-scoped object classes."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def create(self, cls_def: ClassDefinition) -> ClassDefinition:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO classes (id, project_id, class_index, name, color_hex, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    cls_def.id,
                    cls_def.project_id,
                    cls_def.class_index,
                    cls_def.name,
                    cls_def.color_hex,
                    int(cls_def.is_active),
                    cls_def.created_at,
                ),
            )
        return cls_def

    def list_by_project(self, project_id: str, active_only: bool = False) -> list[ClassDefinition]:
        sql = "SELECT * FROM classes WHERE project_id = ?"
        if active_only:
            sql += " AND is_active = 1"
        sql += " ORDER BY class_index ASC;"
        return [ClassDefinition.from_row(r) for r in self.db.query_all(sql, (project_id,))]

    def get(self, class_id: str) -> ClassDefinition | None:
        row = self.db.query_one("SELECT * FROM classes WHERE id = ?;", (class_id,))
        return ClassDefinition.from_row(row) if row else None

    def get_by_name(self, project_id: str, name: str) -> ClassDefinition | None:
        row = self.db.query_one(
            "SELECT * FROM classes WHERE project_id = ? AND LOWER(name) = LOWER(?);",
            (project_id, name),
        )
        return ClassDefinition.from_row(row) if row else None

    def get_by_index(self, project_id: str, class_index: int) -> ClassDefinition | None:
        row = self.db.query_one(
            "SELECT * FROM classes WHERE project_id = ? AND class_index = ?;",
            (project_id, class_index),
        )
        return ClassDefinition.from_row(row) if row else None

    def update(self, cls_def: ClassDefinition) -> ClassDefinition:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE classes
                SET class_index = ?, name = ?, color_hex = ?, is_active = ?
                WHERE id = ?;
                """,
                (
                    cls_def.class_index,
                    cls_def.name,
                    cls_def.color_hex,
                    int(cls_def.is_active),
                    cls_def.id,
                ),
            )
        return cls_def

    def delete(self, class_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM classes WHERE id = ?;", (class_id,))

    def next_index(self, project_id: str) -> int:
        row = self.db.query_one(
            "SELECT COALESCE(MAX(class_index), -1) + 1 AS nxt FROM classes WHERE project_id = ?;",
            (project_id,),
        )
        return int(row["nxt"]) if row else 0


class SettingsRepository:
    """Key-value settings persistence in SQLite."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def set(self, key: str, value: Any) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at;
                """,
                (key, json.dumps(value), utc_now_iso()),
            )

    def get(self, key: str, default: Any = None) -> Any:
        row = self.db.query_one("SELECT value_json FROM settings WHERE key = ?;", (key,))
        if not row:
            return default
        try:
            return json.loads(str(row["value_json"]))
        except Exception:
            return default

    def all_settings(self) -> dict[str, Any]:
        rows = self.db.query_all("SELECT key, value_json FROM settings;")
        out: dict[str, Any] = {}
        for r in rows:
            try:
                out[str(r["key"])] = json.loads(str(r["value_json"]))
            except Exception:
                out[str(r["key"])] = r["value_json"]
        return out
