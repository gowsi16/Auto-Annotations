"""Project and class taxonomy management for Auto-Annotations V2."""

from __future__ import annotations

import json
from typing import Any

from core.database import V2Database
from core.exceptions import ValidationError
from core.types import ClassDefinition, ProjectRecord, TaskType, new_uuid, utc_now_iso

_CLASS_PALETTE = (
    "#38BDF8",
    "#F59E0B",
    "#10B981",
    "#F43F5E",
    "#A855F7",
    "#EAB308",
    "#14B8A6",
    "#FB7185",
)


class ProjectService:
    """Manages independent V2 projects and ordered active class definitions."""

    def __init__(self, db: V2Database) -> None:
        self.db = db

    def create_project(
        self,
        name: str,
        task_type: str = TaskType.SEGMENTATION.value,
        description: str = "",
        config: dict[str, Any] | None = None,
    ) -> ProjectRecord:
        clean = name.strip()
        if not clean:
            raise ValidationError("Project name is required.")
        if task_type not in {TaskType.DETECTION.value, TaskType.SEGMENTATION.value}:
            raise ValidationError(f"Unsupported task type: {task_type}")
        if self.db.query_one("SELECT id FROM projects WHERE name = ?", (clean,)):
            raise ValidationError(f"Project '{clean}' already exists.")

        now = utc_now_iso()
        rec = ProjectRecord(
            id=new_uuid(),
            name=clean,
            task_type=task_type,
            description=description.strip(),
            config=dict(config or {}),
            created_at=now,
            updated_at=now,
        )
        self.db.execute(
            """
            INSERT INTO projects (id, name, task_type, description, config_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (rec.id, rec.name, rec.task_type, rec.description, json.dumps(rec.config), rec.created_at, rec.updated_at),
        )
        return rec

    def get_project(self, project_id: str) -> ProjectRecord:
        row = self.db.query_one("SELECT * FROM projects WHERE id = ?", (project_id,))
        if row is None:
            raise ValidationError(f"Project '{project_id}' not found.")
        return self._row_to_project(row)

    def list_projects(self) -> list[ProjectRecord]:
        rows = self.db.query_all("SELECT * FROM projects ORDER BY created_at DESC")
        return [self._row_to_project(r) for r in rows]

    def add_class(self, project_id: str, name: str, color_hex: str | None = None) -> ClassDefinition:
        clean = name.strip()
        if not clean:
            raise ValidationError("Class name cannot be empty.")
        existing = self.db.query_one(
            "SELECT * FROM classes WHERE project_id = ? AND LOWER(name) = LOWER(?)",
            (project_id, clean),
        )
        if existing is not None:
            return self._row_to_class(existing)

        row = self.db.query_one(
            "SELECT COALESCE(MAX(class_index), -1) AS max_idx FROM classes WHERE project_id = ?",
            (project_id,),
        )
        next_idx = int(row["max_idx"]) + 1 if row else 0
        color = color_hex or _CLASS_PALETTE[next_idx % len(_CLASS_PALETTE)]
        rec = ClassDefinition(
            id=new_uuid(),
            project_id=project_id,
            class_index=next_idx,
            name=clean,
            color_hex=color,
            is_active=True,
            created_at=utc_now_iso(),
        )
        self.db.execute(
            """
            INSERT INTO classes (id, project_id, class_index, name, color_hex, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (rec.id, rec.project_id, rec.class_index, rec.name, rec.color_hex, 1, rec.created_at),
        )
        return rec

    def ensure_classes(self, project_id: str, names: list[str]) -> list[ClassDefinition]:
        return [self.add_class(project_id, name) for name in names if name and name.strip()]

    def list_classes(self, project_id: str, active_only: bool = True) -> list[ClassDefinition]:
        sql = "SELECT * FROM classes WHERE project_id = ?"
        if active_only:
            sql += " AND is_active = 1"
        sql += " ORDER BY class_index ASC"
        return [self._row_to_class(r) for r in self.db.query_all(sql, (project_id,))]

    def class_index_map(self, project_id: str) -> tuple[dict[str, int], dict[int, str]]:
        classes = self.list_classes(project_id, active_only=True)
        name_to_idx: dict[str, int] = {}
        idx_to_name: dict[int, str] = {}
        for cont_idx, cls in enumerate(classes):
            name_to_idx[cls.name] = cont_idx
            idx_to_name[cont_idx] = cls.name
        return name_to_idx, idx_to_name

    def _row_to_project(self, row: Any) -> ProjectRecord:
        return ProjectRecord(
            id=str(row["id"]),
            name=str(row["name"]),
            task_type=str(row["task_type"]),
            description=str(row["description"]),
            config=json.loads(str(row["config_json"] or "{}")),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def _row_to_class(self, row: Any) -> ClassDefinition:
        return ClassDefinition(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            class_index=int(row["class_index"]),
            name=str(row["name"]),
            color_hex=str(row["color_hex"]),
            is_active=bool(row["is_active"]),
            created_at=str(row["created_at"]),
        )
