"""Service for managing project-specific object classes."""

from __future__ import annotations

from app.core.exceptions import ProjectError, ValidationError
from app.database.connection import DatabaseManager
from app.database.models import ClassDefinition
from app.database.repositories import ClassRepository

DEFAULT_INDUSTRIAL_PALETTE: tuple[str, ...] = (
    "#38BDF8",  # Cyan
    "#F59E0B",  # Amber
    "#10B981",  # Emerald
    "#F43F5E",  # Rose
    "#A855F7",  # Violet
    "#EC4899",  # Pink
    "#14B8A6",  # Teal
    "#EAB308",  # Yellow
    "#6366F1",  # Indigo
    "#FB923C",  # Orange
    "#84CC16",  # Lime
    "#06B6D4",  # Sky
)


class ClassManager:
    """Manages project-scoped annotation classes without hardcoded domain labels."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.repo = ClassRepository(db)

    def list_classes(self, project_id: str, active_only: bool = False) -> list[ClassDefinition]:
        return self.repo.list_by_project(project_id, active_only=active_only)

    def add_class(
        self,
        project_id: str,
        name: str,
        color_hex: str | None = None,
        class_index: int | None = None,
    ) -> ClassDefinition:
        clean_name = name.strip()
        if not clean_name:
            raise ValidationError("Class name cannot be empty.")

        existing = self.repo.get_by_name(project_id, clean_name)
        if existing is not None:
            raise ProjectError(f"Class '{clean_name}' already exists in this project.")

        idx = self.repo.next_index(project_id) if class_index is None else int(class_index)
        if idx < 0:
            raise ValidationError("Class index must be non-negative.")

        if self.repo.get_by_index(project_id, idx) is not None:
            raise ProjectError(f"Class index {idx} is already assigned in this project.")

        chosen_color = color_hex or DEFAULT_INDUSTRIAL_PALETTE[idx % len(DEFAULT_INDUSTRIAL_PALETTE)]
        cls_def = ClassDefinition(
            project_id=project_id,
            class_index=idx,
            name=clean_name,
            color_hex=chosen_color,
        )
        return self.repo.create(cls_def)

    def ensure_classes(self, project_id: str, names: list[str]) -> list[ClassDefinition]:
        """Ensure each class name exists in the project, creating missing ones in order."""
        result: list[ClassDefinition] = []
        for raw_name in names:
            clean = raw_name.strip()
            if not clean:
                continue
            existing = self.repo.get_by_name(project_id, clean)
            if existing is None:
                existing = self.add_class(project_id, clean)
            result.append(existing)
        return result

    def rename_class(self, class_id: str, new_name: str) -> ClassDefinition:
        cls_def = self.repo.get(class_id)
        if cls_def is None:
            raise ProjectError(f"Class '{class_id}' not found.")
        clean = new_name.strip()
        if not clean:
            raise ValidationError("Class name cannot be empty.")
        conflict = self.repo.get_by_name(cls_def.project_id, clean)
        if conflict is not None and conflict.id != class_id:
            raise ProjectError(f"Another class named '{clean}' already exists.")
        cls_def.name = clean
        return self.repo.update(cls_def)

    def update_color(self, class_id: str, color_hex: str) -> ClassDefinition:
        cls_def = self.repo.get(class_id)
        if cls_def is None:
            raise ProjectError(f"Class '{class_id}' not found.")
        cls_def.color_hex = color_hex
        return self.repo.update(cls_def)

    def delete_class(self, class_id: str) -> None:
        self.repo.delete(class_id)

    def class_usage_counts(self, project_id: str) -> dict[str, int]:
        rows = self.db.query_all(
            """
            SELECT class_name, COUNT(*) AS cnt
            FROM annotations
            WHERE project_id = ? AND is_deleted = 0 AND review_status != 'rejected'
            GROUP BY class_name;
            """,
            (project_id,),
        )
        return {str(r["class_name"]): int(r["cnt"]) for r in rows}
