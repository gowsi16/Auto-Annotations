"""Versioned SQLite schema migration runner."""

from __future__ import annotations

from pathlib import Path

from app.core.annotation_types import utc_now_iso
from app.core.exceptions import MigrationError
from app.core.logging_config import get_logger
from app.database.connection import DatabaseManager

logger = get_logger("database.migrator")


class MigrationRunner:
    """Applies forward SQL schema migrations atomically and tracks applied versions."""

    def __init__(self, db: DatabaseManager, migrations_dir: Path | None = None) -> None:
        self.db = db
        self.migrations_dir = migrations_dir or Path(__file__).resolve().parent

    def apply_pending(self) -> list[str]:
        """Ensure schema_migrations table exists and apply any unapplied SQL files."""
        with self.db.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )

        applied_rows = self.db.query_all("SELECT version FROM schema_migrations ORDER BY version ASC;")
        applied_versions = {str(row["version"]) for row in applied_rows}

        sql_files = sorted(self.migrations_dir.glob("*.sql"))
        newly_applied: list[str] = []

        for sql_file in sql_files:
            version = sql_file.stem
            if version in applied_versions:
                continue

            sql_text = sql_file.read_text(encoding="utf-8")
            try:
                with self.db.transaction() as conn:
                    # Execute statements cleanly while preserving transaction safety
                    for statement in _split_sql_statements(sql_text):
                        if statement.strip():
                            conn.execute(statement)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?);",
                        (version, utc_now_iso()),
                    )
                newly_applied.append(version)
                logger.info("Applied database migration: %s", version)
            except Exception as exc:
                raise MigrationError(f"Failed applying migration '{sql_file.name}': {exc}") from exc

        return newly_applied

    def applied_versions(self) -> list[str]:
        """Return ordered list of applied migration version identifiers."""
        rows = self.db.query_all("SELECT version FROM schema_migrations ORDER BY version ASC;")
        return [str(row["version"]) for row in rows]


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split SQL script into individual statements ignoring line comments."""
    cleaned_lines: list[str] = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        cleaned_lines.append(line)
    joined = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in joined.split(";") if stmt.strip()]
