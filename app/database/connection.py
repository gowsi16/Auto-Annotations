"""Thread-safe SQLite database connection manager with WAL mode and backup support."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading
from typing import Iterator

from app.core.exceptions import DatabaseError
from app.core.logging_config import get_logger

logger = get_logger("database.connection")


class DatabaseManager:
    """Manages thread-local SQLite connections and transactional scopes."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.RLock()
        self._write_lock = threading.RLock()

    def get_connection(self) -> sqlite3.Connection:
        """Return a configured SQLite connection bound to the current thread."""
        conn: sqlite3.Connection | None = getattr(self._local, "connection", None)
        if conn is not None:
            return conn

        try:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=30.0,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 10000;")
            self._local.connection = conn
            with self._lock:
                self._connections.append(conn)
            return conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to open SQLite database '{self.db_path}': {exc}") from exc

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute database statements inside an explicit IMMEDIATE transaction."""
        conn = self.get_connection()
        with self._write_lock:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception as exc:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                if isinstance(exc, DatabaseError):
                    raise
                if isinstance(exc, sqlite3.Error):
                    raise DatabaseError(f"SQLite transaction error: {exc}") from exc
                raise

    def query_all(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        """Execute a read query and return all matching rows."""
        try:
            cursor = self.get_connection().execute(sql, params)
            return cursor.fetchall()
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQLite query failed: {exc}") from exc

    def query_one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        """Execute a read query and return a single row or None."""
        try:
            cursor = self.get_connection().execute(sql, params)
            return cursor.fetchone()
        except sqlite3.Error as exc:
            raise DatabaseError(f"SQLite query failed: {exc}") from exc

    def integrity_check(self) -> tuple[bool, str]:
        """Run SQLite PRAGMA integrity_check."""
        row = self.query_one("PRAGMA integrity_check;")
        msg = str(row[0]) if row else "unknown"
        return (msg.lower() == "ok", msg)

    def backup_to(self, target_path: Path) -> Path:
        """Create a consistent online backup of the SQLite database."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        src_conn = self.get_connection()
        dst_conn = sqlite3.connect(str(target_path))
        try:
            with self._write_lock:
                src_conn.backup(dst_conn)
            return target_path
        except sqlite3.Error as exc:
            raise DatabaseError(f"Database backup failed: {exc}") from exc
        finally:
            dst_conn.close()

    def restore_from(self, backup_path: Path) -> None:
        """Validate an external SQLite backup and atomically restore it over the active database."""
        src = Path(backup_path)
        if not src.exists() or not src.is_file():
            raise DatabaseError(f"Backup file does not exist: {src}")

        # Verify integrity of backup before overwriting active database
        check_conn = sqlite3.connect(str(src))
        try:
            row = check_conn.execute("PRAGMA integrity_check;").fetchone()
            if not row or str(row[0]).lower() != "ok":
                raise DatabaseError(f"Backup integrity check failed: {row[0] if row else 'unknown'}")
        except sqlite3.Error as exc:
            raise DatabaseError(f"Invalid SQLite backup file: {exc}") from exc
        finally:
            check_conn.close()

        with self._write_lock:
            self.close_all()
            import shutil

            shutil.copy2(src, self.db_path)
            # Remove stale WAL/SHM sidecar files if present
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{self.db_path}{suffix}")
                sidecar.unlink(missing_ok=True)
            self.get_connection()

    def close_all(self) -> None:
        """Close all tracked SQLite connections cleanly."""
        with self._lock:
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._connections.clear()
        if hasattr(self._local, "connection"):
            delattr(self._local, "connection")
