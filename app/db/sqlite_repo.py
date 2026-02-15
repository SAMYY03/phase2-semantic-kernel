"""SQLite repository implementing task CRUD."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from typing import List, Optional

from app.db.models import Task

_ALLOWED_STATUS = {"PENDING", "IN_PROGRESS", "DONE"}


def _normalize_status(status: str) -> str:
    s = (status or "").strip().upper().replace(" ", "_")

    if s in {"DONE", "COMPLETED", "COMPLETE"}:
        return "DONE"
    if s in {"IN_PROGRESS", "INPROGRESS", "PROGRESS"}:
        return "IN_PROGRESS"
    if s in {"PENDING", "TODO", "TO_DO"}:
        return "PENDING"

    return "IN_PROGRESS"


def _sanitize_assignee(name: Optional[str]) -> str:
    """DB safety guard: never store placeholder/template values."""
    n = (name or "").strip()

    # block placeholders like "<name or Unknown>"
    if not n or "<" in n or ">" in n:
        return "Unknown"

    # normalize casing to avoid 'ahmed' vs 'Ahmed'
    return " ".join(w.capitalize() for w in n.split())


def _sanitize_title(title: Optional[str]) -> str:
    t = (title or "").strip()
    if not t:
        return "Untitled"

    low = t.lower()
    # block obvious template placeholders
    if "<" in t or ">" in t or "short title" in low:
        return "Untitled"

    return t


def _sanitize_description(desc: Optional[str]) -> str:
    d = (desc or "").strip()
    if not d:
        return ""

    low = d.lower()
    if "<" in d or ">" in d or "full description" in low:
        return ""

    return d


class SqliteTaskRepository:
    """SQLite-backed task repository."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._ensure_db_dir()
        self._init_schema()

    def _ensure_db_dir(self) -> None:
        parent = os.path.dirname(os.path.abspath(self._db_path))
        if parent and not os.path.isdir(parent):
            os.makedirs(parent, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    assignee TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    due_date TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def create_task(
        self, assignee: str, title: str, description: str, due_date: Optional[str]
    ) -> Task:
        now = datetime.utcnow().isoformat()

        #  DB-level sanitization (last line of defense)
        assignee = _sanitize_assignee(assignee)
        title = _sanitize_title(title)
        description = _sanitize_description(description)
        due_date = (due_date or None)

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tasks (assignee, title, description, due_date, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (assignee, title, description, due_date, "PENDING", now, now),
            )
            task_id = int(cur.lastrowid)

        return self.get_task(task_id)

    def get_task(self, task_id: int) -> Task:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()

        if row is None:
            raise ValueError(f"Task not found: {task_id}")

        return self._row_to_task(row)

    def list_pending(self, assignee: str) -> List[Task]:
        assignee = _sanitize_assignee(assignee)

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tasks
                WHERE assignee = ? AND status = 'PENDING'
                ORDER BY updated_at DESC
                """,
                (assignee,),
            ).fetchall()

        return [self._row_to_task(r) for r in rows]

    def update_task_status(self, task_id: int, status: str) -> Task:
        now = datetime.utcnow().isoformat()
        status_norm = _normalize_status(status)

        if status_norm not in _ALLOWED_STATUS:
            status_norm = "IN_PROGRESS"

        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
                (status_norm, now, task_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Task not found: {task_id}")

        return self.get_task(task_id)

    # Find latest pending task (optionally by due_date)
    def find_latest_pending(self, assignee: str, due_date: Optional[str] = None) -> Optional[Task]:
        assignee = _sanitize_assignee(assignee)
        due_date = (due_date or None)

        q = """
            SELECT * FROM tasks
            WHERE assignee = ? AND status = 'PENDING'
        """
        params: list[object] = [assignee]

        if due_date:
            q += " AND due_date = ?"
            params.append(due_date)

        q += " ORDER BY updated_at DESC LIMIT 1"

        with self._connect() as conn:
            row = conn.execute(q, tuple(params)).fetchone()

        return self._row_to_task(row) if row else None

    #  Update task details (not status)
    def update_task_details(
        self, task_id: int, title: str, description: str, due_date: Optional[str]
    ) -> Task:
        now = datetime.utcnow().isoformat()

        title = _sanitize_title(title)
        description = _sanitize_description(description)
        due_date = (due_date or None)

        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE tasks
                SET title = ?, description = ?, due_date = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, description, due_date, now, task_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f"Task not found: {task_id}")

        return self.get_task(task_id)

    def _row_to_task(self, row: sqlite3.Row) -> Task:
        return Task(
            id=int(row["id"]),
            assignee=str(row["assignee"]),
            title=str(row["title"]),
            description=str(row["description"]),
            due_date=row["due_date"],
            status=str(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
