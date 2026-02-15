"""DB Agent: CRUD operations on tasks."""

from __future__ import annotations

from typing import Optional, List

from app.db.models import Task
from app.db.sqlite_repo import SqliteTaskRepository


def _clean_assignee(name: Optional[str]) -> str:
    n = (name or "").strip()
    if not n or "<" in n or ">" in n:
        return "Unknown"
    return " ".join(w.capitalize() for w in n.split())


class DbAgent:
    """Handles database CRUD for tasks."""

    def __init__(self, repo: SqliteTaskRepository) -> None:
        self._repo = repo

    def create_task(
        self,
        assignee: str,
        title: str,
        description: str,
        due_date: Optional[str],
    ) -> Task:
        assignee = _clean_assignee(assignee)
        title = (title or "Untitled").strip() or "Untitled"
        description = (description or "").strip()
        due_date = due_date or None

        return self._repo.create_task(assignee, title, description, due_date)

    def list_pending_tasks(self, assignee: str) -> List[Task]:
        assignee = _clean_assignee(assignee)
        return self._repo.list_pending(assignee)

    def update_task_status(self, task_id: int, status: str) -> Task:
        # Repo normalizes status, so send raw
        return self._repo.update_task_status(task_id, status)

    # used for “update task for X …” without task id
    def find_latest_pending(self, assignee: str, due_date: Optional[str] = None) -> Optional[Task]:
        assignee = _clean_assignee(assignee)
        due_date = due_date or None
        return self._repo.find_latest_pending(assignee, due_date)

    # update title/description/due_date
    def update_task_details(
        self,
        task_id: int,
        title: str,
        description: str,
        due_date: Optional[str],
    ) -> Task:
        title = (title or "Untitled").strip() or "Untitled"
        description = (description or "").strip()
        due_date = due_date or None
        return self._repo.update_task_details(task_id, title, description, due_date)
