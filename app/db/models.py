"""Task domain model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Task:
    """Represents a task stored in the database."""
    id: Optional[int]
    assignee: str
    title: str
    description: str
    due_date: Optional[str]
    status: str
    created_at: datetime
    updated_at: datetime
