from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/tasks", tags=["tasks"])

# ---- Pydantic models
class TaskCreate(BaseModel):
    assignee: str
    title: str
    description: str = ""
    due_date: Optional[str] = None

class TaskUpdate(BaseModel):
    status: Optional[str] = None
    title: Optional[str] = None
    description: Optional[str] = None
    due_date: Optional[str] = None


def get_db():
    from app.main import db_agent
    return db_agent

@router.post("")
def create_task(payload: TaskCreate):
    db = get_db()
    task = db.create_task(payload.assignee, payload.title, payload.description, payload.due_date)
    return {"task": task.__dict__}

@router.get("")
def list_tasks(assignee: str):
    db = get_db()
    tasks = db.list_pending_tasks(assignee)
    return {"tasks": [t.__dict__ for t in tasks]}

@router.patch("/{task_id}")
def update_task(task_id: int, payload: TaskUpdate):
    db = get_db()

    # status update
    if payload.status:
        task = db.update_task_status(task_id, payload.status)
        return {"task": task.__dict__}

    # details update
    if any([payload.title, payload.description, payload.due_date]):
        # if you have update_task_details:
        task = db.update_task_details(
            task_id=task_id,
            title=payload.title or "Untitled",
            description=payload.description or "",
            due_date=payload.due_date,
        )
        return {"task": task.__dict__}

    raise HTTPException(status_code=400, detail="Nothing to update")

@router.get("/search")
def search_tasks(q: str, assignee: Optional[str] = None):
    # simplest version: for now, return pending tasks and filter in python
    db = get_db()
    if not assignee:
        raise HTTPException(status_code=400, detail="assignee is required for now")
    tasks = db.list_pending_tasks(assignee)
    qlow = q.lower()
    filtered = [t for t in tasks if qlow in (t.title or "").lower() or qlow in (t.description or "").lower()]
    return {"tasks": [t.__dict__ for t in filtered]}
