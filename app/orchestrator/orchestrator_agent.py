"""Orchestrator Agent: receives input, determines intent, routes, consolidates response."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from app.agents.db_agent import DbAgent
from app.agents.informative_agent import InformativeAgent
from app.agents.mcp_agent import McpAgent
from app.orchestrator.sk_router import SkRouter


def _clean_name(name: str) -> str:
    """Normalize: trim + Title Case words (ahmed -> Ahmed)."""
    n = (name or "").strip()
    if not n:
        return "Unknown"
    return " ".join(w.capitalize() for w in n.split())


def _extract_due_date_phrase(text: str) -> Optional[str]:
    """Extracts a due date phrase like: on friday / by tomorrow / due next week."""
    low = (text or "").lower()

    m = re.search(r"\bon\s+([a-z0-9 \-/]+?)(\s*[:.,]|$)", low)
    if m:
        phrase = m.group(1).strip()
        return phrase or None

    for key in ("before ", "by ", "due "):
        if key in low:
            return low.split(key, 1)[1].strip().strip(" .,:;") or None

    return None


def _extract_assignee_after_for(text: str) -> Optional[str]:
    """Best-effort assignee extraction from: '... for samy ...'."""
    low = (text or "").lower()
    if "for " not in low:
        return None

    after_for = text.split("for", 1)[1].strip()
    # stop at ":" then cut at due keywords
    chunk = after_for.split(":", 1)[0]
    for cut in (" on ", " by ", " due ", " before "):
        if cut in chunk.lower():
            chunk = chunk.lower().split(cut, 1)[0]
    chunk = chunk.split(",", 1)[0].strip()
    return chunk or None


def _extract_update_details_from_text(text: str) -> tuple[str, str]:
    """
    For: 'update task for samy on friday: finish only monday work'
    We want title/description from the part after ':' if present.
    """
    raw = (text or "").strip()

    if ":" in raw:
        after = raw.split(":", 1)[1].strip()
        desc = after or raw
    else:
        # remove leading "update task ..." to create something usable
        cleaned = re.sub(r"^(update)\s+(new\s+)?task\s+", "", raw, flags=re.IGNORECASE).strip()
        desc = cleaned or raw

    title = " ".join(desc.split()[:6]).strip() or "Task update"
    return title, desc


@dataclass
class OrchestratorResponse:
    """Normalized response returned by orchestrator."""
    text: str


class OrchestratorAgent:
    """Routes manager requests to the proper agent based on intent."""

    def __init__(
        self,
        db_agent: DbAgent,
        info_agent: InformativeAgent,
        mcp_agent: McpAgent,
        router: SkRouter,
    ) -> None:
        self._db = db_agent
        self._info = info_agent
        self._mcp = mcp_agent
        self._router = router

    async def handle(self, user_input: str, session_id: Optional[str] = None) -> OrchestratorResponse:
        text = (user_input or "").strip()
        if not text:
            return OrchestratorResponse(text="Please provide a request.")

        sid = (session_id or "manager-default").strip()

        intent_obj = await self._router.classify_intent(text)
        intent = str(intent_obj.get("intent", "INFORMATIVE")).strip().upper()

        # 1) INFORMATIVE (RAG + history)
        if intent == "INFORMATIVE":
            answer = self._info.answer(text, session_id=sid)
            return OrchestratorResponse(text=(answer or "I don't know.").strip())

        # 2) CREATE TASK
        if intent == "CREATE_TASK":
            fields = await self._router.extract_task_fields(text)

            assignee = _clean_name(fields.get("assignee") or "Unknown")
            title = (fields.get("title") or "Untitled").strip()
            description = (fields.get("description") or "").strip()
            due_date = fields.get("due_date")

            task = self._db.create_task(
                assignee=assignee,
                title=title,
                description=description,
                due_date=due_date,
            )

            notify_ok = self._mcp.notify_task_event(
                task.assignee,
                f"{task.title} (due: {task.due_date or 'N/A'})",
            )

            if notify_ok:
                return OrchestratorResponse(
                    text=(
                        f" Task added for {task.assignee}: '{task.title}' "
                        f"(due: {task.due_date or 'N/A'}). {task.assignee} has been notified."
                    )
                )

            return OrchestratorResponse(
                text=(
                    f" Task added for {task.assignee}: '{task.title}' "
                    f"(due: {task.due_date or 'N/A'}).  Notification failed."
                )
            )

        # 3) UPDATE TASK (two modes)
        if intent == "UPDATE_TASK":
            upd = await self._router.extract_update_fields(text)
            task_id = int(upd.get("task_id") or 0)
            status = str(upd.get("status") or "").strip().upper()

            # A) STATUS UPDATE by ID
            if task_id > 0 and status:
                task = self._db.update_task_status(task_id=task_id, status=status)

                notify_ok = self._mcp.notify_task_event(
                    task.assignee,
                    f"Task #{task.id} status updated to {task.status}: {task.title}",
                )

                if notify_ok:
                    return OrchestratorResponse(
                        text=f" Task #{task.id} updated to {task.status}. {task.assignee} has been notified."
                    )

                return OrchestratorResponse(
                    text=f" Task #{task.id} updated to {task.status}.  Notification failed."
                )

            # B) DETAILS UPDATE without ID  (your case)
            assignee_guess = _extract_assignee_after_for(text) or "Unknown"
            assignee = _clean_name(assignee_guess)

            due_date = _extract_due_date_phrase(text)
            title, description = _extract_update_details_from_text(text)

            # find latest pending (prefer due_date match if present)
            target = self._db.find_latest_pending(assignee, due_date=due_date) or self._db.find_latest_pending(assignee)

            if not target:
                return OrchestratorResponse(
                    text=f" I couldn't find a pending task for {assignee} to update. Try: 'mark task 3 as done' or create a task first."
                )

            updated = self._db.update_task_details(
                task_id=target.id,
                title=title,
                description=description,
                due_date=due_date or target.due_date,
            )

            notify_ok = self._mcp.notify_task_event(
                updated.assignee,
                f"Task #{updated.id} updated: {updated.title} (due: {updated.due_date or 'N/A'})",
            )

            if notify_ok:
                return OrchestratorResponse(
                    text=(
                        f" Task #{updated.id} updated for {updated.assignee}: '{updated.title}' "
                        f"(due: {updated.due_date or 'N/A'}). {updated.assignee} has been notified."
                    )
                )

            return OrchestratorResponse(
                text=(
                    f" Task #{updated.id} updated for {updated.assignee}: '{updated.title}' "
                    f"(due: {updated.due_date or 'N/A'}).  Notification failed."
                )
            )

        # 4) LIST PENDING
        if intent == "LIST_PENDING":
            assignee_raw = (await self._router.extract_assignee(text)).get("assignee") or "Unknown"
            assignee = _clean_name(assignee_raw)

            tasks = self._db.list_pending_tasks(assignee)
            if not tasks:
                return OrchestratorResponse(text=f"No pending tasks found for {assignee}.")

            lines = [f"- #{t.id}: {t.title} (due: {t.due_date or 'N/A'})" for t in tasks]
            return OrchestratorResponse(text=f"Pending tasks for {assignee}:\n" + "\n".join(lines))

        # Fallback: treat as informative
        answer = self._info.answer(text, session_id=sid)
        return OrchestratorResponse(text=(answer or "I don't know.").strip())
