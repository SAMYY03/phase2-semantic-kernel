"""
Semantic Kernel router with strong JSON extraction and safe fallbacks.

Intents supported:
- CREATE_TASK
- LIST_PENDING
- UPDATE_TASK
- INFORMATIVE
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional, TypedDict

from semantic_kernel.kernel import Kernel
from semantic_kernel.functions import KernelArguments
from semantic_kernel.functions.kernel_function_from_prompt import KernelFunctionFromPrompt


class IntentResult(TypedDict):
    intent: str


class TaskFields(TypedDict):
    assignee: str
    title: str
    description: str
    due_date: Optional[str]


class UpdateFields(TypedDict):
    task_id: int
    status: str


class AssigneeFields(TypedDict):
    assignee: str


INTENT_PROMPT = r"""
You are an intent classifier.

Return ONLY a JSON object.
The response MUST start with { and end with }.
No markdown. No explanations. No extra text.

Schema:
{"intent":"CREATE_TASK"|"LIST_PENDING"|"UPDATE_TASK"|"INFORMATIVE"}

Rules:
- CREATE_TASK: add/create a task
- UPDATE_TASK: update/modify task (status OR details)
- LIST_PENDING: list pending tasks
- INFORMATIVE: policy/knowledge question

Input: {{$input}}
"""

EXTRACT_TASK_PROMPT = r"""
Extract task fields.

Return ONLY a JSON object (start with { end with }).
IMPORTANT:
- Do NOT return placeholders like <name or Unknown>
- If you don't know assignee, return "Unknown"
- Keep title short and meaningful
- due_date should be a date phrase or null

Schema:
{
  "assignee": "Ahmed",
  "title": "Create new folders",
  "description": "Create new folders",
  "due_date": null
}

Input: {{$input}}
"""

EXTRACT_UPDATE_PROMPT = r"""
Extract task update fields.

Return ONLY a JSON object (start with { end with }).
Schema:
{
  "task_id": <integer>,
  "status": "PENDING"|"DONE"|"IN_PROGRESS"
}

If no task_id is present in the input, set task_id to 0.

Input: {{$input}}
"""

EXTRACT_ASSIGNEE_PROMPT = r"""
Extract the assignee/person name from the request.

Return ONLY a JSON object (start with { end with }).
Schema:
{"assignee":"<name or Unknown>"}

If not specified, return "Unknown".

Input: {{$input}}
"""


# -------------------------
# JSON helpers
# -------------------------
def _extract_json_object(text: str) -> str:
    s = (text or "").strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return ""
    return s[start : end + 1].strip()


def _safe_json_load(text: str) -> Any:
    obj_text = _extract_json_object(text)
    if not obj_text:
        raise json.JSONDecodeError("No JSON object found", text, 0)
    return json.loads(obj_text)


# -------------------------
# Validation helpers
# -------------------------
def _is_placeholder(v: str) -> bool:
    vv = (v or "").strip().lower()
    return (
        "<" in vv
        or ">" in vv
        or "name or unknown" in vv
        or "short title" in vv
        or "full description" in vv
        or vv in {"unknown", "task", ""}
    )


def _is_generic_title(t: str) -> bool:
    low = (t or "").strip().lower()
    return low in {"task", "new task", "create task", "create new task", "update task", "list tasks"}


# -------------------------
# Parsing helpers
# -------------------------
def _extract_due_date_phrase(text: str) -> Optional[str]:
    low = (text or "").lower()

    # "on friday", "on 2026-02-10", etc.
    m = re.search(r"\bon\s+([a-z0-9 \-/]+?)(\s*[:.,]|$)", low)
    if m:
        phrase = m.group(1).strip()
        return phrase or None

    for key in ("before ", "by ", "due "):
        if key in low:
            return low.split(key, 1)[1].strip().strip(" .,:;") or None

    return None


def _extract_task_id(text: str) -> int:
    """
    Only accept explicit task id patterns:
      - "task 12"
      - "task#12"
      - "#12"
    NOT: any random number in the sentence.
    """
    s = (text or "").lower()

    m = re.search(r"#\s*(\d+)\b", s)
    if m:
        return int(m.group(1))

    m = re.search(r"\btask\s*#?\s*(\d+)\b", s)
    if m:
        return int(m.group(1))

    return 0


def _extract_status(text: str) -> str:
    t = (text or "").lower()
    if any(k in t for k in ("done", "completed", "complete")):
        return "DONE"
    if "pending" in t or "to do" in t or "todo" in t:
        return "PENDING"
    if "in progress" in t or "progress" in t:
        return "IN_PROGRESS"
    # default only if user asked update but didn't specify
    return "IN_PROGRESS"


def _fallback_update_fields(user_input: str) -> UpdateFields:
    return {"task_id": _extract_task_id(user_input), "status": _extract_status(user_input)}


def _fallback_assignee(user_input: str) -> AssigneeFields:
    t = (user_input or "").strip()
    low = t.lower()
    if "for " in low:
        name = t.split("for", 1)[1].strip().strip(".")
        # cut at ":" and common separators
        for sep in (":", ".", ",", ";"):
            if sep in name:
                name = name.split(sep, 1)[0].strip()
        # cut at due keywords
        for cut in (" on ", " by ", " due ", " before "):
            if cut in name.lower():
                name = name.lower().split(cut, 1)[0].strip()
        return {"assignee": name or "Unknown"}
    return {"assignee": "Unknown"}


def _fallback_task_fields(user_input: str) -> TaskFields:
    """
    Supports:
      "create task for samy on friday : finish all projects"
      "create new task for ahmed: create new folders"
    """
    text = (user_input or "").strip()
    low = text.lower()

    # assignee
    assignee = "Unknown"
    if "for " in low:
        after_for = text.split("for", 1)[1].strip()
        before_colon = after_for.split(":", 1)[0]

        # cut at due keywords
        for cut in (" on ", " by ", " due ", " before "):
            if cut in before_colon.lower():
                before_colon = before_colon.lower().split(cut, 1)[0]

        before_colon = before_colon.split(",", 1)[0].strip()
        assignee = before_colon.strip() or "Unknown"

    due_date = _extract_due_date_phrase(text)

    # content
    description = text
    title = "Task"

    if ":" in text:
        after = text.split(":", 1)[1].strip()
        if after:
            description = after
            title = " ".join(after.split()[:6]).strip() or "Task"
    else:
        # remove command prefix
        cleaned = re.sub(r"^(create|add)\s+(new\s+)?task\s+", "", text, flags=re.IGNORECASE).strip()
        if cleaned:
            description = cleaned
            title = " ".join(cleaned.split()[:6]).strip() or "Task"

    return {"assignee": assignee, "title": title, "description": description, "due_date": due_date}


# -------------------------
# Intent rules (no LLM)
# -------------------------
def _force_intent_if_obvious(user_input: str) -> Optional[str]:
    t = (user_input or "").lower().strip()

    # LIST should NEVER be update/create
    if t.startswith(("list", "show")) and "task" in t:
        return "LIST_PENDING"
    if ("list" in t or "show" in t) and "task" in t:
        return "LIST_PENDING"

    # UPDATE: explicit verbs or explicit task id reference
    if t.startswith(("update", "modify", "change")) and "task" in t:
        return "UPDATE_TASK"
    if t.startswith(("mark task", "mark")) and "task" in t:
        return "UPDATE_TASK"
    if _extract_task_id(t) > 0:
        return "UPDATE_TASK"
    if "task" in t and any(k in t for k in ("done", "completed", "in progress", "pending")):
        return "UPDATE_TASK"

    # CREATE: explicit verbs
    if t.startswith(("create", "add")) and "task" in t:
        return "CREATE_TASK"
    if "task" in t and any(k in t for k in ("create", "add", "new")):
        return "CREATE_TASK"

    return None


def _fallback_intent(user_input: str) -> str:
    return _force_intent_if_obvious(user_input) or "INFORMATIVE"


# -------------------------
# Router
# -------------------------
@dataclass
class SkRouter:
    kernel: Kernel

    def __post_init__(self) -> None:
        self._intent_fn = KernelFunctionFromPrompt(
            function_name="classify_intent",
            prompt=INTENT_PROMPT,
            plugin_name="router",
        )
        self._task_fn = KernelFunctionFromPrompt(
            function_name="extract_task_fields",
            prompt=EXTRACT_TASK_PROMPT,
            plugin_name="router",
        )
        self._upd_fn = KernelFunctionFromPrompt(
            function_name="extract_update_fields",
            prompt=EXTRACT_UPDATE_PROMPT,
            plugin_name="router",
        )
        self._asg_fn = KernelFunctionFromPrompt(
            function_name="extract_assignee",
            prompt=EXTRACT_ASSIGNEE_PROMPT,
            plugin_name="router",
        )

    async def classify_intent(self, text: str) -> IntentResult:
        forced = _force_intent_if_obvious(text)
        if forced:
            return {"intent": forced}

        raw = str(await self.kernel.invoke(self._intent_fn, KernelArguments(input=text))).strip()
        try:
            data = _safe_json_load(raw)
            intent = str(data.get("intent", "")).strip().upper().replace(" ", "_")
            if intent in {"CREATE_TASK", "LIST_PENDING", "UPDATE_TASK", "INFORMATIVE"}:
                return {"intent": intent}
        except Exception:
            pass

        return {"intent": _fallback_intent(text)}

    async def extract_task_fields(self, text: str) -> TaskFields:
        raw = str(await self.kernel.invoke(self._task_fn, KernelArguments(input=text))).strip()

        try:
            data = _safe_json_load(raw)

            assignee = str(data.get("assignee", "Unknown")).strip() or "Unknown"
            title = str(data.get("title", "")).strip() or ""
            description = str(data.get("description", "")).strip() or text

            due = data.get("due_date", None)
            due_date = None if due in (None, "", "null") else str(due).strip()

            # reject placeholders/junk
            if _is_placeholder(assignee) or _is_placeholder(title) or _is_placeholder(description):
                return _fallback_task_fields(text)

            # reject generic titles
            if _is_generic_title(title):
                return _fallback_task_fields(text)

            # fill due_date if missing
            if not due_date:
                due_date = _extract_due_date_phrase(text)

            return {"assignee": assignee, "title": title, "description": description, "due_date": due_date}

        except Exception:
            return _fallback_task_fields(text)

    async def extract_update_fields(self, text: str) -> UpdateFields:
        raw = str(await self.kernel.invoke(self._upd_fn, KernelArguments(input=text))).strip()
        fallback = _fallback_update_fields(text)

        try:
            data = _safe_json_load(raw)

            task_id = int(data.get("task_id", 0) or 0)
            status = str(data.get("status", "") or "").strip().upper().replace(" ", "_")

            # enforce good values
            if task_id <= 0:
                task_id = fallback["task_id"]
            if status not in {"PENDING", "DONE", "IN_PROGRESS"}:
                status = fallback["status"]

            return {"task_id": task_id, "status": status}

        except Exception:
            return fallback

    async def extract_assignee(self, text: str) -> AssigneeFields:
        raw = str(await self.kernel.invoke(self._asg_fn, KernelArguments(input=text))).strip()
        try:
            data = _safe_json_load(raw)
            assignee = str(data.get("assignee", "Unknown")).strip() or "Unknown"
            if _is_placeholder(assignee):
                return _fallback_assignee(text)
            return {"assignee": assignee}
        except Exception:
            return _fallback_assignee(text)
