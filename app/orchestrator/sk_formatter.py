"""Semantic Kernel formatter (compatible registration)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict

from semantic_kernel.kernel import Kernel
from semantic_kernel.functions import KernelArguments

FORMAT_PROMPT = """
You are the Orchestrator response formatter.

Given the JSON input below, write a short, clear final answer for the manager:
- Keep concise.
- If notification_sent is true, mention the assignee was notified.
- If tasks exist, list them clearly.
- If answer exists, return it clearly.

Input JSON:
{{$json}}
"""


@dataclass
class SkFormatter:
    """Wraps SK prompt function for formatting final answer."""

    kernel: Kernel

    def __post_init__(self) -> None:
        # IMPORTANT: This SK version wants raw params, not a function object.
        self.kernel.add_function(
            function_name="format_answer",
            plugin_name="format",
            prompt=FORMAT_PROMPT,
        )

    async def format(self, payload: Dict[str, Any]) -> str:
        fn = self.kernel.get_function("format", "format_answer")
        res = await self.kernel.invoke(fn, KernelArguments(json=json.dumps(payload)))
        return str(res).strip()
