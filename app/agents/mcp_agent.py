"""MCP Agent: triggers external actions after task create/update."""

from __future__ import annotations

from app.mcp.plugin import McpPlugin


class McpAgent:
    """Uses MCP plugin to send notifications (Slack)."""

    def __init__(self, plugin: McpPlugin) -> None:
        self._plugin = plugin

    def notify_task_event(self, assignee: str, task_text: str) -> bool:
        # Slack-friendly message
        message = f" *Task update* for *{assignee}*\n• {task_text}"
        return self._plugin.send_notification(to_user=assignee, message=message)
