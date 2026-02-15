"""
MCP plugin adapter (Slack Incoming Webhook).

"""

from __future__ import annotations

import os
from typing import Optional

import httpx


class McpPlugin:
    """Executes an external action (notification)."""

    def __init__(self, webhook_url: Optional[str] = None) -> None:
        # Priority: explicit param > env var
        self._webhook_url = (webhook_url or os.getenv("SLACK_WEBHOOK_URL") or "").strip()

    def send_notification(self, to_user: str, message: str) -> bool:
        """
        Sends Slack message via Incoming Webhook.
        Returns True only if Slack accepted the message (HTTP 2xx).
        """
        payload = {
            "text": message,
            # Optional: nicer display name per assignee
            # "username": f"Task Bot ({to_user})",
        }

        # Dev fallback if webhook not configured
        if not self._webhook_url:
            print(f"[MCP][NO_WEBHOOK] To {to_user}: {message}")
            return True

        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(self._webhook_url, json=payload)
            if 200 <= resp.status_code < 300:
                return True

            print(f"[MCP][SLACK_ERROR] status={resp.status_code} body={resp.text}")
            return False

        except Exception as e:
            print(f"[MCP][SLACK_EXCEPTION] {type(e).__name__}: {e}")
            return False
