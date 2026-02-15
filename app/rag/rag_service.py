"""RAG service adapter used by Phase 2 agents."""

from __future__ import annotations

from typing import Optional

from app.phase1.phase1_rag import rag_chat


class RagService:
    """Thin wrapper around Phase 1 RAG library."""

    def answer(self, question: str, session_id: Optional[str] = None) -> str:
        sid = (session_id or "manager-default").strip()
        answer = rag_chat(question, sid, top_k=3, strict=True)
        return (answer or "I don't know.").strip()
