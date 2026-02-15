from __future__ import annotations
from typing import Optional

from app.rag.rag_service import RagService

class InformativeAgent:
    def __init__(self, rag: RagService) -> None:
        self._rag = rag

    def answer(self, text: str, session_id: Optional[str] = None) -> str:
        return self._rag.answer(text, session_id=session_id)
