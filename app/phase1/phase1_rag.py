"""Phase 1 RAG (FAISS + SentenceTransformer + Ollama) reusable for Phase 2."""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from app.phase1.db import (
    ensure_session,
    get_history,
    init_db,
    save_message,
    save_retrieval_log,
)
from app.phase1.prompts import build_chat_prompt

# -------------------------
# Globals (loaded once)
# -------------------------

_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

_FAISS_INDEX: Optional[faiss.Index] = None
_CHUNKS: List[str] = []
_DOC_EMBEDS: Optional[np.ndarray] = None

_DB_READY = False

# Cache query embeddings (big speed win)
_QUERY_CACHE: dict[str, np.ndarray] = {}

# Reuse HTTP connection
_HTTP = requests.Session()


# -------------------------
# DB / Config helpers
# -------------------------

def _ensure_db() -> None:
    """Initialize DB tables once per process."""
    global _DB_READY  # noqa: PLW0603
    if not _DB_READY:
        init_db()
        _DB_READY = True


def _ollama_endpoint() -> str:
    return os.getenv("OLLAMA_ENDPOINT", "http://127.0.0.1:11434").rstrip("/")


def _ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", "deepseek-r1:1.5b")


def _ollama_timeout() -> int:
    # keep it lower than 300 for responsiveness
    return int(os.getenv("OLLAMA_TIMEOUT", "120"))


# -------------------------
# Data loading / chunking
# -------------------------

def _project_data_dir() -> str:
    """Absolute path to <project_root>/data."""
    base_dir = os.path.dirname(__file__)  # .../app/phase1
    return os.path.abspath(os.path.join(base_dir, "..", "..", "data"))


def read_files() -> List[str]:
    """Read all .txt documents from data/."""
    data_dir = _project_data_dir()
    if not os.path.isdir(data_dir):
        return []

    texts: List[str] = []
    for filename in os.listdir(data_dir):
        if filename.lower().endswith(".txt"):
            path = os.path.join(data_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                txt = f.read().strip()
                if txt:
                    texts.append(txt)
    return texts


def chunk_text(text: str, size: int = 800) -> List[str]:
    """
    Split text into chunks.
    Bigger chunk size = fewer chunks = faster indexing & retrieval.
    """
    t = (text or "").strip()
    if not t:
        return []
    return [t[i : i + size] for i in range(0, len(t), size)]


# -------------------------
# Embeddings / Retrieval
# -------------------------

def embed(texts: List[str]) -> np.ndarray:
    """Create normalized embeddings suitable for cosine similarity."""
    vectors = _MODEL.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.astype("float32")


def ensure_indexed(force_rebuild: bool = False) -> None:
    """Build FAISS index once from data/*.txt."""
    global _FAISS_INDEX, _CHUNKS, _DOC_EMBEDS, _QUERY_CACHE  # noqa: PLW0603

    if not force_rebuild and _FAISS_INDEX is not None and _CHUNKS and _DOC_EMBEDS is not None:
        return

    docs = read_files()
    chunks: List[str] = []
    for doc in docs:
        chunks.extend(chunk_text(doc))

    _CHUNKS = [c for c in chunks if c.strip()]
    _QUERY_CACHE = {}

    if not _CHUNKS:
        _FAISS_INDEX = None
        _DOC_EMBEDS = None
        return

    vectors = embed(_CHUNKS)
    _DOC_EMBEDS = vectors

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity since vectors normalized
    index.add(vectors)
    _FAISS_INDEX = index


def _query_embed_cached(q: str) -> np.ndarray:
    q = q.strip()
    if not q:
        return np.zeros((1, 384), dtype="float32")  # safe dummy, never used if q empty

    key = q.lower()
    if key in _QUERY_CACHE:
        return _QUERY_CACHE[key]

    v = embed([q])
    _QUERY_CACHE[key] = v
    return v


def retrieve_with_scores(query: str, top_k: int = 2) -> Tuple[str, List[Dict[str, Any]], float]:
    """Retrieve top_k chunks + best score."""
    ensure_indexed()

    if _FAISS_INDEX is None or not _CHUNKS:
        return "", [], 0.0

    q = (query or "").strip()
    if not q:
        return "", [], 0.0

    q_vec = _query_embed_cached(q)
    scores, ids = _FAISS_INDEX.search(q_vec, top_k)

    retrieved: List[Dict[str, Any]] = []
    context_parts: List[str] = []

    best_score = float(scores[0][0]) if len(scores[0]) > 0 else 0.0

    for rank, idx in enumerate(ids[0]):
        if int(idx) == -1:
            continue
        text = _CHUNKS[int(idx)]
        score = float(scores[0][rank])
        retrieved.append({"rank": rank + 1, "score": score, "text": text})
        context_parts.append(text)

    # Cap context to avoid slow prompts and reduce out-of-context drift
    context = "\n\n".join(context_parts).strip()
    context = context[:2500]
    return context, retrieved, best_score


# -------------------------
# LLM + Output Sanitizer
# -------------------------

import requests

_HTTP = requests.Session()

def ask_llm(prompt: str) -> str:
    """
    Call Ollama and return response text.
    Fast + safe:
    - shorter max tokens
    - lower timeout
    - catches timeouts and returns ""
    """
    try:
        resp = _HTTP.post(
            f"{_ollama_endpoint()}/api/generate",
            json={
                "model": _ollama_model(),
                "prompt": prompt,
                "stream": False,
                # speed controls:
                "options": {
                    "num_predict": 160,   # max new tokens (lower = faster)
                    "temperature": 0.0,   # deterministic + often faster
                    "top_p": 0.9,
                },
            },
            timeout=(10, 120),  # (connect timeout, read timeout)
        )
        resp.raise_for_status()
        return str(resp.json().get("response", "")).strip()
    except requests.exceptions.ReadTimeout:
        # Ollama too slow; let caller decide fallback
        return ""
    except Exception:
        return ""



def _sanitize_llm_output(answer: str) -> str:
    """Remove template echoes / headings and keep only final answer."""
    a = (answer or "").strip()
    if not a:
        return ""

    # Keep only part after "Answer:" if echoed
    if "answer:" in a.lower():
        parts = re.split(r"(?i)\banswer:\s*", a, maxsplit=1)
        if len(parts) == 2 and parts[1].strip():
            a = parts[1].strip()

    # Remove echoed Context/Question blocks
    a = re.sub(r"(?is)\bcontext:\s*.*?\bquestion:\s*.*?\b", "", a).strip()
    a = re.sub(r"(?i)^(context|question)\s*:\s*", "", a).strip()
    a = re.sub(r"\n{3,}", "\n\n", a).strip()

    return a


# -------------------------
# Public API
# -------------------------

def rag_answer(question: str, top_k: int = 2, min_score: float = 0.30) -> str:
    """Strict RAG answer (no chat history)."""
    _ensure_db()
    context, _retrieved, best_score = retrieve_with_scores(question, top_k=top_k)

    if not context or best_score < min_score:
        return "I don't know."

    prompt = (
        "You are a STRICT question-answering system.\n"
        "RULES (MANDATORY):\n"
        "- Use ONLY the provided Context.\n"
        "- If the answer is NOT explicitly stated in the Context, reply exactly: I don't know.\n"
        "- Do NOT use general knowledge. Do NOT infer.\n"
        "- Return ONLY the final answer text.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    answer = _sanitize_llm_output(ask_llm(prompt))
    return answer if answer else "I don't know."



def rag_chat(
    message: str,
    session_id: str,
    top_k: int = 2,
    strict: bool = True,
    min_score: float = 0.30,
) -> str:
    """History-aware RAG chat."""
    _ensure_db()
    ensure_session(session_id)

    user_msg_id = save_message(session_id, "user", message)

    # Reduce history => faster prompts
    history = get_history(session_id, limit=4)

    context, retrieved, best_score = retrieve_with_scores(message, top_k=top_k)

    # HARD STOP: must not respond out of context
    if strict and (not context.strip() or best_score < min_score):
        answer = "I don't know."
        save_message(session_id, "assistant", answer)
        save_retrieval_log(session_id, user_msg_id, top_k, best_score, retrieved)
        return answer

    prompt = build_chat_prompt(history, context, message, strict=strict)

    answer = _sanitize_llm_output(ask_llm(prompt))
    if not answer:
        answer = "I don't know."

    save_message(session_id, "assistant", answer)
    save_retrieval_log(session_id, user_msg_id, top_k, best_score, retrieved)

    return answer
