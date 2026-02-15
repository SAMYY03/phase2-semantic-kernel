
"""SQLite chat history DB for Phase 1 (reused in Phase 2)."""

from __future__ import annotations

import os
import sqlite3
from typing import Any, Dict, List


def _db_path() -> str:
    base_dir = os.path.dirname(__file__)
    return os.path.abspath(os.path.join(base_dir, "..", "..", "chat_history.db"))


def get_conn() -> sqlite3.Connection:
    path = _db_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS retrieval_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            user_message_id INTEGER NOT NULL,
            top_k INTEGER NOT NULL,
            best_score REAL NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id),
            FOREIGN KEY(user_message_id) REFERENCES messages(id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS retrieval_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            retrieval_log_id INTEGER NOT NULL,
            rank INTEGER NOT NULL,
            score REAL NOT NULL,
            text TEXT NOT NULL,
            FOREIGN KEY(retrieval_log_id) REFERENCES retrieval_logs(id)
        )
        """
    )

    conn.commit()
    conn.close()


def ensure_session(session_id: str) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO sessions(session_id) VALUES (?)", (session_id,))
    conn.commit()
    conn.close()


def save_message(session_id: str, role: str, content: str) -> int:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO messages(session_id, role, content) VALUES (?, ?, ?)",
        (session_id, role, content),
    )
    conn.commit()
    msg_id = int(cur.lastrowid)
    conn.close()
    return msg_id


def get_history(session_id: str, limit: int = 8) -> List[Dict[str, Any]]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT role, content, created_at
        FROM messages
        WHERE session_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (session_id, limit),
    )
    rows = list(reversed(cur.fetchall()))
    conn.close()
    return [{"role": r["role"], "content": r["content"], "created_at": r["created_at"]} for r in rows]


def save_retrieval_log(
    session_id: str,
    user_msg_id: int,
    top_k: int,
    best_score: float,
    retrieved: List[Dict[str, Any]],
) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO retrieval_logs(session_id, user_message_id, top_k, best_score)
        VALUES (?, ?, ?, ?)
        """,
        (session_id, user_msg_id, int(top_k), float(best_score)),
    )
    conn.commit()
    log_id = int(cur.lastrowid)

    for item in retrieved:
        cur.execute(
            """
            INSERT INTO retrieval_results(retrieval_log_id, rank, score, text)
            VALUES (?, ?, ?, ?)
            """,
            (log_id, int(item.get("rank", 0)), float(item.get("score", 0.0)), str(item.get("text", ""))),
        )

    conn.commit()
    conn.close()
