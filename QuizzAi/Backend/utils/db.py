import json
import os
import sqlite3
from typing import List, Optional

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "quizzai.db"
)
DB_PATH = os.getenv("DB_PATH", DEFAULT_DB_PATH)


def get_conn() -> sqlite3.Connection:
    parent = os.path.dirname(os.path.abspath(DB_PATH))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                chat_id TEXT PRIMARY KEY,
                user_id TEXT DEFAULT 'anonymous',
                pdf_filename TEXT,
                pdf_text TEXT,
                chunks_json TEXT DEFAULT '[]',
                messages_json TEXT DEFAULT '[]',
                quizzes_json TEXT DEFAULT '{}',
                weaknesses_json TEXT DEFAULT '[]',
                processed INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        # Safe schema migration for existing DBs
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        if "quizzes_json" not in cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN quizzes_json TEXT DEFAULT '{}'")
        if "weaknesses_json" not in cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN weaknesses_json TEXT DEFAULT '[]'")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id)"
        )


def save_session(session: dict):
    default_quizzes = {"mcqs": [], "short_questions": [], "long_questions": []}
    quizzes = session.get("quizzes") or default_quizzes
    weaknesses = session.get("weaknesses") or []
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO sessions (
                chat_id, user_id, pdf_filename, pdf_text,
                chunks_json, messages_json, quizzes_json, weaknesses_json,
                processed, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_id) DO UPDATE SET
                user_id = excluded.user_id,
                pdf_filename = excluded.pdf_filename,
                pdf_text = excluded.pdf_text,
                chunks_json = excluded.chunks_json,
                messages_json = excluded.messages_json,
                quizzes_json = excluded.quizzes_json,
                weaknesses_json = excluded.weaknesses_json,
                processed = excluded.processed,
                updated_at = excluded.updated_at
            """,
            (
                session["chat_id"],
                session.get("user_id", "anonymous"),
                session.get("pdf_filename"),
                session.get("pdf_text"),
                json.dumps(session.get("chunks", [])),
                json.dumps(session.get("messages", [])),
                json.dumps(quizzes),
                json.dumps(weaknesses),
                1 if session.get("processed") else 0,
                session["created_at"],
                session["updated_at"],
            ),
        )


def _row_to_dict(row: sqlite3.Row) -> dict:
    raw_quizzes = json.loads(row["quizzes_json"] or "{}")
    quizzes = {
        "mcqs": raw_quizzes.get("mcqs", []),
        "short_questions": raw_quizzes.get("short_questions", []),
        "long_questions": raw_quizzes.get("long_questions", []),
    }
    return {
        "chat_id": row["chat_id"],
        "session_id": row["chat_id"],
        "user_id": row["user_id"],
        "pdf_filename": row["pdf_filename"],
        "pdf_text": row["pdf_text"],
        "chunks": json.loads(row["chunks_json"] or "[]"),
        "messages": json.loads(row["messages_json"] or "[]"),
        "quizzes": quizzes,
        "weaknesses": json.loads(row["weaknesses_json"] or "[]"),
        "processed": bool(row["processed"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def load_session(chat_id: str) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE chat_id = ?", (chat_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def load_user_sessions(user_id: str) -> List[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM sessions WHERE user_id = ? ORDER BY created_at ASC",
            (user_id,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def delete_session_row(chat_id: str):
    with get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE chat_id = ?", (chat_id,))
