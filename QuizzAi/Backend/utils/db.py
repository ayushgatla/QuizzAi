from contextlib import contextmanager
from datetime import datetime
import json
import os
import sqlite3
from typing import Dict, List, Optional
from uuid import uuid4

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "quizzai.db"
)


def get_db_path() -> str:
    return os.getenv("DB_PATH", DEFAULT_DB_PATH)


def get_conn() -> sqlite3.Connection:
    db_path = get_db_path()
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def transaction():
    conn = get_conn()
    try:
        conn.execute("BEGIN")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with transaction() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                chat_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                pdf_filename TEXT,
                pdf_hash TEXT,
                pdf_text TEXT,
                page_count INTEGER NOT NULL DEFAULT 0,
                processed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        # Safe column additions if upgrading an older sessions table
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        if "pdf_hash" not in existing_cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN pdf_hash TEXT")
        if "page_count" not in existing_cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN page_count INTEGER NOT NULL DEFAULT 0")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                chunk_id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL REFERENCES sessions(chat_id) ON DELETE CASCADE,
                doc_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER NOT NULL DEFAULT 1,
                text TEXT NOT NULL,
                embedding_json TEXT,
                embedding_model TEXT,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embedding_cache (
                cache_key TEXT PRIMARY KEY,
                embedding_model TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL REFERENCES sessions(chat_id) ON DELETE CASCADE,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                recommend_quiz INTEGER NOT NULL DEFAULT 0,
                recommended_type TEXT,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS questions (
                id TEXT PRIMARY KEY,
                chat_id TEXT NOT NULL REFERENCES sessions(chat_id) ON DELETE CASCADE,
                user_id TEXT NOT NULL,
                question_type TEXT NOT NULL,
                difficulty TEXT NOT NULL DEFAULT 'Medium',
                topic TEXT NOT NULL,
                question TEXT NOT NULL,
                options_json TEXT NOT NULL DEFAULT '[]',
                correct TEXT NOT NULL DEFAULT '',
                explanation TEXT NOT NULL DEFAULT '',
                source_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
                source_pages_json TEXT NOT NULL DEFAULT '[]',
                date TEXT NOT NULL,
                user_answer TEXT,
                is_correct TEXT,
                score INTEGER,
                max_score INTEGER NOT NULL DEFAULT 100,
                feedback TEXT,
                missing_concepts_json TEXT NOT NULL DEFAULT '[]',
                incorrect_concepts_json TEXT NOT NULL DEFAULT '[]',
                suggested_improvements TEXT,
                created_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS topic_proficiency (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL REFERENCES sessions(chat_id) ON DELETE CASCADE,
                user_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                correct_count INTEGER NOT NULL DEFAULT 0,
                partial_count INTEGER NOT NULL DEFAULT 0,
                incorrect_count INTEGER NOT NULL DEFAULT 0,
                recent_scores_json TEXT NOT NULL DEFAULT '[]',
                proficiency_score REAL NOT NULL DEFAULT 0.5,
                recommended_difficulty TEXT NOT NULL DEFAULT 'Easy',
                last_seen TEXT NOT NULL,
                UNIQUE(chat_id, topic)
            )
            """
        )

        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id, created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_chat ON document_chunks(chat_id, chunk_index)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON document_chunks(doc_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_questions_chat_type_date ON questions(chat_id, question_type, date)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_questions_user ON questions(user_id, chat_id)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_proficiency_chat ON topic_proficiency(chat_id, proficiency_score)"
        )

        _migrate_legacy_blobs(conn, existing_cols)


def _migrate_legacy_blobs(conn: sqlite3.Connection, existing_cols: set):
    """Migrates legacy JSON columns on `sessions` into normalized tables idempotently."""
    legacy_cols = {"chunks_json", "messages_json", "quizzes_json", "weaknesses_json"}
    if not (existing_cols & legacy_cols):
        return

    rows = conn.execute("SELECT * FROM sessions").fetchall()
    now = datetime.now().isoformat()

    for row in rows:
        chat_id = row["chat_id"]
        user_id = row["user_id"] or "anonymous"

        if "chunks_json" in existing_cols and row["chunks_json"]:
            has_chunks = conn.execute(
                "SELECT 1 FROM document_chunks WHERE chat_id = ? LIMIT 1", (chat_id,)
            ).fetchone()
            if not has_chunks:
                for idx, text in enumerate(json.loads(row["chunks_json"] or "[]")):
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO document_chunks
                        (chunk_id, chat_id, doc_id, chunk_index, page_number, text, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (f"{chat_id}_c{idx}", chat_id, chat_id, idx, 1, text, now),
                    )

        if "messages_json" in existing_cols and row["messages_json"]:
            has_msgs = conn.execute(
                "SELECT 1 FROM messages WHERE chat_id = ? LIMIT 1", (chat_id,)
            ).fetchone()
            if not has_msgs:
                for m in json.loads(row["messages_json"] or "[]"):
                    conn.execute(
                        """
                        INSERT INTO messages
                        (chat_id, user_id, role, content, recommend_quiz, recommended_type, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chat_id,
                            user_id,
                            m.get("role", "user"),
                            m.get("content", ""),
                            1 if m.get("recommend_quiz") else 0,
                            m.get("recommended_type"),
                            m.get("timestamp", now),
                        ),
                    )

        if "quizzes_json" in existing_cols and row["quizzes_json"]:
            has_qs = conn.execute(
                "SELECT 1 FROM questions WHERE chat_id = ? LIMIT 1", (chat_id,)
            ).fetchone()
            if not has_qs:
                raw_q = json.loads(row["quizzes_json"] or "{}")
                type_map = {
                    "mcqs": "mcq",
                    "short_questions": "short",
                    "long_questions": "long",
                }
                for key, qtype in type_map.items():
                    for q in raw_q.get(key, []):
                        qid = q.get("id") or str(uuid4())
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO questions (
                                id, chat_id, user_id, question_type, difficulty, topic,
                                question, options_json, correct, explanation, date,
                                user_answer, is_correct, score, feedback, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                qid,
                                chat_id,
                                user_id,
                                qtype,
                                q.get("difficulty", "Medium"),
                                q.get("topic", "General"),
                                q.get("question", ""),
                                json.dumps(q.get("options", [])),
                                q.get("correct", ""),
                                q.get("explanation", ""),
                                q.get("date", now[:10]),
                                q.get("user_answer"),
                                q.get("is_correct"),
                                q.get("score"),
                                q.get("feedback"),
                                now,
                            ),
                        )

        if "weaknesses_json" in existing_cols and row["weaknesses_json"]:
            has_prof = conn.execute(
                "SELECT 1 FROM topic_proficiency WHERE chat_id = ? LIMIT 1", (chat_id,)
            ).fetchone()
            if not has_prof:
                for w in json.loads(row["weaknesses_json"] or "[]"):
                    topic = w.get("topic")
                    if not topic:
                        continue
                    wrong_cnt = int(w.get("wrong_count", 1))
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO topic_proficiency (
                            chat_id, user_id, topic, attempts, incorrect_count,
                            recent_scores_json, proficiency_score, recommended_difficulty, last_seen
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chat_id,
                            user_id,
                            topic,
                            wrong_cnt,
                            wrong_cnt,
                            json.dumps([0.0] * min(wrong_cnt, 5)),
                            0.2,
                            "Easy",
                            w.get("last_seen", now[:10]),
                        ),
                    )


# -------------------- SESSION CRUD (OWNERSHIP ENFORCED) --------------------

def create_session_row(chat_id: str, user_id: str, now: str) -> dict:
    with transaction() as conn:
        conn.execute(
            """
            INSERT INTO sessions (chat_id, user_id, processed, page_count, created_at, updated_at)
            VALUES (?, ?, 0, 0, ?, ?)
            """,
            (chat_id, user_id, now, now),
        )
    return {
        "chat_id": chat_id,
        "session_id": chat_id,
        "user_id": user_id,
        "pdf_filename": None,
        "pdf_hash": None,
        "pdf_text": None,
        "page_count": 0,
        "processed": False,
        "created_at": now,
        "updated_at": now,
    }


def get_session_owner(chat_id: str) -> Optional[str]:
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT user_id FROM sessions WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        return row["user_id"] if row else None
    finally:
        conn.close()


def load_session_for_user(chat_id: str, user_id: str) -> Optional[dict]:
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT * FROM sessions WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_sessions_for_user(user_id: str) -> List[dict]:
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM sessions WHERE user_id = ? ORDER BY created_at ASC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def delete_session_for_user(chat_id: str, user_id: str) -> bool:
    with transaction() as conn:
        cur = conn.execute(
            "DELETE FROM sessions WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        )
        return cur.rowcount > 0


# -------------------- CHUNKS & EMBEDDING CACHE --------------------

def replace_document_chunks(
    chat_id: str,
    user_id: str,
    pdf_filename: str,
    pdf_hash: str,
    pdf_text: str,
    page_count: int,
    chunks: List[dict],
    now: str,
) -> bool:
    with transaction() as conn:
        cur = conn.execute(
            """
            UPDATE sessions
            SET pdf_filename = ?, pdf_hash = ?, pdf_text = ?, page_count = ?, processed = 1, updated_at = ?
            WHERE chat_id = ? AND user_id = ?
            """,
            (pdf_filename, pdf_hash, pdf_text, page_count, now, chat_id, user_id),
        )
        if cur.rowcount == 0:
            return False

        conn.execute("DELETE FROM document_chunks WHERE chat_id = ?", (chat_id,))
        for c in chunks:
            conn.execute(
                """
                INSERT INTO document_chunks (
                    chunk_id, chat_id, doc_id, chunk_index, page_number,
                    text, embedding_json, embedding_model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    c["chunk_id"],
                    chat_id,
                    c["doc_id"],
                    c["chunk_index"],
                    c["page_number"],
                    c["text"],
                    json.dumps(c["embedding"]) if c.get("embedding") is not None else None,
                    c.get("embedding_model"),
                    now,
                ),
            )
        return True


def load_chunks_for_user(chat_id: str, user_id: str) -> List[dict]:
    conn = get_conn()
    try:
        rows = conn.execute(
            """
            SELECT dc.*
            FROM document_chunks dc
            JOIN sessions s ON s.chat_id = dc.chat_id
            WHERE dc.chat_id = ? AND s.user_id = ?
            ORDER BY dc.chunk_index ASC
            """,
            (chat_id, user_id),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["embedding"] = json.loads(d["embedding_json"]) if d.get("embedding_json") else None
            out.append(d)
        return out
    finally:
        conn.close()


def get_cached_embeddings(cache_keys: List[str], model_name: str) -> Dict[str, List[float]]:
    if not cache_keys:
        return {}
    conn = get_conn()
    try:
        placeholders = ",".join("?" for _ in cache_keys)
        rows = conn.execute(
            f"""
            SELECT cache_key, embedding_json
            FROM embedding_cache
            WHERE embedding_model = ? AND cache_key IN ({placeholders})
            """,
            [model_name, *cache_keys],
        ).fetchall()
        return {r["cache_key"]: json.loads(r["embedding_json"]) for r in rows}
    finally:
        conn.close()


def save_cached_embeddings(items: Dict[str, List[float]], model_name: str, now: str):
    if not items:
        return
    with transaction() as conn:
        for key, vec in items.items():
            conn.execute(
                """
                INSERT OR REPLACE INTO embedding_cache
                (cache_key, embedding_model, embedding_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (key, model_name, json.dumps(vec), now),
            )


# -------------------- MESSAGES --------------------

def add_message_for_user(
    chat_id: str,
    user_id: str,
    role: str,
    content: str,
    sources: Optional[List[dict]] = None,
    recommend_quiz: bool = False,
    recommended_type: Optional[str] = None,
    now: Optional[str] = None,
):
    ts = now or datetime.now().isoformat()
    with transaction() as conn:
        cur = conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE chat_id = ? AND user_id = ?",
            (ts, chat_id, user_id),
        )
        if cur.rowcount == 0:
            return False
        conn.execute(
            """
            INSERT INTO messages
            (chat_id, user_id, role, content, sources_json, recommend_quiz, recommended_type, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chat_id,
                user_id,
                role,
                content,
                json.dumps(sources or []),
                1 if recommend_quiz else 0,
                recommended_type,
                ts,
            ),
        )
        return True


def load_messages_for_user(chat_id: str, user_id: str) -> List[dict]:
    conn = get_conn()
    try:
        rows = conn.execute(
            """
            SELECT m.*
            FROM messages m
            JOIN sessions s ON s.chat_id = m.chat_id
            WHERE m.chat_id = ? AND s.user_id = ?
            ORDER BY m.id ASC
            """,
            (chat_id, user_id),
        ).fetchall()
        out = []
        for r in rows:
            out.append({
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "sources": json.loads(r["sources_json"] or "[]"),
                "recommend_quiz": bool(r["recommend_quiz"]),
                "recommended_type": r["recommended_type"],
                "created_at": r["created_at"],
            })
        return out
    finally:
        conn.close()


# -------------------- QUESTIONS & TOPIC PROFICIENCY --------------------

def insert_questions_for_user(chat_id: str, user_id: str, items: List[dict], now: str):
    with transaction() as conn:
        cur = conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE chat_id = ? AND user_id = ?",
            (now, chat_id, user_id),
        )
        if cur.rowcount == 0:
            return False
        for q in items:
            conn.execute(
                """
                INSERT INTO questions (
                    id, chat_id, user_id, question_type, difficulty, topic,
                    question, options_json, correct, explanation,
                    source_chunk_ids_json, source_pages_json, date, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    q["id"],
                    chat_id,
                    user_id,
                    q["question_type"],
                    q["difficulty"],
                    q["topic"],
                    q["question"],
                    json.dumps(q.get("options", [])),
                    q.get("correct", ""),
                    q.get("explanation", ""),
                    json.dumps(q.get("source_chunk_ids", [])),
                    json.dumps(q.get("source_pages", [])),
                    q["date"],
                    now,
                ),
            )
        return True


def load_questions_for_user(chat_id: str, user_id: str) -> Dict[str, List[dict]]:
    conn = get_conn()
    try:
        rows = conn.execute(
            """
            SELECT q.*
            FROM questions q
            JOIN sessions s ON s.chat_id = q.chat_id
            WHERE q.chat_id = ? AND s.user_id = ?
            ORDER BY q.created_at ASC, q.rowid ASC
            """,
            (chat_id, user_id),
        ).fetchall()

        grouped: Dict[str, List[dict]] = {
            "mcqs": [],
            "short_questions": [],
            "long_questions": [],
        }
        key_map = {"mcq": "mcqs", "short": "short_questions", "long": "long_questions"}
        for r in rows:
            item = {
                "id": r["id"],
                "question_type": r["question_type"],
                "difficulty": r["difficulty"],
                "topic": r["topic"],
                "question": r["question"],
                "options": json.loads(r["options_json"] or "[]"),
                "correct": r["correct"],
                "explanation": r["explanation"],
                "source_chunk_ids": json.loads(r["source_chunk_ids_json"] or "[]"),
                "source_pages": json.loads(r["source_pages_json"] or "[]"),
                "date": r["date"],
                "user_answer": r["user_answer"],
                "is_correct": r["is_correct"],
                "score": r["score"],
                "max_score": r["max_score"],
                "feedback": r["feedback"],
                "missing_concepts": json.loads(r["missing_concepts_json"] or "[]"),
                "incorrect_concepts": json.loads(r["incorrect_concepts_json"] or "[]"),
                "suggested_improvements": r["suggested_improvements"],
            }
            grouped[key_map.get(r["question_type"], "short_questions")].append(item)
        return grouped
    finally:
        conn.close()


def find_question_for_user(
    chat_id: str,
    user_id: str,
    question_id: Optional[str],
    question_text: str,
    question_type: str,
) -> Optional[dict]:
    conn = get_conn()
    try:
        if question_id:
            row = conn.execute(
                """
                SELECT q.*
                FROM questions q
                JOIN sessions s ON s.chat_id = q.chat_id
                WHERE q.id = ? AND q.chat_id = ? AND s.user_id = ?
                """,
                (question_id, chat_id, user_id),
            ).fetchone()
            if row:
                return dict(row)

        if question_text:
            row = conn.execute(
                """
                SELECT q.*
                FROM questions q
                JOIN sessions s ON s.chat_id = q.chat_id
                WHERE q.chat_id = ? AND s.user_id = ? AND q.question_type = ?
                  AND LOWER(TRIM(q.question)) = LOWER(TRIM(?))
                ORDER BY q.rowid DESC LIMIT 1
                """,
                (chat_id, user_id, question_type, question_text),
            ).fetchone()
            if row:
                return dict(row)
        return None
    finally:
        conn.close()


def load_proficiency_for_user(chat_id: str, user_id: str) -> List[dict]:
    conn = get_conn()
    try:
        rows = conn.execute(
            """
            SELECT tp.*
            FROM topic_proficiency tp
            JOIN sessions s ON s.chat_id = tp.chat_id
            WHERE tp.chat_id = ? AND s.user_id = ?
            ORDER BY tp.proficiency_score ASC, tp.attempts DESC
            """,
            (chat_id, user_id),
        ).fetchall()
        out = []
        for r in rows:
            attempts = r["attempts"]
            accuracy = round((r["correct_count"] + 0.5 * r["partial_count"]) / max(attempts, 1), 3)
            out.append({
                "topic": r["topic"],
                "attempts": attempts,
                "correct_count": r["correct_count"],
                "partial_count": r["partial_count"],
                "incorrect_count": r["incorrect_count"],
                "accuracy": accuracy,
                "recent_scores": json.loads(r["recent_scores_json"] or "[]"),
                "proficiency_score": round(float(r["proficiency_score"]), 3),
                "recommended_difficulty": r["recommended_difficulty"],
                "last_seen": r["last_seen"],
                # Backward-compatible display fields for UI pills
                "wrong_count": r["incorrect_count"] + r["partial_count"],
                "status": (
                    "weak"
                    if r["proficiency_score"] < 0.45
                    else ("improving" if r["proficiency_score"] < 0.78 else "strong")
                ),
            })
        return out
    finally:
        conn.close()


def record_attempt_and_proficiency_tx(
    chat_id: str,
    user_id: str,
    question_id: Optional[str],
    user_answer: str,
    is_correct: str,
    score: Optional[int],
    max_score: int,
    feedback: Optional[str],
    missing_concepts: Optional[List[str]],
    incorrect_concepts: Optional[List[str]],
    suggested_improvements: Optional[str],
    topic: str,
    attempt_score_ratio: float,
    now: str,
) -> List[dict]:
    """Atomically updates the question attempt and topic_proficiency inside one SQLite transaction."""
    today = now[:10]
    with transaction() as conn:
        cur = conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE chat_id = ? AND user_id = ?",
            (now, chat_id, user_id),
        )
        if cur.rowcount == 0:
            raise ValueError("Session not found or unauthorized")

        if question_id:
            conn.execute(
                """
                UPDATE questions
                SET user_answer = ?, is_correct = ?, score = ?, max_score = ?,
                    feedback = ?, missing_concepts_json = ?, incorrect_concepts_json = ?,
                    suggested_improvements = ?
                WHERE id = ? AND chat_id = ? AND user_id = ?
                """,
                (
                    user_answer,
                    is_correct,
                    score,
                    max_score,
                    feedback,
                    json.dumps(missing_concepts or []),
                    json.dumps(incorrect_concepts or []),
                    suggested_improvements,
                    question_id,
                    chat_id,
                    user_id,
                ),
            )

        existing = conn.execute(
            """
            SELECT * FROM topic_proficiency
            WHERE chat_id = ? AND user_id = ? AND LOWER(topic) = LOWER(?)
            """,
            (chat_id, user_id, topic),
        ).fetchone()

        if existing:
            attempts = existing["attempts"] + 1
            correct_c = existing["correct_count"] + (1 if is_correct == "correct" else 0)
            partial_c = existing["partial_count"] + (
                1 if is_correct in ("partial", "mostly_correct") else 0
            )
            incorrect_c = existing["incorrect_count"] + (1 if is_correct == "not_correct" else 0)
            recent = json.loads(existing["recent_scores_json"] or "[]")
            recent.append(round(attempt_score_ratio, 3))
            recent = recent[-5:]
            # Weighted recent performance (latest attempts carry higher weight)
            weights = [i + 1 for i in range(len(recent))]
            recent_avg = sum(s * w for s, w in zip(recent, weights)) / sum(weights)
            # Blend recent trend (75%) with previous proficiency (25%) so proficiency improves gradually
            new_prof = max(0.0, min(1.0, 0.75 * recent_avg + 0.25 * float(existing["proficiency_score"])))
            rec_diff = (
                "Easy" if new_prof < 0.45 else ("Medium" if new_prof < 0.78 else "Hard")
            )
            conn.execute(
                """
                UPDATE topic_proficiency
                SET attempts = ?, correct_count = ?, partial_count = ?, incorrect_count = ?,
                    recent_scores_json = ?, proficiency_score = ?, recommended_difficulty = ?, last_seen = ?
                WHERE id = ?
                """,
                (
                    attempts,
                    correct_c,
                    partial_c,
                    incorrect_c,
                    json.dumps(recent),
                    round(new_prof, 4),
                    rec_diff,
                    today,
                    existing["id"],
                ),
            )
        else:
            correct_c = 1 if is_correct == "correct" else 0
            partial_c = 1 if is_correct in ("partial", "mostly_correct") else 0
            incorrect_c = 1 if is_correct == "not_correct" else 0
            recent = [round(attempt_score_ratio, 3)]
            # Initial proficiency starts cautious (even 1 correct answer keeps it improving -> 0.65, not erased)
            init_prof = round(0.65 if is_correct == "correct" else max(0.15, attempt_score_ratio * 0.7), 4)
            rec_diff = (
                "Easy" if init_prof < 0.45 else ("Medium" if init_prof < 0.78 else "Hard")
            )
            conn.execute(
                """
                INSERT INTO topic_proficiency (
                    chat_id, user_id, topic, attempts, correct_count, partial_count,
                    incorrect_count, recent_scores_json, proficiency_score,
                    recommended_difficulty, last_seen
                ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    user_id,
                    topic[:60],
                    correct_c,
                    partial_c,
                    incorrect_c,
                    json.dumps(recent),
                    init_prof,
                    rec_diff,
                    today,
                ),
            )

    return load_proficiency_for_user(chat_id, user_id)
