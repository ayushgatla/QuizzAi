from datetime import datetime
import re
from typing import Dict, List, Optional
from uuid import uuid4

from utils import db
from utils.llm_chain import llm_manager, STOPWORDS


def _topic_tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(t) > 2 and t not in STOPWORDS
    }


def _extract_fallback_topic(question_text: str) -> str:
    words = [
        w
        for w in re.findall(r"[A-Za-z0-9-]+", question_text or "")
        if w.lower() not in STOPWORDS and len(w) > 2
    ]
    return " ".join(words[:4]) or "General Concept"


def _topics_match(a: str, b: str) -> bool:
    if not a or not b:
        return False
    la, lb = a.strip().lower(), b.strip().lower()
    if la == lb or la in lb or lb in la:
        return True
    ta, tb = _topic_tokens(la), _topic_tokens(lb)
    if not ta or not tb:
        return False
    overlap = len(ta & tb)
    return overlap >= 2 or (overlap >= 1 and min(len(ta), len(tb)) == 1)


class SessionManager:
    def __init__(self):
        db.init_db()
        self.sessions: Dict[str, dict] = {}

    def _hydrate(self, session_data: dict) -> dict:
        chat_id = session_data["chat_id"]
        session_data.setdefault(
            "quizzes", {"mcqs": [], "short_questions": [], "long_questions": []}
        )
        session_data.setdefault("weaknesses", [])
        self.sessions[chat_id] = session_data
        llm_manager.create_session_state(chat_id)
        if session_data.get("chunks"):
            llm_manager.set_pdf_chunks(chat_id, session_data["chunks"])
        if session_data.get("messages"):
            llm_manager.hydrate_history(chat_id, session_data["messages"])
        return session_data

    def create_session(self, user_id: str = "anonymous") -> tuple[str, dict]:
        chat_id = str(uuid4())
        now = datetime.now().isoformat()
        session_data = {
            "chat_id": chat_id,
            "session_id": chat_id,
            "user_id": user_id or "anonymous",
            "pdf_text": None,
            "pdf_filename": None,
            "chunks": [],
            "processed": False,
            "messages": [],
            "quizzes": {"mcqs": [], "short_questions": [], "long_questions": []},
            "weaknesses": [],
            "created_at": now,
            "updated_at": now,
        }
        db.save_session(session_data)
        self._hydrate(session_data)
        return chat_id, session_data

    def get_session(self, chat_id: str) -> Optional[dict]:
        if chat_id in self.sessions:
            return self.sessions[chat_id]
        row = db.load_session(chat_id)
        return self._hydrate(row) if row else None

    def list_user_sessions(self, user_id: str) -> List[dict]:
        rows = db.load_user_sessions(user_id or "anonymous")
        return [self._hydrate(r) for r in rows]

    def update_session(self, chat_id: str, updates: dict) -> bool:
        session = self.get_session(chat_id)
        if not session:
            return False
        session.update(updates)
        session["updated_at"] = datetime.now().isoformat()
        db.save_session(session)
        return True

    def add_message(self, chat_id: str, message: dict) -> bool:
        session = self.get_session(chat_id)
        if not session:
            return False
        session["messages"].append({**message, "timestamp": datetime.now().isoformat()})
        session["updated_at"] = datetime.now().isoformat()
        db.save_session(session)
        return True

    def append_generated_questions(
        self, chat_id: str, question_type: str, items: List[dict], date_str: Optional[str] = None
    ) -> List[dict]:
        session = self.get_session(chat_id)
        if not session:
            return items
        key_map = {"mcq": "mcqs", "short": "short_questions", "long": "long_questions"}
        key = key_map[question_type]
        today = date_str or datetime.now().strftime("%Y-%m-%d")

        stamped: List[dict] = []
        for item in items:
            q_copy = dict(item)
            q_copy["id"] = q_copy.get("id") or str(uuid4())
            q_copy["date"] = q_copy.get("date") or today
            q_copy["topic"] = (
                str(q_copy.get("topic") or "").strip()
                or _extract_fallback_topic(q_copy.get("question", ""))
            )
            q_copy.setdefault("user_answer", None)
            q_copy.setdefault("is_correct", None)
            q_copy.setdefault("score", None)
            q_copy.setdefault("feedback", None)
            stamped.append(q_copy)

        session.setdefault(
            "quizzes", {"mcqs": [], "short_questions": [], "long_questions": []}
        )
        session["quizzes"].setdefault(key, []).extend(stamped)
        session["updated_at"] = datetime.now().isoformat()
        db.save_session(session)
        return stamped

    def record_question_result(
        self,
        chat_id: str,
        question_type: str,
        question_id: Optional[str],
        question_text: str,
        user_answer: str,
        is_correct: str,
        score: Optional[int] = None,
        feedback: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> List[dict]:
        session = self.get_session(chat_id)
        if not session:
            return []

        key_map = {"mcq": "mcqs", "short": "short_questions", "long": "long_questions"}
        key = key_map.get(question_type, "short_questions")
        quiz_list = session.setdefault("quizzes", {}).setdefault(key, [])

        matched = None
        if question_id:
            matched = next((q for q in quiz_list if q.get("id") == question_id), None)
        if not matched and question_text:
            matched = next(
                (q for q in quiz_list if q.get("question", "").strip() == question_text.strip()),
                None,
            )

        if matched is not None:
            matched["user_answer"] = user_answer
            matched["is_correct"] = is_correct
            if score is not None:
                matched["score"] = score
            if feedback is not None:
                matched["feedback"] = feedback

        resolved_topic = (
            (topic or "").strip()
            or (matched.get("topic") if matched else "")
            or _extract_fallback_topic(question_text)
        )

        weaknesses = session.setdefault("weaknesses", [])
        today = datetime.now().strftime("%Y-%m-%d")

        if is_correct == "correct":
            # Student answered correctly -> clear matching weakness from active context
            session["weaknesses"] = [
                w
                for w in weaknesses
                if not (
                    _topics_match(w.get("topic", ""), resolved_topic)
                    or _topics_match(w.get("topic", ""), question_text)
                )
            ]
        else:
            existing = next(
                (w for w in weaknesses if _topics_match(w.get("topic", ""), resolved_topic)),
                None,
            )
            if existing:
                existing["wrong_count"] = int(existing.get("wrong_count", 1)) + 1
                existing["last_seen"] = today
                if len(resolved_topic) > len(existing["topic"]) and len(resolved_topic) <= 45:
                    existing["topic"] = resolved_topic
            else:
                weaknesses.append({
                    "topic": resolved_topic[:45],
                    "wrong_count": 1,
                    "last_seen": today,
                })
            weaknesses.sort(key=lambda w: w.get("wrong_count", 1), reverse=True)
            session["weaknesses"] = weaknesses[:8]

        session["updated_at"] = datetime.now().isoformat()
        db.save_session(session)
        return session["weaknesses"]

    def delete_session(self, chat_id: str) -> bool:
        self.sessions.pop(chat_id, None)
        llm_manager.clean_session(chat_id)
        db.delete_session_row(chat_id)
        return True


session_manager = SessionManager()
