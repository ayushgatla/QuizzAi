from datetime import datetime
import re
from typing import Dict, List, Optional
from uuid import uuid4

from utils import db
from utils.rag import STOPWORDS


class SessionNotFoundError(LookupError):
    """Raised when a requested session ID does not exist."""


class SessionForbiddenError(PermissionError):
    """Raised when an authenticated user attempts to access another user's session."""


def _extract_fallback_topic(question_text: str) -> str:
    words = [
        w
        for w in re.findall(r"[A-Za-z0-9-]+", question_text or "")
        if w.lower() not in STOPWORDS and len(w) > 2
    ]
    return " ".join(words[:4]) or "General Concept"


class SessionManager:
    """
    DB-backed session & learning state manager.

    Avoids process-local mutable caches for session/history/chunk state so multiple
    backend workers read and write consistent state via SQLite transactions.
    """

    def __init__(self):
        db.init_db()

    def create_session(self, user_id: str) -> tuple[str, dict]:
        chat_id = str(uuid4())
        now = datetime.now().isoformat()
        data = db.create_session_row(chat_id=chat_id, user_id=user_id, now=now)
        return chat_id, data

    def verify_ownership(self, chat_id: str, user_id: str) -> dict:
        owner = db.get_session_owner(chat_id)
        if owner is None:
            raise SessionNotFoundError("Session not found")
        if owner != user_id:
            raise SessionForbiddenError("You do not have permission to access this session")
        session = db.load_session_for_user(chat_id, user_id)
        if session is None:
            raise SessionNotFoundError("Session not found")
        session["session_id"] = session["chat_id"]
        session["processed"] = bool(session.get("processed"))
        return session

    def get_session_detail(self, chat_id: str, user_id: str) -> dict:
        session = self.verify_ownership(chat_id, user_id)
        proficiency = db.load_proficiency_for_user(chat_id, user_id)
        return {
            "chat_id": session["chat_id"],
            "session_id": session["chat_id"],
            "pdf_filename": session["pdf_filename"],
            "page_count": session.get("page_count", 0),
            "processed": session["processed"],
            "weaknesses": [p for p in proficiency if p["proficiency_score"] < 0.78],
            "topic_proficiency": proficiency,
            "created_at": session["created_at"],
            "updated_at": session["updated_at"],
        }

    def list_user_sessions(self, user_id: str) -> List[dict]:
        rows = db.list_sessions_for_user(user_id)
        payloads = []
        for s in rows:
            cid = s["chat_id"]
            messages = db.load_messages_for_user(cid, user_id)
            quizzes = db.load_questions_for_user(cid, user_id)
            proficiency = db.load_proficiency_for_user(cid, user_id)
            payloads.append({
                "chat_id": cid,
                "session_id": cid,
                "pdfFilename": s["pdf_filename"],
                "pageCount": s.get("page_count", 0),
                "pdfUploaded": bool(s["processed"]),
                "messages": [
                    {
                        "text": m["content"],
                        "isUser": m["role"] == "user",
                        "sources": m.get("sources", []),
                        "recommend_quiz": m.get("recommend_quiz", False),
                        "recommended_type": m.get("recommended_type"),
                    }
                    for m in messages
                ],
                "mcqs": quizzes["mcqs"],
                "short_questions": quizzes["short_questions"],
                "long_questions": quizzes["long_questions"],
                "weaknesses": [p for p in proficiency if p["proficiency_score"] < 0.78],
                "topic_proficiency": proficiency,
                "created": s["created_at"],
            })
        return payloads

    def save_uploaded_pdf(
        self,
        chat_id: str,
        user_id: str,
        pdf_filename: str,
        pdf_hash: str,
        pdf_text: str,
        page_count: int,
        chunks: List[dict],
    ):
        self.verify_ownership(chat_id, user_id)
        ok = db.replace_document_chunks(
            chat_id=chat_id,
            user_id=user_id,
            pdf_filename=pdf_filename,
            pdf_hash=pdf_hash,
            pdf_text=pdf_text,
            page_count=page_count,
            chunks=chunks,
            now=datetime.now().isoformat(),
        )
        if not ok:
            raise SessionNotFoundError("Session not found")

    def get_chunks(self, chat_id: str, user_id: str) -> List[dict]:
        self.verify_ownership(chat_id, user_id)
        return db.load_chunks_for_user(chat_id, user_id)

    def get_messages(self, chat_id: str, user_id: str) -> List[dict]:
        self.verify_ownership(chat_id, user_id)
        return db.load_messages_for_user(chat_id, user_id)

    def add_message(
        self,
        chat_id: str,
        user_id: str,
        role: str,
        content: str,
        sources: Optional[List[dict]] = None,
        recommend_quiz: bool = False,
        recommended_type: Optional[str] = None,
    ):
        self.verify_ownership(chat_id, user_id)
        db.add_message_for_user(
            chat_id=chat_id,
            user_id=user_id,
            role=role,
            content=content,
            sources=sources,
            recommend_quiz=recommend_quiz,
            recommended_type=recommended_type,
            now=datetime.now().isoformat(),
        )

    def get_questions(self, chat_id: str, user_id: str) -> Dict[str, List[dict]]:
        self.verify_ownership(chat_id, user_id)
        return db.load_questions_for_user(chat_id, user_id)

    def append_generated_questions(
        self,
        chat_id: str,
        user_id: str,
        question_type: str,
        items: List[dict],
        date_str: Optional[str] = None,
    ) -> List[dict]:
        self.verify_ownership(chat_id, user_id)
        now = datetime.now().isoformat()
        today = date_str or now[:10]

        stamped: List[dict] = []
        for item in items:
            q_copy = dict(item)
            q_copy["id"] = q_copy.get("id") or str(uuid4())
            q_copy["question_type"] = question_type
            q_copy["date"] = q_copy.get("date") or today
            q_copy["difficulty"] = q_copy.get("difficulty") or "Medium"
            q_copy["topic"] = (
                str(q_copy.get("topic") or "").strip()
                or _extract_fallback_topic(q_copy.get("question", ""))
            )
            q_copy.setdefault("options", [])
            q_copy.setdefault("correct", "")
            q_copy.setdefault("explanation", "")
            q_copy.setdefault("source_chunk_ids", [])
            q_copy.setdefault("source_pages", [])
            q_copy.setdefault("user_answer", None)
            q_copy.setdefault("is_correct", None)
            q_copy.setdefault("score", None)
            q_copy.setdefault("max_score", 100)
            q_copy.setdefault("feedback", None)
            q_copy.setdefault("missing_concepts", [])
            q_copy.setdefault("incorrect_concepts", [])
            q_copy.setdefault("suggested_improvements", None)
            stamped.append(q_copy)

        db.insert_questions_for_user(chat_id, user_id, stamped, now=now)
        return stamped

    def get_proficiency(self, chat_id: str, user_id: str) -> List[dict]:
        self.verify_ownership(chat_id, user_id)
        return db.load_proficiency_for_user(chat_id, user_id)

    def record_question_result(
        self,
        chat_id: str,
        user_id: str,
        question_type: str,
        question_id: Optional[str],
        question_text: str,
        user_answer: str,
        is_correct: str,
        score: Optional[int] = None,
        max_score: int = 100,
        feedback: Optional[str] = None,
        missing_concepts: Optional[List[str]] = None,
        incorrect_concepts: Optional[List[str]] = None,
        suggested_improvements: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> List[dict]:
        self.verify_ownership(chat_id, user_id)
        matched = db.find_question_for_user(
            chat_id=chat_id,
            user_id=user_id,
            question_id=question_id,
            question_text=question_text,
            question_type=question_type,
        )
        matched_id = matched["id"] if matched else question_id
        resolved_topic = (
            (topic or "").strip()
            or (matched["topic"] if matched else "")
            or _extract_fallback_topic(question_text)
        )

        if score is not None and max_score > 0:
            attempt_ratio = max(0.0, min(1.0, float(score) / float(max_score)))
        elif is_correct == "correct":
            attempt_ratio = 1.0
        elif is_correct == "mostly_correct":
            attempt_ratio = 0.8
        elif is_correct == "partial":
            attempt_ratio = 0.5
        else:
            attempt_ratio = 0.0

        return db.record_attempt_and_proficiency_tx(
            chat_id=chat_id,
            user_id=user_id,
            question_id=matched_id,
            user_answer=user_answer,
            is_correct=is_correct,
            score=score,
            max_score=max_score,
            feedback=feedback,
            missing_concepts=missing_concepts,
            incorrect_concepts=incorrect_concepts,
            suggested_improvements=suggested_improvements,
            topic=resolved_topic,
            attempt_score_ratio=attempt_ratio,
            now=datetime.now().isoformat(),
        )

    def delete_session(self, chat_id: str, user_id: str) -> bool:
        self.verify_ownership(chat_id, user_id)
        return db.delete_session_for_user(chat_id, user_id)


session_manager = SessionManager()
