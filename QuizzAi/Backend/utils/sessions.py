from datetime import datetime
from typing import Dict, List, Optional
from uuid import uuid4

from utils import db
from utils.llm_chain import llm_manager


class SessionManager:
    def __init__(self):
        db.init_db()
        self.sessions: Dict[str, dict] = {}

    def _hydrate(self, session_data: dict) -> dict:
        chat_id = session_data["chat_id"]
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

    def delete_session(self, chat_id: str) -> bool:
        self.sessions.pop(chat_id, None)
        llm_manager.clean_session(chat_id)
        db.delete_session_row(chat_id)
        return True


session_manager = SessionManager()