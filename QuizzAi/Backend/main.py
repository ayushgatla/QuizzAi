from contextlib import asynccontextmanager
import hashlib
import logging
import os
from typing import Literal, Optional

from fastapi import Body, Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import Config
from utils import rag
from utils.auth import AuthenticatedUser, get_current_user
from utils.llm_chain import llm_manager
from utils.logging_config import configure_logging
from utils.pdf_parser import PDFProcessingError, extract_pages
from utils.sessions import (
    SessionForbiddenError,
    SessionNotFoundError,
    session_manager,
)

configure_logging(Config.LOG_LEVEL)
logger = logging.getLogger("quizzai.api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Config.validate(strict=Config.is_prod())
    yield


app = FastAPI(
    title=Config.APP_NAME,
    description="Secure, adaptive AI study assistant powered by Supabase Auth, Hybrid RAG, LangChain, and Groq",
    version="0.4.0",
    lifespan=lifespan,
)

cors_origins = Config.get_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=bool(cors_origins and "*" not in cors_origins),
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)


class AnswerCheckRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=12000)
    question_type: Literal["short", "long"] = "short"
    question_id: Optional[str] = None
    topic: Optional[str] = None


class QuizAnswerRecordRequest(BaseModel):
    question_id: Optional[str] = None
    question: str = ""
    question_type: Literal["mcq", "short", "long"] = "mcq"
    selected: str = Field(min_length=1, max_length=2000)
    is_correct: bool
    topic: Optional[str] = None


def _raise_session_error(exc: Exception):
    if isinstance(exc, SessionNotFoundError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, SessionForbiddenError):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    raise exc


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "app": Config.APP_NAME,
        "version": "0.4.0",
        "provider": "groq",
        "model": Config.GROQ_MODEL,
        "auth_required": Config.AUTH_REQUIRED,
        "groq_configured": bool(Config.GROQ_API_KEY),
    }


@app.post("/session")
def new_session(current_user: AuthenticatedUser = Depends(get_current_user)):
    chat_id, data = session_manager.create_session(user_id=current_user.user_id)
    return {
        "chat_id": chat_id,
        "session_id": data["session_id"],
        "created_at": data["created_at"],
    }


@app.get("/sessions")
def list_sessions(current_user: AuthenticatedUser = Depends(get_current_user)):
    return session_manager.list_user_sessions(current_user.user_id)


@app.get("/session/{chat_id}")
def get_session_info(
    chat_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    try:
        return session_manager.get_session_detail(chat_id, current_user.user_id)
    except (SessionNotFoundError, SessionForbiddenError) as ex:
        _raise_session_error(ex)


@app.delete("/session/{chat_id}")
def delete_session(
    chat_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    try:
        session_manager.delete_session(chat_id, current_user.user_id)
        return {"message": "Session deleted"}
    except (SessionNotFoundError, SessionForbiddenError) as ex:
        _raise_session_error(ex)


async def _handle_pdf_upload(chat_id: str, file: UploadFile, user_id: str):
    try:
        session_manager.verify_ownership(chat_id, user_id)
    except (SessionNotFoundError, SessionForbiddenError) as ex:
        _raise_session_error(ex)

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
    if len(content) > Config.MAX_PDF_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"PDF exceeds maximum allowed size of {Config.MAX_PDF_SIZE // (1024 * 1024)}MB.",
        )

    temp_path = f"temp_{chat_id}.pdf"
    try:
        with open(temp_path, "wb") as f:
            f.write(content)

        extraction = extract_pages(temp_path)
        pdf_hash = hashlib.sha256(content).hexdigest()
        indexed_chunks = rag.build_indexed_chunks(
            extraction.pages,
            doc_id=f"{chat_id}_{pdf_hash[:12]}",
            chunk_size=Config.CHUNK_SIZE,
            overlap=Config.CHUNK_OVERLAP,
            use_cache=True,
        )
        if not indexed_chunks:
            raise PDFProcessingError("No readable text chunks could be extracted from the PDF.")

        session_manager.save_uploaded_pdf(
            chat_id=chat_id,
            user_id=user_id,
            pdf_filename=file.filename,
            pdf_hash=pdf_hash,
            pdf_text=extraction.full_text,
            page_count=extraction.page_count,
            chunks=indexed_chunks,
        )

        return {
            "message": "PDF processed and indexed",
            "filename": file.filename,
            "page_count": extraction.page_count,
            "ocr_used": extraction.ocr_used,
            "characters_extracted": len(extraction.full_text),
            "chunks_created": len(indexed_chunks),
            "embedding_model": indexed_chunks[0].get("embedding_model"),
        }
    except PDFProcessingError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    except HTTPException:
        raise
    except Exception as ex:
        logger.exception("Unexpected PDF processing failure chat_id=%s err=%s", chat_id, type(ex).__name__)
        raise HTTPException(status_code=500, detail="Failed to process PDF document.")
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


@app.post("/api/pdf/upload/{chat_id}")
async def upload(
    chat_id: str,
    file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    return await _handle_pdf_upload(chat_id, file, current_user.user_id)


@app.post("/upload/{chat_id}")
async def upload_pdf_to_session(
    chat_id: str,
    file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    return await _handle_pdf_upload(chat_id, file, current_user.user_id)


@app.post("/generate/{chat_id}")
def generate(
    chat_id: str,
    typeof: str,
    count: int = 5,
    date: Optional[str] = Query(default=None),
    difficulty: Optional[Literal["Easy", "Medium", "Hard"]] = Query(default=None),
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    try:
        session = session_manager.verify_ownership(chat_id, current_user.user_id)
    except (SessionNotFoundError, SessionForbiddenError) as ex:
        _raise_session_error(ex)

    if not session["processed"]:
        raise HTTPException(status_code=400, detail="No PDF uploaded for this session.")

    if typeof not in ("mcq", "short", "long"):
        raise HTTPException(status_code=400, detail="Invalid question type. Use: mcq, short, or long.")

    if count < 1 or count > 25:
        raise HTTPException(status_code=400, detail="Count must be between 1 and 25.")

    try:
        chunks = session_manager.get_chunks(chat_id, current_user.user_id)
        proficiency = session_manager.get_proficiency(chat_id, current_user.user_id)
        existing_grouped = session_manager.get_questions(chat_id, current_user.user_id)
        key_map = {"mcq": "mcqs", "short": "short_questions", "long": "long_questions"}
        key = key_map[typeof]

        generated = llm_manager.generate_questions(
            chunks=chunks,
            question_type=typeof,
            count=count,
            proficiency=proficiency,
            existing_questions=existing_grouped.get(key, []),
            difficulty=difficulty,
        )
        stamped = session_manager.append_generated_questions(
            chat_id=chat_id,
            user_id=current_user.user_id,
            question_type=typeof,
            items=generated[key],
            date_str=date,
        )
        updated_prof = session_manager.get_proficiency(chat_id, current_user.user_id)
        return {
            key: stamped,
            "weaknesses": [p for p in updated_prof if p["proficiency_score"] < 0.78],
            "topic_proficiency": updated_prof,
        }
    except ValueError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    except Exception as ex:
        logger.exception("Question generation failed chat_id=%s err=%s", chat_id, type(ex).__name__)
        raise HTTPException(status_code=500, detail="Failed to generate questions from LLM provider.")


@app.post("/quizzes/{chat_id}/answer")
def record_quiz_answer(
    chat_id: str,
    data: QuizAnswerRecordRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    try:
        session_manager.verify_ownership(chat_id, current_user.user_id)
    except (SessionNotFoundError, SessionForbiddenError) as ex:
        _raise_session_error(ex)

    status_str = "correct" if data.is_correct else "not_correct"
    score_val = 100 if data.is_correct else 0
    proficiency = session_manager.record_question_result(
        chat_id=chat_id,
        user_id=current_user.user_id,
        question_type=data.question_type,
        question_id=data.question_id,
        question_text=data.question,
        user_answer=data.selected,
        is_correct=status_str,
        score=score_val,
        max_score=100,
        topic=data.topic,
    )
    return {
        "weaknesses": [p for p in proficiency if p["proficiency_score"] < 0.78],
        "topic_proficiency": proficiency,
    }


@app.post("/shorts_check/{chat_id}")
def shorts_check(
    chat_id: str,
    question: Optional[str] = Query(default=None),
    answer: Optional[str] = Query(default=None),
    question_type: Literal["short", "long"] = Query(default="short"),
    body: Optional[AnswerCheckRequest] = Body(default=None),
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    try:
        session = session_manager.verify_ownership(chat_id, current_user.user_id)
    except (SessionNotFoundError, SessionForbiddenError) as ex:
        _raise_session_error(ex)

    if not session["processed"]:
        raise HTTPException(status_code=400, detail="No PDF uploaded for this session.")

    q_text = (body.question if body and body.question else question) or ""
    a_text = (body.answer if body and body.answer else answer) or ""
    q_type = (body.question_type if body and body.question_type else question_type) or "short"
    q_id = body.question_id if body else None
    q_topic = body.topic if body else None

    if not q_text.strip() or not a_text.strip():
        raise HTTPException(status_code=400, detail="Both question and answer are required.")

    try:
        chunks = session_manager.get_chunks(chat_id, current_user.user_id)
        result = llm_manager.check_answer(chunks, q_text, a_text, question_type=q_type)
        proficiency = session_manager.record_question_result(
            chat_id=chat_id,
            user_id=current_user.user_id,
            question_type=q_type,
            question_id=q_id,
            question_text=q_text,
            user_answer=a_text,
            is_correct=result["is_correct"],
            score=result["score"],
            max_score=result["max_score"],
            feedback=result["explanation"],
            missing_concepts=result["missing_concepts"],
            incorrect_concepts=result["incorrect_concepts"],
            suggested_improvements=result["suggested_improvements"],
            topic=q_topic,
        )
        result["weaknesses"] = [p for p in proficiency if p["proficiency_score"] < 0.78]
        result["topic_proficiency"] = proficiency
        return result
    except ValueError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    except Exception as ex:
        logger.exception("Answer evaluation failed chat_id=%s err=%s", chat_id, type(ex).__name__)
        raise HTTPException(status_code=500, detail="Failed to grade answer.")


@app.post("/chat/{chat_id}")
def chat(
    chat_id: str,
    data: ChatRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    try:
        session_manager.verify_ownership(chat_id, current_user.user_id)
    except (SessionNotFoundError, SessionForbiddenError) as ex:
        _raise_session_error(ex)

    if not data.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    try:
        chunks = session_manager.get_chunks(chat_id, current_user.user_id)
        history_messages = session_manager.get_messages(chat_id, current_user.user_id)
        proficiency = session_manager.get_proficiency(chat_id, current_user.user_id)

        res = llm_manager.chat(
            chunks=chunks,
            history_messages=history_messages,
            user_prompt=data.prompt,
            proficiency=proficiency,
        )
        session_manager.add_message(
            chat_id, current_user.user_id, role="user", content=data.prompt
        )
        session_manager.add_message(
            chat_id,
            current_user.user_id,
            role="assistant",
            content=res["answer"],
            sources=res["sources"],
            recommend_quiz=res["recommend_quiz"],
            recommended_type=res["recommended_type"],
        )
        return {
            "answer": res["answer"],
            "sources": res["sources"],
            "recommend_quiz": res["recommend_quiz"],
            "recommended_type": res["recommended_type"],
            "weaknesses": [p for p in proficiency if p["proficiency_score"] < 0.78],
            "topic_proficiency": proficiency,
        }
    except ValueError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    except Exception as ex:
        logger.exception("Chat failed chat_id=%s err=%s", chat_id, type(ex).__name__)
        raise HTTPException(status_code=500, detail="Chat request failed.")
