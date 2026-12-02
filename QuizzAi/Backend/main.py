from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from pydantic import BaseModel

from config import Config
from utils.llm_chain import llm_manager
from utils.pdf_parser import extract_text
from utils.sessions import session_manager
import os

app = FastAPI(
    title=Config.APP_NAME,
    description="AI-powered question generation and study assistant from PDFs (LangChain + Groq)",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    prompt: str


class AnswerCheckRequest(BaseModel):
    question: str
    answer: str
    question_type: Optional[str] = "short"


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "app": Config.APP_NAME,
        "provider": "groq",
        "model": Config.GROQ_MODEL,
        "groq_configured": bool(Config.GROQ_API_KEY),
    }


@app.post("/session")
def new_session(user_id: str = Query(default="anonymous")):
    chat_id, data = session_manager.create_session(user_id=user_id)
    return {
        "chat_id": chat_id,
        "session_id": data["session_id"],
        "user_id": data["user_id"],
        "created_at": data["created_at"],
    }


@app.get("/sessions")
def list_sessions(user_id: str = Query(default="anonymous")):
    rows = session_manager.list_user_sessions(user_id)
    return [
        {
            "chat_id": s["chat_id"],
            "session_id": s["session_id"],
            "pdfFilename": s["pdf_filename"],
            "pdfUploaded": s["processed"],
            "messages": [
                {"text": m["content"], "isUser": m["role"] == "user"}
                for m in s.get("messages", [])
            ],
            "created": s["created_at"],
        }
        for s in rows
    ]

@app.delete("/session/{chat_id}")
def delete_session(chat_id: str):
    session = session_manager.get_session(chat_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    session_manager.delete_session(chat_id)
    return {"message": "Session deleted"}


async def _handle_pdf_upload(chat_id: str, file: UploadFile):
    session = session_manager.get_session(chat_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    content = await file.read()
    if len(content) > Config.MAX_PDF_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"PDF exceeds maximum allowed size of {Config.MAX_PDF_SIZE // (1024 * 1024)}MB",
        )

    temp_path = f"temp_{chat_id}.pdf"
    try:
        with open(temp_path, "wb") as f:
            f.write(content)

        pdf_text = extract_text(temp_path)
        if not pdf_text.strip():
            raise HTTPException(
                status_code=400,
                detail="Could not extract text from PDF (the PDF may be empty or scanned images).",
            )

        chunks = llm_manager.chunk_text(pdf_text)
        session_manager.update_session(
            chat_id,
            {
                "pdf_text": pdf_text,
                "pdf_filename": file.filename,
                "chunks": chunks,
                "processed": True,
            },
        )
        llm_manager.set_pdf_chunks(chat_id, chunks)

        return {
            "message": "PDF processed and chunked",
            "filename": file.filename,
            "characters_extracted": len(pdf_text),
            "chunks_created": len(chunks),
        }
    except HTTPException:
        raise
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(ex)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/api/pdf/upload/{chat_id}")
async def upload(chat_id: str, file: UploadFile = File(...)):
    return await _handle_pdf_upload(chat_id, file)


@app.post("/upload/{chat_id}")
async def upload_pdf_to_session(chat_id: str, file: UploadFile = File(...)):
    return await _handle_pdf_upload(chat_id, file)


@app.post("/generate/{chat_id}")
def generate(chat_id: str, typeof: str, count: int = 5):
    session = session_manager.get_session(chat_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if not session["processed"]:
        raise HTTPException(status_code=400, detail="No PDF uploaded for this session")

    if typeof not in ("mcq", "short", "long"):
        raise HTTPException(status_code=400, detail="Invalid question type. Use: mcq, short, or long")

    if count < 1 or count > 25:
        raise HTTPException(status_code=400, detail="Count must be between 1 and 25")

    try:
        return llm_manager.generate_questions(chat_id, typeof, count)
    except ValueError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Failed to generate questions: {str(ex)}")


@app.post("/shorts_check/{chat_id}")
def shorts_check(
    chat_id: str,
    question: Optional[str] = Query(default=None),
    answer: Optional[str] = Query(default=None),
    question_type: str = Query(default="short"),
    body: Optional[AnswerCheckRequest] = Body(default=None),
):
    session = session_manager.get_session(chat_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if not session["processed"]:
        raise HTTPException(status_code=400, detail="No PDF uploaded for this session")

    q_text = (body.question if body and body.question else question) or ""
    a_text = (body.answer if body and body.answer else answer) or ""
    q_type = (body.question_type if body and body.question_type else question_type) or "short"

    if not q_text.strip() or not a_text.strip():
        raise HTTPException(status_code=400, detail="Both question and answer are required")

    try:
        result = llm_manager.check_answer(chat_id, q_text, a_text, question_type=q_type)
        return result
    except ValueError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Failed to grade answer: {str(ex)}")


@app.post("/chat/{chat_id}")
def chat(chat_id: str, data: ChatRequest):
    session = session_manager.get_session(chat_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if not data.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    try:
        answer = llm_manager.chat(chat_id, data.prompt)
        session_manager.add_message(chat_id, {"role": "user", "content": data.prompt})
        session_manager.add_message(chat_id, {"role": "assistant", "content": answer})
        return {"answer": answer}
    except ValueError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(ex)}")
