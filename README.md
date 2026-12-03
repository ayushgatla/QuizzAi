# QuizzAi — Adaptive AI Study Assistant

QuizzAi turns uploaded PDFs into an interactive study workspace with side-by-side PDF viewing, ChatGPT-style Markdown tutoring, date-organized MCQ/Short/Long quizzes, structured partial-credit grading, and persistent topic-proficiency tracking.

---

## 1. Project Overview
QuizzAi combines a static Tailwind/Vanilla JS frontend, **Supabase Auth** (Google OAuth + Email/Password with backend JWT verification), a **FastAPI** backend, **Hybrid RAG** (BM25 + dense semantic embeddings cached in SQLite), and **LangChain + Groq** inference.

## 2. Features
- **Supabase Authentication & IDOR Isolation:** Cryptographic backend JWT verification (`ES256` JWKS / `HS256`) with strict per-user ownership on every session, PDF, message, quiz, and proficiency record.
- **Page-Aware PDF Ingestion:** Page-level text extraction via PyMuPDF, multi-page header/footer deduplication, corrupted/oversized file checks, and optional OCR fallback (`rapidocr-onnxruntime`) for scanned PDFs.
- **Hybrid RAG with Source Citations:** Combines BM25 lexical scoring and dense semantic similarity with persistent SQLite embedding caching and PDF page badges (`Page X`) on chat replies and generated questions.
- **Question Generation:** Generates **MCQs**, **Short Answer**, and **Long Essay** questions validated via Pydantic, tagged with `topic`, `difficulty` (`Easy`/`Medium`/`Hard`), `date`, and source pages, with duplicate suppression.
- **Structured Partial-Credit Grading:** Evaluates short and long answers (`0–100`) into `correct`, `mostly_correct`, `partial`, and `not_correct` bands with `missing_concepts`, `incorrect_concepts`, and `suggested_improvements`.
- **Adaptive Topic Proficiency:** Tracks attempts, correct/partial/incorrect counts, weighted recent performance, and proficiency (`0.0–1.0`) per topic—adapting quiz difficulty and steering chat explanations without erasing weaknesses after a single correct answer.
- **ChatGPT-Style UI & Date Tabs:** Markdown tables/code blocks (`marked` + `DOMPurify`), date-wise filter pills (`All`, `Today`, prior dates), persisted answers across reloads, and periodic quiz recommendations in chat.

## 3. Architecture Diagram

```text
Frontend (index.html, QuizzAi/index.html, auth.js, supabase.js)
   │  HTTPS + Authorization: Bearer <Supabase JWT>
   ▼
FastAPI Backend (QuizzAi/Backend/main.py)
   ├── utils/auth.py        -> Supabase JWKS / JWT verification -> user_id (sub)
   ├── utils/pdf_parser.py  -> Page extraction + optional RapidOCR fallback
   ├── utils/rag.py         -> Chunking + BM25 + Dense Embeddings + Reranking
   ├── utils/llm_chain.py   -> LangChain + Groq (Retry, Pydantic, Prompt Guard)
   ├── utils/sessions.py    -> Ownership checks + adaptive proficiency logic
   └── utils/db.py          -> SQLite (WAL, Foreign Keys, Transactions)
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for component details.

## 4. Technology Stack
- **Frontend:** HTML5, Tailwind CSS (CDN), Vanilla ES Modules, `marked`, `DOMPurify`, `js-confetti`, `@supabase/supabase-js` v2
- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, PyJWT (`cryptography`)
- **AI & RAG:** LangChain (`langchain-core`, `langchain-groq`), Groq API (`openai/gpt-oss-120b`), `numpy`, `scikit-learn`, optional `sentence-transformers` (`all-MiniLM-L6-v2`)
- **PDF & OCR:** PyMuPDF (`pymupdf`), `rapidocr-onnxruntime`
- **Database & Deployment:** SQLite (WAL mode), Docker, GitHub Actions, Azure Container Apps

## 5. RAG Pipeline Explanation
1. Uploaded PDFs are split page-by-page into overlapping chunks (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`) retaining `doc_id`, `chunk_id`, and `page_number`.
2. Chunk embeddings are computed once and cached in `embedding_cache` keyed by `(model, sha256(text))`.
3. Retrieval computes normalized BM25 scores and dense cosine similarities, ranks via `HYBRID_ALPHA * semantic + (1 - HYBRID_ALPHA) * bm25`, applies a bigram phrase reranker, and returns top-k excerpts inside `<untrusted_pdf_excerpts>` delimiters.
4. Benchmark metrics comparing BM25, semantic, and hybrid retrieval are documented in [EVALUATION.md](EVALUATION.md).

## 6. Authentication and Security Architecture
- Every protected endpoint requires `Authorization: Bearer <token>` verified via `PyJWKClient` against `SUPABASE_JWKS_URL` (or `SUPABASE_JWT_SECRET` for `HS256`).
- Missing/invalid/expired tokens return `401 Unauthorized`; cross-user access returns `403 Forbidden`.
- CORS wildcard `*` is rejected in `ENVIRONMENT=prod`.
- See [SECURITY.md](SECURITY.md) and [AUDIT.md](AUDIT.md).

## 7. Database Design
Normalized SQLite schema (`QuizzAi/Backend/utils/db.py`) with `PRAGMA foreign_keys = ON` and WAL mode:
- `sessions`: Session ownership (`chat_id`, `user_id`), PDF hash, page count, processed flag.
- `document_chunks`: Page-indexed chunks (`chunk_id`, `doc_id`, `page_number`, `text`, `embedding_json`).
- `embedding_cache`: Persistent vector cache keyed by content hash + model ID.
- `messages`: User/assistant chat turns, source page metadata, and quiz recommendations.
- `questions`: Generated MCQs/Short/Long questions, citations, student answers, scores, and rubric feedback.
- `topic_proficiency`: Per-topic attempts, breakdown counts, recent weighted scores, `proficiency_score`, and `recommended_difficulty`.

## 8. Installation Instructions

```powershell
git clone https://github.com/ayushgatla/QuizzAi.git
cd QuizzAi\QuizzAi\Backend
python -m pip install -r requirements.txt
```

*(Optional locally for transformer embeddings: `pip install sentence-transformers` — falls back cleanly to lightweight `char_ngram` embeddings if not installed.)*

## 9. Environment Variable Configuration
Copy `QuizzAi/Backend/.env.example` (or root `.env.example`) to `QuizzAi/Backend/.env` and set your keys:

| Variable | Description | Default / Example |
|---|---|---|
| `ENVIRONMENT` | `dev` or `prod` | `dev` |
| `GROQ_API_KEY` | Groq API secret key | *(required)* |
| `GROQ_MODEL` | Groq chat model ID | `openai/gpt-oss-120b` |
| `SUPABASE_URL` | Supabase project URL for JWKS | `https://your-ref.supabase.co` |
| `SUPABASE_JWT_AUDIENCE` | Expected JWT `aud` claim | `authenticated` |
| `SUPABASE_JWT_SECRET` | Optional HS256 secret fallback | *(optional)* |
| `AUTH_REQUIRED` | Enforce Bearer JWT auth | `true` |
| `CORS_ORIGINS` | Comma-separated allowed origins | `http://127.0.0.1:5500,http://localhost:5500` |
| `EMBEDDING_PROVIDER` | `auto`, `sentence_transformers`, or `char_ngram` | `auto` |
| `HYBRID_ALPHA` | Semantic weight in `[0, 1]` | `0.55` |
| `ENABLE_OCR_FALLBACK` | Enable RapidOCR for scanned PDFs | `true` |
| `DB_PATH` | SQLite file path | `QuizzAi/Backend/quizzai.db` |

Configure frontend Supabase URL and publishable key in [supabase.js](supabase.js).

## 10. Running Frontend and Backend

**Backend** (from `QuizzAi/Backend`):
```powershell
python run_server.py
```
Backend runs at `http://127.0.0.1:8080` (docs at `/docs`).

**Frontend** (from repository root):
```powershell
python -m http.server 5500
```
Open `http://127.0.0.1:5500/index.html`. (Note: `QuizzAi/index.html` automatically targets `http://127.0.0.1:8080` on localhost and the Azure Container App URL in production.)

## 11. Running Tests

```powershell
cd QuizzAi\Backend
python -m pytest -v
```

To run the retrieval benchmark:
```powershell
cd QuizzAi\Backend
python eval_rag.py
```

## 12. API Endpoint Documentation

All endpoints except `GET /health` require `Authorization: Bearer <supabase_jwt>`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service status, model, and config check |
| `POST` | `/session` | Create a new session owned by authenticated user |
| `GET` | `/sessions` | List authenticated user's sessions, quizzes, and proficiency |
| `GET` | `/session/{chat_id}` | Get owned session metadata and topic proficiency |
| `DELETE` | `/session/{chat_id}` | Delete owned session and cascaded records |
| `POST` | `/api/pdf/upload/{chat_id}` | Upload PDF, extract pages/OCR, chunk, and embed |
| `POST` | `/upload/{chat_id}` | Alias for PDF upload |
| `POST` | `/generate/{chat_id}` | Generate validated `mcq`, `short`, or `long` questions |
| `POST` | `/quizzes/{chat_id}/answer` | Record MCQ answer and update topic proficiency |
| `POST` | `/shorts_check/{chat_id}` | Grade `short` or `long` answer with partial-credit rubric |
| `POST` | `/chat/{chat_id}` | Hybrid-RAG chat with page citations and quiz nudges |

## 13. Known Limitations
- SQLite is single-node file storage; scaling to multiple independent container replicas requires a shared volume or migrating `utils/db.py` to PostgreSQL (e.g. Supabase Postgres).
- Retrieval evaluation benchmarks use a curated 8-page synthetic study corpus; larger multi-hundred-page textbooks may benefit from tuning `CHUNK_SIZE` and `RETRIEVAL_TOP_K`.
- Answer-grading tests mock the Groq LLM so CI stays deterministic without external API calls.

## 14. Future Improvements
- Server-Sent Events (SSE) streaming for chat responses.
- Optional PostgreSQL (`pgvector`) backend adapter for multi-replica horizontal scaling.
- Spaced-repetition scheduling across multiple PDFs per user.
