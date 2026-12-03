# QuizzAi — System Architecture

## Overview
QuizzAi is a split frontend/backend AI study workspace designed around active recall, adaptive topic proficiency, and hybrid retrieval over uploaded PDFs.

```
┌───────────────────────────┐         HTTPS + Bearer JWT         ┌──────────────────────────────────┐
│  Static Frontend          │ ─────────────────────────────────▶ │  FastAPI Backend                 │
│  (index.html, auth.js,    │                                    │  (QuizzAi/Backend/main.py)       │
│   QuizzAi/index.html)     │ ◀───────────────────────────────── │  - JWT Auth (utils/auth.py)      │
│  - Supabase Auth JS       │         JSON + Source Pages        │  - PDF + OCR (utils/pdf_parser)  │
│  - Marked + DOMPurify     │                                    │  - Hybrid RAG (utils/rag.py)     │
└─────────────┬─────────────┘                                    │  - LangChain + Groq (llm_chain)  │
              │ OAuth / Email Auth                               └───────────┬──────────────────────┘
              ▼                                                              │
┌───────────────────────────┐                                    ┌───────────▼──────────────────────┐
│  Supabase Auth            │                                    │  SQLite (WAL + FK Transactions)  │
│  (JWKS ES256 / JWT)       │                                    │  - sessions, document_chunks     │
└───────────────────────────┘                                    │  - embedding_cache, messages     │
                                                                 │  - questions, topic_proficiency  │
                                                                 └──────────────────────────────────┘
```

## Key Subsystems

1. **Authentication & Ownership (`utils/auth.py`, `utils/sessions.py`):**
   - Stateless JWT validation on every protected route; ownership enforced at both service and SQL query levels.
2. **PDF Ingestion (`utils/pdf_parser.py`):**
   - Page-by-page extraction via `pymupdf`, multi-page repeated header/footer filtering, corrupted/encrypted/empty validation, and optional `rapidocr-onnxruntime` fallback for scanned PDFs.
3. **Hybrid RAG (`utils/rag.py`):**
   - Overlapping page-aware chunking (`doc_id`, `chunk_id`, `page_number`), SQLite-backed `embedding_cache`, BM25 lexical scoring + dense semantic cosine similarity (`SentenceTransformer` or `char_ngram` fallback), min-max normalization, weighted ranking (`HYBRID_ALPHA`), and bigram phrase reranking.
4. **AI Generation & Evaluation (`utils/llm_chain.py`):**
   - LangChain `ChatPromptTemplate` + `ChatGroq` with timeout, exponential backoff retry, Pydantic schema validation, question deduplication, prompt-injection delimiters, and structured partial-credit rubric grading.
5. **Adaptive Proficiency (`utils/db.py`, `utils/sessions.py`):**
   - Normalized `topic_proficiency` table tracking attempts, correct/partial/incorrect counts, weighted recent scores, proficiency (`0.0–1.0`), and adaptive difficulty (`Easy`/`Medium`/`Hard`).
6. **Multi-Worker Persistence (`utils/db.py`):**
   - WAL-mode SQLite with `PRAGMA foreign_keys=ON`, `busy_timeout=5000`, and transactional updates with zero reliance on process-local RAM caches.
