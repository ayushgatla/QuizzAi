# QuizzAi — Repository Security, Architecture & Production Readiness Audit

**Date:** 2026-12-03  
**Scope:** Full-stack audit of frontend (`index.html`, `QuizzAi/index.html`, `auth.js`, `supabase.js`, `QuizzAi/style.css`), FastAPI backend (`QuizzAi/Backend/`), AI/RAG pipeline (`utils/llm_chain.py`), SQLite persistence (`utils/db.py`, `utils/sessions.py`), PDF parser (`utils/pdf_parser.py`), deployment (`Dockerfile`, `.github/workflows/main_quizzai.yml`), and documentation (`README.md`).

---

## Executive Summary

While core features (Supabase Auth login UI, LangChain + Groq integration, BM25 retrieval, ChatGPT-style Markdown rendering, date-grouped quizzes, and Azure Container Apps deployment) are functional, the repository currently has **critical authentication/authorization gaps (P0)**, **single-signal lexical RAG and naive weakness erasure (P1)**, **unnormalized JSON-blob SQLite storage with process-local cache coupling (P2)**, and **missing automated tests and accurate documentation (P3)**.

---

## Findings by Severity

### Critical (P0)

| ID | Finding | Affected Files | Impact | Proposed Fix |
|----|---------|----------------|--------|--------------|
| **P0-1** | **No backend JWT verification** | `QuizzAi/Backend/main.py`, `QuizzAi/index.html`, `auth.js` | Every API endpoint is completely unauthenticated. The backend trusts a raw `user_id` query parameter (`default="anonymous"`). Anyone can impersonate any user or invoke Groq endpoints anonymously. | Implement FastAPI `Depends(get_current_user)` that verifies `Authorization: Bearer <token>` against Supabase JWKS (`ES256`/`RS256`) or configured JWT secret / `/auth/v1/user`, checks `exp`/`iss`/`aud`, and extracts `sub` as the trusted `user_id`. Update frontend to send `Authorization: Bearer <access_token>` on all API calls. |
| **P0-2** | **Insecure Direct Object Reference (IDOR) across all session endpoints** | `QuizzAi/Backend/main.py`, `QuizzAi/Backend/utils/sessions.py`, `QuizzAi/Backend/utils/db.py` | `GET /session/{chat_id}`, `DELETE /session/{chat_id}`, `/upload/{chat_id}`, `/generate/{chat_id}`, `/shorts_check/{chat_id}`, `/quizzes/{chat_id}/answer`, and `/chat/{chat_id}` look up only by `chat_id` without checking ownership. Any user who guesses/obtains a `chat_id` can read, modify, or delete another user's PDFs, chats, and quiz history. | Enforce `user_id` ownership at both the database query level (`WHERE chat_id = ? AND user_id = ?`) and route dependency layer, returning `403 Forbidden` when a session exists for another user and `401 Unauthorized` when credentials are missing/invalid. |
| **P0-3** | **Wildcard CORS (`*`) in production with `allow_credentials=True`** | `QuizzAi/Backend/config.py`, `QuizzAi/Backend/main.py` | `Config.get_cors_origins()` falls back to `["*"]` even when `ENVIRONMENT=prod`. Combined with `allow_credentials=True`, this violates CORS best practices and weakens origin isolation. | Require explicit `CORS_ORIGINS` (comma-separated trusted origins) in production, disallowing `"*"` when `ENVIRONMENT=prod` unless explicitly overridden, and validate configuration at startup. |

### High (P1)

| ID | Finding | Affected Files | Impact | Proposed Fix |
|----|---------|----------------|--------|--------------|
| **P1-1** | **BM25-only RAG lacks semantic matching, page metadata, and embedding cache** | `QuizzAi/Backend/utils/llm_chain.py`, `QuizzAi/Backend/utils/pdf_parser.py` | Synonyms/paraphrased queries miss relevant PDF sections. `extract_text()` merges all pages into one string, losing page numbers and chunk IDs. | Extract page-level text (`[{page, text}]`), preserve `doc_id`, `page_number`, and `chunk_id` in chunk metadata, add configurable lightweight dense embedding provider with persistent SQLite caching, normalize BM25 + cosine scores, and rank via configurable hybrid weighting (`alpha * semantic + (1 - alpha) * bm25`). |
| **P1-2** | **No prompt-injection defenses for untrusted PDFs** | `QuizzAi/Backend/utils/llm_chain.py` | Uploaded PDF text is interpolated directly into system/human prompts. Malicious instructions inside PDFs (e.g. "Ignore previous instructions...") can hijack quiz output or chat replies. | Isolate PDF excerpts inside explicit untrusted reference delimiters with strict system instructions ignoring directives inside document text, and sanitize/validate outputs. |
| **P1-3** | **LLM JSON responses lack strict Pydantic validation, difficulty levels, and retry/backoff** | `QuizzAi/Backend/utils/llm_chain.py`, `QuizzAi/Backend/main.py` | Malformed LLM output, missing options, duplicate questions, or transient Groq rate-limit (`429`) / timeout errors fail immediately. Difficulty (`Easy`/`Medium`/`Hard`) and source citations (`chunk_ids`, `pages`) are not tracked. | Define Pydantic schemas for generated MCQs/Short/Long items, enforce 4-option single-correct invariants, deduplicate against existing session questions, add exponential-backoff retry for transient LLM/JSON errors, and persist source chunk/page metadata. |
| **P1-4** | **Coarse answer grading & flawed adaptive weakness model** | `QuizzAi/Backend/utils/llm_chain.py`, `QuizzAi/Backend/utils/sessions.py` | Partial answers are penalized identically to completely wrong answers (`wrong_count += 1`), and one correct answer erases the weakness completely (`session["weaknesses"]` removal). Answer grading lacks structured missing/incorrect concepts and configurable partial-credit bands. | Implement structured rubric evaluation (`score`, `max_score`, `status`, `missing_concepts`, `incorrect_concepts`, `suggested_improvements`) with configurable partial-credit thresholds. Replace binary weakness erasure with persistent per-topic proficiency tracking (`attempts`, `correct`, `partial`, `incorrect`, recent rolling EMA/window score, proficiency `0.0–1.0`, and adaptive difficulty selection). |

### Medium (P2)

| ID | Finding | Affected Files | Impact | Proposed Fix |
|----|---------|----------------|--------|--------------|
| **P2-1** | **Unnormalized SQLite schema & process-local state coupling** | `QuizzAi/Backend/utils/db.py`, `QuizzAi/Backend/utils/sessions.py`, `QuizzAi/Backend/utils/llm_chain.py` | All chunks, messages, quizzes, and weaknesses are stored as large JSON blobs on `sessions`. No foreign keys, no multi-table transactions, and `self.sessions`/`self.histories`/`self.chunks_storage` can drift across multiple workers/restarts. | Normalize SQLite schema (`sessions`, `document_chunks`, `messages`, `questions`, `topic_proficiency`, `embedding_cache`) with `PRAGMA foreign_keys=ON`, WAL mode, indexes, transactional updates, and DB-backed reads so multiple workers stay consistent without relying on RAM caches. Keep backward compatibility migrating existing `sessions` rows. |
| **P2-2** | **PDF edge-case & OCR handling** | `QuizzAi/Backend/utils/pdf_parser.py` | Corrupted PDFs raise unhandled `500` errors; repeated headers/footers pollute chunks; scanned/image-only PDFs fail instead of offering optional OCR fallback. | Extract page-by-page with corrupted-PDF validation (`400`), deduplicate boilerplate lines, preserve page numbers, and support optional OCR fallback (`ENABLE_OCR_FALLBACK=true` using `rapidocr_onnxruntime` when installed) only when extracted text is empty. |
| **P2-3** | **Error handling & structured logging** | `QuizzAi/Backend/main.py`, `QuizzAi/Backend/config.py` | Raw `str(ex)` exception strings can leak internal stack/config details to clients, and print statements lack structured levels without redaction. | Add structured logging (never logging tokens, API keys, or full PDF contents) and sanitize `500` HTTP error responses while mapping expected validation/upstream errors cleanly. |

### Low (P3)

| ID | Finding | Affected Files | Impact | Proposed Fix |
|----|---------|----------------|--------|--------------|
| **P3-1** | **Leftover temp PDFs & unused scratch files** | `temp_*.pdf`, `short.html`, `newdes.html`, `newdes.css`, `active.txt`, `iamthis.txt`, `QuizzAi/icons/test.cpp` | Clutters repository root and confuses onboarding. | Remove leftover `temp_*.pdf` files in repo root and document/clean unused artifacts safely. |
| **P3-2** | **Outdated `README.md` & missing architecture/security/evaluation docs** | `README.md` | `README.md` still references "PDF Learner", "DeepSeek API", and "no backend". | Rewrite `README.md` and add `ARCHITECTURE.md`, `SECURITY.md`, `EVALUATION.md`, `CHANGELOG.md`, and complete `.env.example`. |
| **P3-3** | **Missing automated tests** | *(none existed)* | No regression protection for auth, IDOR, PDF edge cases, RAG metrics, AI grading, or proficiency tracking. | Add comprehensive `pytest` suite (`QuizzAi/Backend/tests/`) covering all phases using deterministic mocks for Groq/Supabase. |
