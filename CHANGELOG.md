# Changelog

## [0.4.0] — 2026-12-03 (Production-Readiness Refactor)
### Security (P0)
- Added cryptographic Supabase JWT verification (`ES256`/`RS256` JWKS and optional `HS256`) via `QuizzAi/Backend/utils/auth.py`.
- Enforced strict session ownership (`401`/`403`/`404`) and SQL-level `user_id` isolation across all endpoints.
- Restricted production CORS (`CORS_ORIGINS` required, wildcard `*` rejected when `ENVIRONMENT=prod`).
- Added structured log redaction (`utils/logging_config.py`) and safe HTTP error responses.

### RAG, AI & Adaptive Learning (P1)
- Replaced lexical-only retrieval with configurable Hybrid RAG (`utils/rag.py`) combining BM25, dense semantic embeddings, persistent SQLite `embedding_cache`, and phrase reranking with page/chunk citations.
- Added Pydantic validation, question deduplication, difficulty levels (`Easy`/`Medium`/`Hard`), prompt-injection delimiters, request timeouts, and exponential-backoff retries (`utils/llm_chain.py`).
- Added structured partial-credit evaluation (`correct`, `mostly_correct`, `partial`, `not_correct`, `missing_concepts`, `incorrect_concepts`, `suggested_improvements`).
- Replaced binary weakness erasure with persistent weighted `topic_proficiency` tracking (`Easy`/`Medium`/`Hard` adaptation).

### Database, PDF & Testing (P2–P3)
- Migrated SQLite storage (`utils/db.py`) from JSON blobs to normalized tables with foreign keys, indexes, WAL mode, and atomic transactions (removing process-local RAM cache dependency).
- Upgraded `utils/pdf_parser.py` to page-level extraction with boilerplate line removal, corrupted-PDF handling, and optional `rapidocr-onnxruntime` OCR fallback.
- Added 14-test `pytest` suite (`QuizzAi/Backend/tests/`) and RAG benchmark (`eval_rag.py` + `EVALUATION.md`).
- Updated `README.md`, `AUDIT.md`, `ARCHITECTURE.md`, `SECURITY.md`, `EVALUATION.md`, and `.env.example`.
