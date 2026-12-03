# QuizzAi — Security Architecture & Controls

## 1. Authentication (Supabase JWT Verification)
- **Frontend:** Users authenticate via Supabase Auth (`supabase.js`, `auth.js`, `index.html`) supporting Google OAuth and Email/Password sign-in/sign-up.
- **Transport:** `QuizzAi/index.html` attaches `Authorization: Bearer <access_token>` via `authFetch()` on every backend API request.
- **Backend Verification (`QuizzAi/Backend/utils/auth.py`):**
  - `get_current_user` uses FastAPI `HTTPBearer(auto_error=False)` and `verify_supabase_token()`.
  - Supports **asymmetric JWKS verification** (`ES256`, `RS256`, `EdDSA`) via `PyJWKClient` pointing at `SUPABASE_JWKS_URL` (`https://<project>.supabase.co/auth/v1/.well-known/jwks.json`) with key caching (`lifespan=3600`).
  - Optionally supports legacy symmetric `HS256` when `SUPABASE_JWT_SECRET` is explicitly configured.
  - Rejects `alg=none`, malformed tokens, expired tokens (`exp`), invalid issuer (`iss`), invalid audience (`aud`), or missing `sub` claims with **HTTP 401**.
  - The backend **never trusts** any client-supplied `user_id`; `user_id` is always derived from the verified JWT `sub` claim.

## 2. Authorization & IDOR Protection
- Every session, PDF, quiz, grading, and chat record is owned by `user_id`.
- `SessionManager.verify_ownership(chat_id, user_id)` checks session existence (`404 Not Found`) and owner equality (`403 Forbidden`).
- All SQLite read/update/delete queries include `WHERE chat_id = ? AND user_id = ?` (or `JOIN sessions s ... AND s.user_id = ?`) for defense in depth.

## 3. CORS & Environment Security
- `Config.get_cors_origins()` requires explicit comma-separated `CORS_ORIGINS` in production (`ENVIRONMENT=prod`) and raises a `RuntimeError` if `"*"` is configured in production.
- Secrets (`GROQ_API_KEY`, optional `SUPABASE_JWT_SECRET`) are kept exclusively in backend environment variables (`QuizzAi/Backend/.env`, excluded by `.gitignore` and `.dockerignore`).
- Only public Supabase client identifiers (`SUPABASE_URL` and publishable key) are present in `supabase.js`.

## 4. Prompt Injection & Error Handling Safeguards
- Retrieved PDF excerpts are wrapped in `<untrusted_pdf_excerpts>...</untrusted_pdf_excerpts>`, and system prompts instruct the LLM to treat document content strictly as passive reference data.
- `RedactingFormatter` (`QuizzAi/Backend/utils/logging_config.py`) scrubs `Bearer` tokens, `gsk_` keys, and JWT-like strings from logs.
- `500` error responses return generic safe error messages without exposing stack traces or credentials.
