import logging
import os
import re
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("quizzai.config")


class Config:
    ENVIRONMENT = os.getenv("ENVIRONMENT", "dev").strip().lower()
    APP_NAME = os.getenv("APP_NAME", "QuizzAI")
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", os.getenv("WEBSITES_PORT", 8080)))

    # Groq LLM Settings
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", 45.0))
    LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", 3))

    # Supabase JWT Authentication
    SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    SUPABASE_JWKS_URL = os.getenv(
        "SUPABASE_JWKS_URL",
        f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json" if SUPABASE_URL else "",
    ).strip()
    SUPABASE_JWT_ISSUER = os.getenv(
        "SUPABASE_JWT_ISSUER",
        f"{SUPABASE_URL}/auth/v1" if SUPABASE_URL else "",
    ).strip()
    SUPABASE_JWT_AUDIENCE = os.getenv("SUPABASE_JWT_AUDIENCE", "authenticated").strip()
    SUPABASE_JWT_SECRET = os.getenv("SUPABASE_JWT_SECRET", "").strip()
    AUTH_REQUIRED = os.getenv("AUTH_REQUIRED", "true").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    # CORS Origins (explicit origins required in production)
    CORS_ORIGINS_RAW = os.getenv("CORS_ORIGINS", "").strip()

    # PDF & OCR Settings
    MAX_PDF_SIZE = int(os.getenv("MAX_PDF_SIZE", 10 * 1024 * 1024))  # 10MB default
    ENABLE_OCR_FALLBACK = os.getenv("ENABLE_OCR_FALLBACK", "true").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    # Hybrid RAG Settings
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
    RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", 4))
    HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", 0.55))  # Weight for dense semantic score
    EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
    MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", 24000))

    # Answer Evaluation Partial-Credit Rubric Thresholds
    RUBRIC_CORRECT_MIN = int(os.getenv("RUBRIC_CORRECT_MIN", 90))
    RUBRIC_MOSTLY_CORRECT_MIN = int(os.getenv("RUBRIC_MOSTLY_CORRECT_MIN", 70))
    RUBRIC_PARTIAL_MIN = int(os.getenv("RUBRIC_PARTIAL_MIN", 30))

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()

    @classmethod
    def is_dev(cls) -> bool:
        return cls.ENVIRONMENT in ("dev", "development", "local", "test")

    @classmethod
    def is_prod(cls) -> bool:
        return cls.ENVIRONMENT in ("prod", "production")

    @classmethod
    def get_cors_origins(cls) -> list[str]:
        if cls.CORS_ORIGINS_RAW:
            origins = [o.strip().rstrip("/") for o in cls.CORS_ORIGINS_RAW.split(",") if o.strip()]
            if cls.is_prod() and "*" in origins:
                raise RuntimeError(
                    "Wildcard '*' is forbidden in CORS_ORIGINS when ENVIRONMENT=prod. "
                    "Configure explicit trusted frontend origins."
                )
            return origins

        if cls.is_prod():
            # Safe fail-closed production fallback if CORS_ORIGINS was omitted
            return []

        return [
            "http://127.0.0.1:5500",
            "http://localhost:5500",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://localhost:3000",
        ]

    @classmethod
    def validate(cls, strict: bool = False):
        errors = []
        if not cls.GROQ_API_KEY:
            errors.append("GROQ_API_KEY is not set.")
        if cls.AUTH_REQUIRED and not (cls.SUPABASE_JWKS_URL or cls.SUPABASE_JWT_SECRET):
            errors.append("SUPABASE_URL (or SUPABASE_JWT_SECRET) is required when AUTH_REQUIRED=true.")
        if cls.is_prod() and not cls.CORS_ORIGINS_RAW:
            errors.append("CORS_ORIGINS must be explicitly set in production.")
        if not (0.0 <= cls.HYBRID_ALPHA <= 1.0):
            errors.append("HYBRID_ALPHA must be between 0.0 and 1.0.")

        # Validate CORS list in prod early
        try:
            origins = cls.get_cors_origins()
        except RuntimeError as ex:
            errors.append(str(ex))
            origins = []

        masked_groq = (
            f"{cls.GROQ_API_KEY[:4]}...{cls.GROQ_API_KEY[-4:]}"
            if len(cls.GROQ_API_KEY) >= 8
            else ("SET" if cls.GROQ_API_KEY else "MISSING")
        )
        logger.info(
            "QuizzAI config loaded env=%s host=%s port=%s model=%s auth_required=%s "
            "embedding_provider=%s cors_count=%d groq_key=%s",
            cls.ENVIRONMENT,
            cls.HOST,
            cls.PORT,
            cls.GROQ_MODEL,
            cls.AUTH_REQUIRED,
            cls.EMBEDDING_PROVIDER,
            len(origins),
            re.sub(r"\s+", "", masked_groq),
        )

        if errors:
            for err in errors:
                logger.warning("Config validation issue: %s", err)
            if strict:
                raise RuntimeError("Invalid configuration: " + " | ".join(errors))
        return errors
