import os
import sys
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from tests.jwt_helpers import TEST_PUBLIC_KEY


@pytest.fixture()
def isolated_app(tmp_path, monkeypatch):
    db_file = tmp_path / "test_quizzai.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("SUPABASE_URL", "https://test.supabase.co")
    monkeypatch.setenv("SUPABASE_JWKS_URL", "https://test.supabase.co/auth/v1/.well-known/jwks.json")
    monkeypatch.setenv("SUPABASE_JWT_ISSUER", "https://test.supabase.co/auth/v1")
    monkeypatch.setenv("SUPABASE_JWT_AUDIENCE", "authenticated")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_mock_key")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "char_ngram")

    from config import Config

    Config.AUTH_REQUIRED = True
    Config.SUPABASE_URL = "https://test.supabase.co"
    Config.SUPABASE_JWKS_URL = "https://test.supabase.co/auth/v1/.well-known/jwks.json"
    Config.SUPABASE_JWT_ISSUER = "https://test.supabase.co/auth/v1"
    Config.SUPABASE_JWT_AUDIENCE = "authenticated"
    Config.GROQ_API_KEY = "gsk_test_mock_key"
    Config.EMBEDDING_PROVIDER = "char_ngram"
    Config.MAX_PDF_SIZE = 10 * 1024 * 1024
    Config.LLM_MAX_RETRIES = 2

    from utils import db

    db.init_db()

    fake_signing_key = MagicMock()
    fake_signing_key.key = TEST_PUBLIC_KEY
    fake_jwk_client = MagicMock()
    fake_jwk_client.get_signing_key_from_jwt.return_value = fake_signing_key

    import main

    with patch("utils.auth._get_jwks_client", return_value=fake_jwk_client):
        yield TestClient(main.app)
