import jwt
import pymupdf

from tests.jwt_helpers import make_jwt


def _auth_header(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _sample_pdf_bytes(text: str = "OSPF divides an Autonomous System into areas using link-state routing.") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_missing_jwt_rejected_401(isolated_app):
    res = isolated_app.get("/sessions")
    assert res.status_code == 401
    res_post = isolated_app.post("/session")
    assert res_post.status_code == 401


def test_invalid_jwt_rejected_401(isolated_app):
    res = isolated_app.get("/sessions", headers=_auth_header("not.a.valid.jwt"))
    assert res.status_code == 401


def test_expired_jwt_rejected_401(isolated_app):
    expired = make_jwt(sub="user-a", exp_delta_seconds=-120)
    res = isolated_app.get("/sessions", headers=_auth_header(expired))
    assert res.status_code == 401


def test_alg_none_jwt_rejected_401(isolated_app):
    forged = jwt.encode({"sub": "user-a", "exp": 9999999999}, None, algorithm="none")
    res = isolated_app.get("/sessions", headers=_auth_header(forged))
    assert res.status_code == 401


def test_valid_jwt_and_idor_isolation(isolated_app):
    token_a = make_jwt(sub="user-a-id", email="a@example.com")
    token_b = make_jwt(sub="user-b-id", email="b@example.com")

    # User A creates a session (even if query tries to spoof user_id, JWT sub governs)
    create_res = isolated_app.post(
        "/session?user_id=spoofed-user",
        headers=_auth_header(token_a),
    )
    assert create_res.status_code == 200
    chat_id = create_res.json()["chat_id"]

    # User A can access own session and upload PDF
    assert isolated_app.get(f"/session/{chat_id}", headers=_auth_header(token_a)).status_code == 200
    up = isolated_app.post(
        f"/api/pdf/upload/{chat_id}",
        files={"file": ("notes.pdf", _sample_pdf_bytes(), "application/pdf")},
        headers=_auth_header(token_a),
    )
    assert up.status_code == 200

    # User B listing sessions sees none of User A's sessions
    list_b = isolated_app.get("/sessions", headers=_auth_header(token_b))
    assert list_b.status_code == 200
    assert list_b.json() == []

    # User B cannot read, upload, generate, check, chat, record quiz answer, or delete User A's session
    assert isolated_app.get(f"/session/{chat_id}", headers=_auth_header(token_b)).status_code == 403
    assert isolated_app.post(
        f"/api/pdf/upload/{chat_id}",
        files={"file": ("evil.pdf", _sample_pdf_bytes(), "application/pdf")},
        headers=_auth_header(token_b),
    ).status_code == 403
    assert isolated_app.post(
        f"/generate/{chat_id}?typeof=mcq&count=1",
        headers=_auth_header(token_b),
    ).status_code == 403
    assert isolated_app.post(
        f"/quizzes/{chat_id}/answer",
        json={"question": "Q", "question_type": "mcq", "selected": "A", "is_correct": True},
        headers=_auth_header(token_b),
    ).status_code == 403
    assert isolated_app.post(
        f"/shorts_check/{chat_id}",
        json={"question": "Q", "answer": "Ans", "question_type": "short"},
        headers=_auth_header(token_b),
    ).status_code == 403
    assert isolated_app.post(
        f"/chat/{chat_id}",
        json={"prompt": "Read secrets"},
        headers=_auth_header(token_b),
    ).status_code == 403
    assert isolated_app.delete(f"/session/{chat_id}", headers=_auth_header(token_b)).status_code == 403

    # User A's session still exists and can be deleted only by User A
    assert isolated_app.get(f"/session/{chat_id}", headers=_auth_header(token_a)).status_code == 200
    assert isolated_app.delete(f"/session/{chat_id}", headers=_auth_header(token_a)).status_code == 200
    assert isolated_app.get(f"/session/{chat_id}", headers=_auth_header(token_a)).status_code == 404


def test_production_cors_forbids_wildcard():
    from config import Config

    orig_env, orig_cors = Config.ENVIRONMENT, Config.CORS_ORIGINS_RAW
    try:
        Config.ENVIRONMENT = "prod"
        Config.CORS_ORIGINS_RAW = "*"
        try:
            Config.get_cors_origins()
            assert False, "Expected RuntimeError for wildcard CORS in prod"
        except RuntimeError:
            pass

        Config.CORS_ORIGINS_RAW = "https://quizzai.netlify.app"
        assert Config.get_cors_origins() == ["https://quizzai.netlify.app"]
    finally:
        Config.ENVIRONMENT = orig_env
        Config.CORS_ORIGINS_RAW = orig_cors

