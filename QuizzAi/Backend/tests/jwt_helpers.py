from datetime import datetime, timedelta, timezone

from cryptography.hazmat.primitives.asymmetric import ec
import jwt

TEST_PRIVATE_KEY = ec.generate_private_key(ec.SECP256R1())
TEST_PUBLIC_KEY = TEST_PRIVATE_KEY.public_key()


def make_jwt(
    sub: str = "user-a-uuid",
    email: str = "usera@example.com",
    exp_delta_seconds: int = 3600,
    aud: str = "authenticated",
    iss: str = "https://test.supabase.co/auth/v1",
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": sub,
        "email": email,
        "role": "authenticated",
        "aud": aud,
        "iss": iss,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=exp_delta_seconds)).timestamp()),
    }
    return jwt.encode(
        payload,
        TEST_PRIVATE_KEY,
        algorithm="ES256",
        headers={"kid": "test-kid"},
    )
