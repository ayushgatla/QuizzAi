from dataclasses import dataclass
import logging
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from jwt import PyJWKClient

from config import Config

logger = logging.getLogger("quizzai.auth")

_bearer_scheme = HTTPBearer(auto_error=False)
_jwks_clients: Dict[str, PyJWKClient] = {}


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    email: Optional[str] = None
    role: Optional[str] = None
    claims: Optional[Dict[str, Any]] = None


def _get_jwks_client(jwks_url: str) -> PyJWKClient:
    if jwks_url not in _jwks_clients:
        _jwks_clients[jwks_url] = PyJWKClient(
            jwks_url,
            cache_keys=True,
            lifespan=3600,
            timeout=10,
        )
    return _jwks_clients[jwks_url]


def verify_supabase_token(token: str) -> AuthenticatedUser:
    """
    Cryptographically verifies a Supabase JWT access token.

    Supports:
    - Asymmetric JWKS verification (ES256 / RS256) via SUPABASE_JWKS_URL
    - Legacy symmetric verification (HS256) via SUPABASE_JWT_SECRET when configured
    """
    if not token or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        unverified_header = jwt.get_unverified_header(token)
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    alg = str(unverified_header.get("alg", "")).upper()
    if not alg or alg == "NONE":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unsupported token signing algorithm.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    decode_options = {
        "require": ["exp", "sub"],
        "verify_exp": True,
        "verify_nbf": True,
        "verify_aud": bool(Config.SUPABASE_JWT_AUDIENCE),
        "verify_iss": bool(Config.SUPABASE_JWT_ISSUER),
    }

    try:
        if alg in ("ES256", "RS256", "EdDSA") and Config.SUPABASE_JWKS_URL:
            jwk_client = _get_jwks_client(Config.SUPABASE_JWKS_URL)
            signing_key = jwk_client.get_signing_key_from_jwt(token).key
            payload = jwt.decode(
                token,
                signing_key,
                algorithms=[alg],
                audience=Config.SUPABASE_JWT_AUDIENCE or None,
                issuer=Config.SUPABASE_JWT_ISSUER or None,
                leeway=10,
                options=decode_options,
            )
        elif alg == "HS256" and Config.SUPABASE_JWT_SECRET:
            payload = jwt.decode(
                token,
                Config.SUPABASE_JWT_SECRET,
                algorithms=["HS256"],
                audience=Config.SUPABASE_JWT_AUDIENCE or None,
                issuer=Config.SUPABASE_JWT_ISSUER or None,
                leeway=10,
                options=decode_options,
            )
        else:
            logger.warning("JWT verification rejected unsupported alg=%s", alg)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token signing algorithm is not accepted by server configuration.",
                headers={"WWW-Authenticate": "Bearer"},
            )
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError as ex:
        logger.info("JWT validation failed: %s", type(ex).__name__)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except HTTPException:
        raise
    except Exception as ex:
        logger.error("Unexpected auth verification error: %s", type(ex).__name__)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication verification unavailable.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    sub = str(payload.get("sub") or "").strip()
    if not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token missing subject claim.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return AuthenticatedUser(
        user_id=sub,
        email=payload.get("email"),
        role=payload.get("role"),
        claims=payload,
    )


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> AuthenticatedUser:
    if not Config.AUTH_REQUIRED:
        # Only allowed when AUTH_REQUIRED is explicitly disabled for offline local dev
        if credentials and credentials.credentials:
            return verify_supabase_token(credentials.credentials)
        return AuthenticatedUser(user_id="local-dev-user", email=None, role="authenticated")

    if not credentials or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authorization Bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return verify_supabase_token(credentials.credentials)
