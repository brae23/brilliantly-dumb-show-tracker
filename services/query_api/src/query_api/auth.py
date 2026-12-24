"""Neon Auth (Managed Better Auth) EdDSA/JWKS JWT verification."""

from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

from fastapi import HTTPException
import jwt
from jwt import PyJWKClient


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    email: Optional[str] = None


class NeonAuthVerifier:
    """Verifies short-lived Neon Auth JWTs against the branch JWKS endpoint.
    Keys are cached in memory per warm Lambda container (zero per-request network calls).
    """

    def __init__(self, base_url: str, jwks_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.jwks_url = jwks_url
        parsed = urlparse(self.base_url)
        self.expected_origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.netloc else ""
        self._jwk_client = PyJWKClient(
            jwks_url,
            cache_jwk_set=True,
            lifespan=3600,
        )

    def verify_token(self, token: str) -> AuthenticatedUser:
        try:
            signing_key = self._jwk_client.get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["EdDSA", "RS256", "ES256"],
                options={"verify_aud": False, "require": ["sub", "exp"]},
            )
        except Exception as exc:
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired session. Please sign in again.",
            ) from exc

        issuer = str(payload.get("iss") or "").rstrip("/")
        if self.expected_origin and issuer and not issuer.startswith(self.expected_origin):
            raise HTTPException(
                status_code=401,
                detail="Invalid token issuer.",
            )

        sub = str(payload.get("sub") or "").strip()
        if not sub:
            raise HTTPException(
                status_code=401,
                detail="Invalid token subject.",
            )

        email = payload.get("email")
        return AuthenticatedUser(
            user_id=sub,
            email=str(email) if isinstance(email, str) and email else None,
        )
