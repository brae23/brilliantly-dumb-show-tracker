"""FastAPI dependency providers (Depends()) for clean DI and testability."""

import hashlib
import hmac
from typing import Optional

from fastapi import Depends, Header, HTTPException, Request
from openai import OpenAI
from psycopg_pool import ConnectionPool

from query_api.auth import AuthenticatedUser, NeonAuthVerifier
from query_api.config import Settings
from query_api.exceptions import RateLimitExceeded
from query_api.logging_utils import log_json
from query_api.repositories.auth_repo import get_user_ban_status, is_user_admin
from query_api.repositories.rate_limit_repo import (
    check_admin_auth_lockout,
    check_and_record_rate_limit,
    record_admin_auth_failure,
)


def extract_client_ip(request: Request, behind_trusted_proxy: bool) -> str:
    """Derive a non-spoofable client IP.
    When behind a verified edge proxy (Cloudflare Pages / CloudFront, enforced via
    X-Origin-Verify), trust CF-Connecting-IP or CloudFront-Viewer-Address.
    Otherwise fall back to request.client.host so client-supplied headers cannot be spoofed."""
    if behind_trusted_proxy:
        cf_ip = request.headers.get("cf-connecting-ip", "").strip()
        if cf_ip:
            return cf_ip
        cf_addr = request.headers.get("cloudfront-viewer-address", "").strip()
        if cf_addr:
            if cf_addr.startswith("["):
                return cf_addr.split("]", 1)[0].lstrip("[")
            return cf_addr.rsplit(":", 1)[0]
    return request.client.host if request.client else "unknown"


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_pool(request: Request) -> ConnectionPool:
    return request.app.state.pool


def get_openai_client(request: Request) -> OpenAI:
    client = request.app.state.openai
    if client is None:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not configured on the server.",
        )
    return client


def _hmac_key(secret: str, value: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        value.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:32]


def get_client_hash(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> str:
    client_ip = extract_client_ip(
        request,
        behind_trusted_proxy=bool(settings.origin_verify_secret),
    )
    return _hmac_key(settings.ip_hash_secret, client_ip)


def require_user(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> Optional[AuthenticatedUser]:
    """Enforce Neon Auth JWT authentication when REQUIRE_AUTH is enabled.
    Returns AuthenticatedUser (or None when auth is disabled in local dev)."""
    if not settings.require_auth:
        return None

    verifier: Optional[NeonAuthVerifier] = getattr(request.app.state, "auth_verifier", None)
    if verifier is None:
        raise HTTPException(
            status_code=503,
            detail="Authentication is enabled but NEON_AUTH_BASE_URL is not configured.",
        )

    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail="Sign in with Google or GitHub to search the archive.",
        )

    token = authorization[7:].strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Sign in with Google or GitHub to search the archive.",
        )
    return verifier.verify_token(token)


def get_rate_limit_subject(
    user: Optional[AuthenticatedUser] = Depends(require_user),
    settings: Settings = Depends(get_settings),
    client_hash: str = Depends(get_client_hash),
) -> str:
    """Rate-limit by authenticated user ID when signed in, falling back to IP hash."""
    if user is not None:
        return _hmac_key(settings.ip_hash_secret, f"user:{user.user_id}")
    return client_hash


def get_is_admin(
    user: Optional[AuthenticatedUser] = Depends(require_user),
    pool: ConnectionPool = Depends(get_pool),
) -> bool:
    """Return True iff the authenticated user has role='admin' in neon_auth."user"."""
    if user is None:
        return False
    return is_user_admin(pool, user.user_id)


def require_admin(
    request: Request,
    user: Optional[AuthenticatedUser] = Depends(require_user),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_client_hash),
) -> AuthenticatedUser:
    """Restrict /admin/* endpoints to verified Neon Auth users with role='admin' in Postgres."""
    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Admin access requires signing in with an authorized account.",
        )

    try:
        check_admin_auth_lockout(
            pool,
            client_hash,
            max_failures_15m=settings.admin_auth_max_failures_15m,
        )
    except RateLimitExceeded:
        log_json("ERROR", "admin_auth_locked_out", path=request.url.path, client_hash=client_hash)
        raise

    if not is_user_admin(pool, user.user_id):
        failures = record_admin_auth_failure(pool, client_hash)
        log_json(
            "ERROR",
            "admin_access_denied",
            path=request.url.path,
            user_id=user.user_id,
            client_hash=client_hash,
            failures_15m=failures,
        )
        raise HTTPException(status_code=403, detail="Admin access required.")
    return user


def get_ban_status(
    user: Optional[AuthenticatedUser] = Depends(require_user),
    pool: ConnectionPool = Depends(get_pool),
) -> tuple[bool, Optional[str]]:
    """Return (is_banned, ban_reason) for the authenticated user."""
    if user is None:
        return False, None
    return get_user_ban_status(pool, user.user_id)


def require_not_banned(
    ban_status: tuple[bool, Optional[str]] = Depends(get_ban_status),
) -> None:
    """Block banned users with 403 Forbidden and their custom suspension message."""
    is_banned, ban_reason = ban_status
    if is_banned:
        msg = (
            f"Your account has been suspended: {ban_reason}"
            if ban_reason
            else "Your account has been suspended by an administrator."
        )
        raise HTTPException(status_code=403, detail=msg)


def enforce_rag_rate_limit(
    _: None = Depends(require_not_banned),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    subject_hash: str = Depends(get_rate_limit_subject),
) -> None:
    check_and_record_rate_limit(
        pool=pool,
        bucket="rag",
        client_hash=subject_hash,
        hourly_limit=settings.rag_rate_limit_hourly,
        daily_limit=settings.rag_rate_limit_daily,
        global_daily_limit=settings.rag_global_daily_limit,
    )


def enforce_search_rate_limit(
    _: None = Depends(require_not_banned),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    subject_hash: str = Depends(get_rate_limit_subject),
) -> None:
    check_and_record_rate_limit(
        pool=pool,
        bucket="search",
        client_hash=subject_hash,
        hourly_limit=settings.search_rate_limit_hourly,
        global_daily_limit=settings.search_global_daily_limit,
    )
