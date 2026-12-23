"""FastAPI dependency providers (Depends()) for clean DI and testability."""

import hashlib
import hmac
from typing import Optional

from fastapi import Depends, Header, HTTPException, Request
from openai import OpenAI
from psycopg_pool import ConnectionPool

from query_api.config import Settings
from query_api.exceptions import RateLimitExceeded
from query_api.logging_utils import log_json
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


def get_client_hash(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> str:
    client_ip = extract_client_ip(
        request,
        behind_trusted_proxy=bool(settings.origin_verify_secret),
    )
    return hmac.new(
        settings.ip_hash_secret.encode("utf-8"),
        client_ip.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:32]


def _is_valid_admin(settings: Settings, x_admin_key: Optional[str]) -> bool:
    return bool(
        settings.admin_api_key
        and x_admin_key
        and hmac.compare_digest(x_admin_key.strip(), settings.admin_api_key)
    )


def require_admin(
    request: Request,
    x_admin_key: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_client_hash),
) -> None:
    if not settings.admin_api_key:
        raise HTTPException(
            status_code=503,
            detail="ADMIN_API_KEY is not configured on the server.",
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

    if not _is_valid_admin(settings, x_admin_key):
        failures = record_admin_auth_failure(pool, client_hash)
        log_json(
            "ERROR",
            "admin_auth_failed",
            path=request.url.path,
            client_hash=client_hash,
            failures_15m=failures,
        )
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key.")


def enforce_rag_rate_limit(
    request: Request,
    x_admin_key: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_client_hash),
) -> None:
    if x_admin_key:
        if _is_valid_admin(settings, x_admin_key):
            return
        log_json("ERROR", "invalid_admin_key_on_public_route", path=request.url.path, client_hash=client_hash)
    check_and_record_rate_limit(
        pool=pool,
        bucket="rag",
        client_hash=client_hash,
        hourly_limit=settings.rag_rate_limit_hourly,
        daily_limit=settings.rag_rate_limit_daily,
        global_daily_limit=settings.rag_global_daily_limit,
    )


def enforce_search_rate_limit(
    request: Request,
    x_admin_key: Optional[str] = Header(default=None),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_client_hash),
) -> None:
    if x_admin_key:
        if _is_valid_admin(settings, x_admin_key):
            return
        log_json("ERROR", "invalid_admin_key_on_public_route", path=request.url.path, client_hash=client_hash)
    check_and_record_rate_limit(
        pool=pool,
        bucket="search",
        client_hash=client_hash,
        hourly_limit=settings.search_rate_limit_hourly,
        global_daily_limit=settings.search_global_daily_limit,
    )
