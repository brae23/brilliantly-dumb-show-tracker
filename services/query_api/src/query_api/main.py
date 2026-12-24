"""FastAPI application factory for The Brilliantly Dumb Show RAG Query API."""

from contextlib import asynccontextmanager
import hmac
import os
import time
import traceback
from typing import Optional
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import OpenAI
import uvicorn

from query_api.auth import NeonAuthVerifier
from query_api.config import Settings, get_cors_origins, load_settings
from query_api.db import create_pool
from query_api.exceptions import register_exception_handlers
from query_api.logging_utils import log_json
from query_api.routers import admin, catalog, corrections, rag, system


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = getattr(app.state, "injected_settings", None) or load_settings()
    app.state.settings = settings
    app.state.pool = create_pool(settings.database_url)
    app.state.openai = (
        OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None
    )
    app.state.auth_verifier = (
        NeonAuthVerifier(settings.neon_auth_base_url, settings.neon_auth_jwks_url)
        if settings.neon_auth_base_url and settings.neon_auth_jwks_url
        else None
    )
    try:
        yield
    finally:
        app.state.pool.close()


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    env_name = (
        settings.environment
        if settings is not None
        else os.getenv("ENVIRONMENT", "dev").strip().lower()
    )
    is_prod = env_name == "prod"

    app = FastAPI(
        title="The Brilliantly Dumb Show — RAG Query API",
        version="0.1.0",
        description="Semantic search and grounded RAG Q&A over podcast transcripts in Neon pgvector.",
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )
    if settings is not None:
        app.state.injected_settings = settings
        app.state.settings = settings

    cors_origins = settings.cors_origins if settings is not None else get_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
            allow_headers=["Content-Type", "Accept", "Authorization"],
        )

    @app.middleware("http")
    async def origin_verification_middleware(request: Request, call_next):
        active_settings: Optional[Settings] = getattr(request.app.state, "settings", None)
        expected = active_settings.origin_verify_secret if active_settings else ""
        if expected:
            is_local_health = (
                request.url.path == "/health"
                and request.client is not None
                and request.client.host in ("127.0.0.1", "::1")
            )
            if not is_local_health:
                supplied = request.headers.get("x-origin-verify", "").strip()
                if not supplied or not hmac.compare_digest(supplied, expected):
                    log_json(
                        "ERROR",
                        "origin_verify_rejected",
                        path=request.url.path,
                        client_host=request.client.host if request.client else "unknown",
                    )
                    return JSONResponse(status_code=403, content={"detail": "Forbidden"})
        return await call_next(request)

    @app.middleware("http")
    async def structured_request_logging(request: Request, call_next):
        request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()
        try:
            response = await call_next(request)
            latency_ms = int((time.perf_counter() - start) * 1000)
            log_json(
                "INFO" if response.status_code < 500 else "ERROR",
                "http_request",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                latency_ms=latency_ms,
            )
            response.headers["X-Request-Id"] = request_id
            return response
        except Exception as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            log_json(
                "ERROR",
                "unhandled_exception",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                latency_ms=latency_ms,
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": request_id},
                headers={"X-Request-Id": request_id},
            )

    register_exception_handlers(app)

    app.include_router(system.router)
    app.include_router(catalog.router)
    app.include_router(rag.router)
    app.include_router(corrections.router)
    app.include_router(admin.router)

    return app


app = create_app()


def run() -> None:
    settings = load_settings()
    reload_enabled = os.getenv("UVICORN_RELOAD", "false").strip().lower() == "true"
    uvicorn.run(
        "query_api.main:app",
        host=settings.host,
        port=settings.port,
        reload=reload_enabled,
    )


if __name__ == "__main__":
    run()
