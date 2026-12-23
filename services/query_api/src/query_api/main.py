"""FastAPI application and core RAG endpoints for The Brilliantly Dumb Show."""

from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import logging
import os
import time
import traceback
from typing import Iterator, List, Literal, Optional
import uuid

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from openai import OpenAI

from query_api.config import Settings, get_cors_origins, load_settings
from query_api.db import (
    ConflictError,
    RateLimitExceeded,
    check_admin_auth_lockout,
    check_and_record_rate_limit,
    create_pool,
    create_speaker_correction,
    get_health_counts,
    get_query_analytics,
    list_episodes,
    list_speaker_corrections,
    list_speakers,
    record_admin_auth_failure,
    record_query_log,
    review_speaker_correction,
    search_similar_chunks,
    update_chunk_speaker,
)
from query_api.rag import embed_query, generate_rag_answer, stream_rag_answer
from query_api.schemas import (
    AdminSpeakerUpdateRequest,
    AnalyticsResponse,
    EpisodeSummary,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SearchResponse,
    SpeakerCorrectionRecord,
    SpeakerSuggestionRequest,
    SpeakerSummary,
    SpeakerUpdateResponse,
)

logger = logging.getLogger("query_api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


def _log_json(level: str, event: str, **fields) -> None:
    payload = {"level": level, "event": event, **fields}
    line = json.dumps(payload, default=str)
    if level == "ERROR":
        logger.error(line)
    else:
        logger.info(line)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = load_settings()
    app.state.settings = settings
    app.state.pool = create_pool(settings.database_url)
    app.state.openai = (
        OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None
    )
    try:
        yield
    finally:
        app.state.pool.close()


def _extract_client_ip(request: Request, behind_cloudfront: bool) -> str:
    """Derive a non-spoofable client IP.
    When behind CloudFront (verified by X-Origin-Verify), trust CloudFront-Viewer-Address.
    Otherwise fall back to request.client.host so X-Forwarded-For cannot be spoofed."""
    if behind_cloudfront:
        cf_addr = request.headers.get("cloudfront-viewer-address", "").strip()
        if cf_addr:
            if cf_addr.startswith("["):
                # IPv6 format: [2001:db8::1]:12345
                return cf_addr.split("]", 1)[0].lstrip("[")
            return cf_addr.rsplit(":", 1)[0]
    return request.client.host if request.client else "unknown"


def create_app() -> FastAPI:
    is_prod = os.getenv("ENVIRONMENT", "dev").strip().lower() == "prod"
    app = FastAPI(
        title="The Brilliantly Dumb Show — RAG Query API",
        version="0.1.0",
        description="Semantic search and grounded RAG Q&A over podcast transcripts in Neon pgvector.",
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )

    # Tight CORS policy: production is same-origin via CloudFront /api/*
    cors_origins = get_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
            allow_headers=["Content-Type", "Accept", "X-Admin-Key"],
        )

    @app.middleware("http")
    async def origin_verification_middleware(request: Request, call_next):
        settings: Optional[Settings] = getattr(request.app.state, "settings", None)
        expected = settings.origin_verify_secret if settings else ""
        if expected:
            # Allow internal Lambda Web Adapter localhost readiness probe on /health
            is_local_health = (
                request.url.path == "/health"
                and request.client is not None
                and request.client.host in ("127.0.0.1", "::1")
            )
            if not is_local_health:
                supplied = request.headers.get("x-origin-verify", "").strip()
                if not supplied or not hmac.compare_digest(supplied, expected):
                    _log_json(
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
            _log_json(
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
            _log_json(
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

    def _safe_record_query(
        request: Request,
        mode: str,
        payload: SearchRequest,
        result_count: int,
        start_time: float,
        status_code: int,
        error_message: Optional[str] = None,
    ) -> None:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        try:
            record_query_log(
                pool=request.app.state.pool,
                mode=mode,
                query_text=payload.query,
                speaker_filter=payload.speaker_name,
                episode_filter=payload.episode_id,
                result_count=result_count,
                latency_ms=latency_ms,
                status_code=status_code,
                client_hash=_reporter_hash(request),
                error_message=error_message,
            )
        except Exception as log_exc:
            _log_json("ERROR", "query_log_write_failed", error=str(log_exc))

    def _require_openai(request: Request) -> OpenAI:
        client = request.app.state.openai
        if client is None:
            raise HTTPException(
                status_code=503,
                detail="OPENAI_API_KEY is not configured on the server.",
            )
        return client

    def _is_valid_admin(request: Request, x_admin_key: Optional[str]) -> bool:
        configured = request.app.state.settings.admin_api_key
        return bool(
            configured
            and x_admin_key
            and hmac.compare_digest(x_admin_key.strip(), configured)
        )

    def _reporter_hash(request: Request) -> str:
        settings: Settings = request.app.state.settings
        client_ip = _extract_client_ip(request, behind_cloudfront=bool(settings.origin_verify_secret))
        return hmac.new(
            settings.ip_hash_secret.encode("utf-8"),
            client_ip.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:32]

    def _require_admin(request: Request, x_admin_key: Optional[str]) -> None:
        settings: Settings = request.app.state.settings
        if not settings.admin_api_key:
            raise HTTPException(
                status_code=503,
                detail="ADMIN_API_KEY is not configured on the server.",
            )
        client_hash = _reporter_hash(request)
        try:
            check_admin_auth_lockout(
                request.app.state.pool,
                client_hash,
                max_failures_15m=settings.admin_auth_max_failures_15m,
            )
        except RateLimitExceeded as exc:
            _log_json("ERROR", "admin_auth_locked_out", path=request.url.path, client_hash=client_hash)
            raise HTTPException(
                status_code=429,
                detail=str(exc),
                headers={"Retry-After": str(exc.retry_after_seconds)},
            )

        if not _is_valid_admin(request, x_admin_key):
            failures = record_admin_auth_failure(request.app.state.pool, client_hash)
            _log_json(
                "ERROR",
                "admin_auth_failed",
                path=request.url.path,
                client_hash=client_hash,
                failures_15m=failures,
            )
            raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key.")

    def _enforce_rate_limit(
        request: Request,
        bucket: Literal["rag", "search"],
        x_admin_key: Optional[str],
    ) -> None:
        if x_admin_key:
            if _is_valid_admin(request, x_admin_key):
                return
            _log_json(
                "ERROR",
                "invalid_admin_key_on_public_route",
                path=request.url.path,
                client_hash=_reporter_hash(request),
            )
        settings: Settings = request.app.state.settings
        try:
            if bucket == "rag":
                check_and_record_rate_limit(
                    pool=request.app.state.pool,
                    bucket="rag",
                    client_hash=_reporter_hash(request),
                    hourly_limit=settings.rag_rate_limit_hourly,
                    daily_limit=settings.rag_rate_limit_daily,
                    global_daily_limit=settings.rag_global_daily_limit,
                )
            else:
                check_and_record_rate_limit(
                    pool=request.app.state.pool,
                    bucket="search",
                    client_hash=_reporter_hash(request),
                    hourly_limit=settings.search_rate_limit_hourly,
                    global_daily_limit=settings.search_global_daily_limit,
                )
        except RateLimitExceeded as exc:
            raise HTTPException(
                status_code=429,
                detail=str(exc),
                headers={"Retry-After": str(exc.retry_after_seconds)},
            )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        episode_count, chunk_count = get_health_counts(request.app.state.pool)
        return HealthResponse(
            status="ok",
            database="connected",
            episode_count=episode_count,
            chunk_count=chunk_count,
        )

    @app.get("/episodes", response_model=List[EpisodeSummary], tags=["catalog"])
    def episodes(request: Request) -> List[EpisodeSummary]:
        return list_episodes(request.app.state.pool)

    @app.get("/speakers", response_model=List[SpeakerSummary], tags=["catalog"])
    def speakers(
        request: Request,
        include_unresolved: bool = False,
    ) -> List[SpeakerSummary]:
        return list_speakers(
            request.app.state.pool,
            include_unresolved=include_unresolved,
        )

    @app.post("/search", response_model=SearchResponse, tags=["rag"])
    def search(
        payload: SearchRequest,
        request: Request,
        x_admin_key: Optional[str] = Header(default=None),
    ) -> SearchResponse:
        started = time.perf_counter()
        client = _require_openai(request)
        try:
            _enforce_rate_limit(request, "search", x_admin_key)
            settings: Settings = request.app.state.settings
            query_vec = embed_query(client, payload.query, model=settings.embedding_model)
            results = search_similar_chunks(
                pool=request.app.state.pool,
                query_embedding=query_vec,
                top_k=payload.top_k,
                speaker_name=payload.speaker_name,
                episode_id=payload.episode_id,
                min_similarity=payload.min_similarity,
            )
            _safe_record_query(request, "search", payload, len(results), started, 200)
            return SearchResponse(query=payload.query, results=results)
        except HTTPException as exc:
            _safe_record_query(request, "search", payload, 0, started, exc.status_code, str(exc.detail))
            raise
        except Exception as exc:
            _safe_record_query(request, "search", payload, 0, started, 500, str(exc))
            raise

    @app.post("/query", response_model=QueryResponse, tags=["rag"])
    def query(
        payload: QueryRequest,
        request: Request,
        x_admin_key: Optional[str] = Header(default=None),
    ) -> QueryResponse:
        started = time.perf_counter()
        client = _require_openai(request)
        try:
            _enforce_rate_limit(request, "rag", x_admin_key)
            settings: Settings = request.app.state.settings
            query_vec = embed_query(client, payload.query, model=settings.embedding_model)
            sources = search_similar_chunks(
                pool=request.app.state.pool,
                query_embedding=query_vec,
                top_k=payload.top_k,
                speaker_name=payload.speaker_name,
                episode_id=payload.episode_id,
                min_similarity=payload.min_similarity,
            )
            answer = generate_rag_answer(
                client=client,
                query=payload.query,
                sources=sources,
                model=settings.chat_model,
                max_tokens=settings.max_answer_tokens,
            )
            _safe_record_query(request, "rag", payload, len(sources), started, 200)
            return QueryResponse(
                query=payload.query,
                answer=answer,
                model=settings.chat_model,
                sources=sources,
            )
        except HTTPException as exc:
            _safe_record_query(request, "rag", payload, 0, started, exc.status_code, str(exc.detail))
            raise
        except Exception as exc:
            _safe_record_query(request, "rag", payload, 0, started, 500, str(exc))
            raise

    @app.post("/query/stream", tags=["rag"])
    def query_stream(
        payload: QueryRequest,
        request: Request,
        x_admin_key: Optional[str] = Header(default=None),
    ) -> StreamingResponse:
        started = time.perf_counter()
        client = _require_openai(request)
        try:
            _enforce_rate_limit(request, "rag", x_admin_key)
            settings: Settings = request.app.state.settings
            query_vec = embed_query(client, payload.query, model=settings.embedding_model)
            sources = search_similar_chunks(
                pool=request.app.state.pool,
                query_embedding=query_vec,
                top_k=payload.top_k,
                speaker_name=payload.speaker_name,
                episode_id=payload.episode_id,
                min_similarity=payload.min_similarity,
            )
        except HTTPException as exc:
            _safe_record_query(request, "rag", payload, 0, started, exc.status_code, str(exc.detail))
            raise
        except Exception as exc:
            _safe_record_query(request, "rag", payload, 0, started, 500, str(exc))
            raise

        def _sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n"

        def event_generator() -> Iterator[str]:
            yield _sse(
                "sources",
                {
                    "query": payload.query,
                    "model": settings.chat_model,
                    "sources": [s.model_dump() for s in sources],
                },
            )
            try:
                for token in stream_rag_answer(
                    client=client,
                    query=payload.query,
                    sources=sources,
                    model=settings.chat_model,
                    max_tokens=settings.max_answer_tokens,
                ):
                    yield _sse("token", {"token": token})
                _safe_record_query(request, "rag", payload, len(sources), started, 200)
                yield _sse("done", {"done": True})
            except Exception as exc:
                err_id = uuid.uuid4().hex[:12]
                _log_json(
                    "ERROR",
                    "sse_stream_error",
                    request_id=err_id,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                )
                _safe_record_query(request, "rag", payload, len(sources), started, 500, str(exc))
                yield _sse(
                    "error",
                    {
                        "detail": "Stream interrupted due to an internal error.",
                        "request_id": err_id,
                    },
                )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post(
        "/chunks/{chunk_id}/suggest-speaker",
        response_model=SpeakerCorrectionRecord,
        status_code=201,
        tags=["corrections"],
    )
    def suggest_speaker(
        chunk_id: int,
        payload: SpeakerSuggestionRequest,
        request: Request,
    ) -> SpeakerCorrectionRecord:
        try:
            return create_speaker_correction(
                pool=request.app.state.pool,
                chunk_id=chunk_id,
                suggested_speaker=payload.suggested_speaker,
                reason=payload.reason,
                reporter_hash=_reporter_hash(request),
            )
        except RateLimitExceeded as exc:
            raise HTTPException(
                status_code=429,
                detail=str(exc),
                headers={"Retry-After": str(exc.retry_after_seconds)},
            )
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.patch(
        "/chunks/{chunk_id}/speaker",
        response_model=SpeakerUpdateResponse,
        tags=["admin"],
    )
    def admin_update_speaker(
        chunk_id: int,
        payload: AdminSpeakerUpdateRequest,
        request: Request,
        x_admin_key: Optional[str] = Header(default=None),
    ) -> SpeakerUpdateResponse:
        _require_admin(request, x_admin_key)
        try:
            update_chunk_speaker(
                pool=request.app.state.pool,
                chunk_id=chunk_id,
                speaker_name=payload.speaker_name,
            )
            return SpeakerUpdateResponse(
                chunk_id=chunk_id,
                speaker_name=payload.speaker_name.strip(),
                status="updated",
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get(
        "/admin/corrections",
        response_model=List[SpeakerCorrectionRecord],
        tags=["admin"],
    )
    def admin_list_corrections(
        request: Request,
        status: Literal["pending", "approved", "rejected", "all"] = "pending",
        limit: int = 100,
        x_admin_key: Optional[str] = Header(default=None),
    ) -> List[SpeakerCorrectionRecord]:
        _require_admin(request, x_admin_key)
        return list_speaker_corrections(
            pool=request.app.state.pool,
            status=status,
            limit=max(1, min(limit, 200)),
        )

    @app.post(
        "/admin/corrections/{correction_id}/approve",
        response_model=SpeakerCorrectionRecord,
        tags=["admin"],
    )
    def admin_approve_correction(
        correction_id: int,
        request: Request,
        x_admin_key: Optional[str] = Header(default=None),
    ) -> SpeakerCorrectionRecord:
        _require_admin(request, x_admin_key)
        try:
            return review_speaker_correction(
                pool=request.app.state.pool,
                correction_id=correction_id,
                approve=True,
            )
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post(
        "/admin/corrections/{correction_id}/reject",
        response_model=SpeakerCorrectionRecord,
        tags=["admin"],
    )
    def admin_reject_correction(
        correction_id: int,
        request: Request,
        x_admin_key: Optional[str] = Header(default=None),
    ) -> SpeakerCorrectionRecord:
        _require_admin(request, x_admin_key)
        try:
            return review_speaker_correction(
                pool=request.app.state.pool,
                correction_id=correction_id,
                approve=False,
            )
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get(
        "/admin/analytics",
        response_model=AnalyticsResponse,
        tags=["admin"],
    )
    def admin_analytics(
        request: Request,
        days: int = 7,
        x_admin_key: Optional[str] = Header(default=None),
    ) -> AnalyticsResponse:
        _require_admin(request, x_admin_key)
        clamped_days = max(1, min(days, 90))
        return get_query_analytics(request.app.state.pool, days=clamped_days)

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
