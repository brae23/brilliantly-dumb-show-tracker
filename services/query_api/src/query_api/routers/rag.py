"""Semantic search and grounded RAG Q&A routes (standard + SSE streaming)."""

import json
import time
import traceback
from typing import Iterator, Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from openai import OpenAI
from psycopg_pool import ConnectionPool

from query_api.auth import AuthenticatedUser
from query_api.config import Settings
from query_api.dependencies import (
    enforce_rag_rate_limit,
    enforce_search_rate_limit,
    extract_client_ip,
    get_ban_status,
    get_is_admin,
    get_openai_client,
    get_pool,
    get_rate_limit_subject,
    get_settings,
    require_user,
)
from query_api.logging_utils import log_json
from query_api.rag import (
    check_input_moderation,
    embed_query,
    generate_rag_answer,
    stream_rag_answer,
)
from query_api.repositories.analytics_repo import record_query_log
from query_api.repositories.chunk_repo import search_similar_chunks
from query_api.repositories.rate_limit_repo import get_user_quota_usage
from query_api.schemas import (
    QueryRequest,
    QueryResponse,
    QuotaResponse,
    SearchRequest,
    SearchResponse,
)

router = APIRouter(tags=["rag"])


def _request_origin_meta(request: Request, settings: Settings) -> tuple[str, Optional[str], Optional[str]]:
    client_ip = extract_client_ip(
        request,
        behind_trusted_proxy=bool(settings.origin_verify_secret),
    )
    country = (
        request.headers.get("cf-ipcountry")
        or request.headers.get("cloudfront-viewer-country")
        or ""
    ).strip() or None
    user_agent = (request.headers.get("user-agent") or "").strip() or None
    return client_ip, country, user_agent


def _safe_record_query(
    pool: ConnectionPool,
    mode: str,
    payload: SearchRequest,
    result_count: int,
    started_at: float,
    status_code: int,
    client_hash: str,
    error_message: Optional[str] = None,
    user_id: Optional[str] = None,
    client_ip: Optional[str] = None,
    client_country: Optional[str] = None,
    user_agent: Optional[str] = None,
    ttft_ms: Optional[int] = None,
) -> None:
    latency_ms = int((time.perf_counter() - started_at) * 1000)
    try:
        record_query_log(
            pool=pool,
            mode=mode,
            query_text=payload.query,
            speaker_filter=payload.speaker_name,
            episode_filter=payload.episode_id,
            result_count=result_count,
            latency_ms=latency_ms,
            status_code=status_code,
            client_hash=client_hash,
            error_message=error_message,
            user_id=user_id,
            client_ip=client_ip,
            client_country=client_country,
            user_agent=user_agent,
            ttft_ms=ttft_ms,
        )
    except Exception as log_exc:
        log_json("ERROR", "query_log_write_failed", error=str(log_exc))


@router.get("/me/quota", response_model=QuotaResponse)
def get_my_quota(
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    subject_hash: str = Depends(get_rate_limit_subject),
    is_admin: bool = Depends(get_is_admin),
    ban_status: tuple[bool, Optional[str]] = Depends(get_ban_status),
) -> QuotaResponse:
    rag_1h, rag_24h, search_1h = get_user_quota_usage(pool, subject_hash)
    is_banned, ban_reason = ban_status
    return QuotaResponse(
        is_admin=is_admin,
        is_banned=is_banned,
        ban_reason=ban_reason,
        rag_hourly_used=rag_1h,
        rag_hourly_limit=settings.rag_rate_limit_hourly,
        rag_hourly_remaining=max(0, settings.rag_rate_limit_hourly - rag_1h),
        rag_daily_used=rag_24h,
        rag_daily_limit=settings.rag_rate_limit_daily,
        rag_daily_remaining=max(0, settings.rag_rate_limit_daily - rag_24h),
        search_hourly_used=search_1h,
        search_hourly_limit=settings.search_rate_limit_hourly,
        search_hourly_remaining=max(0, settings.search_rate_limit_hourly - search_1h),
    )


@router.post("/search", response_model=SearchResponse, dependencies=[Depends(enforce_search_rate_limit)])
def search(
    request: Request,
    payload: SearchRequest,
    client: OpenAI = Depends(get_openai_client),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_rate_limit_subject),
    user: Optional[AuthenticatedUser] = Depends(require_user),
) -> SearchResponse:
    started = time.perf_counter()
    client_ip, client_country, user_agent = _request_origin_meta(request, settings)
    uid = user.user_id if user else None
    try:
        if settings.enable_input_moderation and check_input_moderation(client, payload.query):
            raise HTTPException(
                status_code=400,
                detail="Your query could not be processed. Please ask a question about the podcast.",
            )
        query_vec = embed_query(
            client,
            payload.query,
            model=settings.embedding_model,
            user_tag=client_hash,
        )
        results = search_similar_chunks(
            pool=pool,
            query_embedding=query_vec,
            top_k=payload.top_k,
            speaker_name=payload.speaker_name,
            episode_id=payload.episode_id,
            min_similarity=payload.min_similarity,
        )
        ttft = int((time.perf_counter() - started) * 1000)
        _safe_record_query(
            pool, "search", payload, len(results), started, 200, client_hash,
            user_id=uid, client_ip=client_ip, client_country=client_country,
            user_agent=user_agent, ttft_ms=ttft,
        )
        return SearchResponse(query=payload.query, results=results)
    except HTTPException as exc:
        _safe_record_query(
            pool, "search", payload, 0, started, exc.status_code, client_hash, str(exc.detail),
            user_id=uid, client_ip=client_ip, client_country=client_country, user_agent=user_agent,
        )
        raise
    except Exception as exc:
        _safe_record_query(
            pool, "search", payload, 0, started, 500, client_hash, str(exc),
            user_id=uid, client_ip=client_ip, client_country=client_country, user_agent=user_agent,
        )
        raise


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(enforce_rag_rate_limit)])
def query(
    request: Request,
    payload: QueryRequest,
    client: OpenAI = Depends(get_openai_client),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_rate_limit_subject),
    user: Optional[AuthenticatedUser] = Depends(require_user),
) -> QueryResponse:
    started = time.perf_counter()
    client_ip, client_country, user_agent = _request_origin_meta(request, settings)
    uid = user.user_id if user else None
    try:
        if settings.enable_input_moderation and check_input_moderation(client, payload.query):
            raise HTTPException(
                status_code=400,
                detail="Your query could not be processed. Please ask a question about the podcast.",
            )
        query_vec = embed_query(
            client,
            payload.query,
            model=settings.embedding_model,
            user_tag=client_hash,
        )
        effective_min_sim = max(payload.min_similarity or 0.0, settings.rag_min_similarity)
        sources = search_similar_chunks(
            pool=pool,
            query_embedding=query_vec,
            top_k=payload.top_k,
            speaker_name=payload.speaker_name,
            episode_id=payload.episode_id,
            min_similarity=effective_min_sim,
        )
        if not sources:
            log_json(
                "INFO",
                "rag_similarity_short_circuit",
                mode="sync",
                client_hash=client_hash,
                min_similarity=effective_min_sim,
            )
        answer = generate_rag_answer(
            client=client,
            query=payload.query,
            sources=sources,
            model=settings.chat_model,
            max_tokens=settings.max_answer_tokens,
            user_tag=client_hash,
        )
        _safe_record_query(
            pool, "rag", payload, len(sources), started, 200, client_hash,
            user_id=uid, client_ip=client_ip, client_country=client_country, user_agent=user_agent,
        )
        return QueryResponse(
            query=payload.query,
            answer=answer,
            model=settings.chat_model,
            sources=sources,
        )
    except HTTPException as exc:
        _safe_record_query(
            pool, "rag", payload, 0, started, exc.status_code, client_hash, str(exc.detail),
            user_id=uid, client_ip=client_ip, client_country=client_country, user_agent=user_agent,
        )
        raise
    except Exception as exc:
        _safe_record_query(
            pool, "rag", payload, 0, started, 500, client_hash, str(exc),
            user_id=uid, client_ip=client_ip, client_country=client_country, user_agent=user_agent,
        )
        raise


@router.post("/query/stream", dependencies=[Depends(enforce_rag_rate_limit)])
def query_stream(
    request: Request,
    payload: QueryRequest,
    client: OpenAI = Depends(get_openai_client),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_rate_limit_subject),
    user: Optional[AuthenticatedUser] = Depends(require_user),
) -> StreamingResponse:
    started = time.perf_counter()
    client_ip, client_country, user_agent = _request_origin_meta(request, settings)
    uid = user.user_id if user else None
    try:
        if settings.enable_input_moderation and check_input_moderation(client, payload.query):
            raise HTTPException(
                status_code=400,
                detail="Your query could not be processed. Please ask a question about the podcast.",
            )
        query_vec = embed_query(
            client,
            payload.query,
            model=settings.embedding_model,
            user_tag=client_hash,
        )
        effective_min_sim = max(payload.min_similarity or 0.0, settings.rag_min_similarity)
        sources = search_similar_chunks(
            pool=pool,
            query_embedding=query_vec,
            top_k=payload.top_k,
            speaker_name=payload.speaker_name,
            episode_id=payload.episode_id,
            min_similarity=effective_min_sim,
        )
    except HTTPException as exc:
        _safe_record_query(
            pool, "rag", payload, 0, started, exc.status_code, client_hash, str(exc.detail),
            user_id=uid, client_ip=client_ip, client_country=client_country, user_agent=user_agent,
        )
        raise
    except Exception as exc:
        _safe_record_query(
            pool, "rag", payload, 0, started, 500, client_hash, str(exc),
            user_id=uid, client_ip=client_ip, client_country=client_country, user_agent=user_agent,
        )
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
        first_token_ms: Optional[int] = None
        try:
            if not sources:
                log_json(
                    "INFO",
                    "rag_similarity_short_circuit",
                    mode="stream",
                    client_hash=client_hash,
                    min_similarity=effective_min_sim,
                )
            for token in stream_rag_answer(
                client=client,
                query=payload.query,
                sources=sources,
                model=settings.chat_model,
                max_tokens=settings.max_answer_tokens,
                user_tag=client_hash,
            ):
                if first_token_ms is None:
                    first_token_ms = int((time.perf_counter() - started) * 1000)
                yield _sse("token", {"token": token})
            _safe_record_query(
                pool, "rag", payload, len(sources), started, 200, client_hash,
                user_id=uid, client_ip=client_ip, client_country=client_country,
                user_agent=user_agent, ttft_ms=first_token_ms,
            )
            yield _sse("done", {"done": True})
        except Exception as exc:
            err_id = uuid.uuid4().hex[:12]
            log_json(
                "ERROR",
                "sse_stream_error",
                request_id=err_id,
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            _safe_record_query(
                pool, "rag", payload, len(sources), started, 500, client_hash, str(exc),
                user_id=uid, client_ip=client_ip, client_country=client_country,
                user_agent=user_agent, ttft_ms=first_token_ms,
            )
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
