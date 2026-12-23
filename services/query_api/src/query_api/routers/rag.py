"""Semantic search and grounded RAG Q&A routes (standard + SSE streaming)."""

import json
import time
import traceback
from typing import Iterator, Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAI
from psycopg_pool import ConnectionPool

from query_api.config import Settings
from query_api.dependencies import (
    enforce_rag_rate_limit,
    enforce_search_rate_limit,
    get_client_hash,
    get_openai_client,
    get_pool,
    get_settings,
)
from query_api.logging_utils import log_json
from query_api.rag import embed_query, generate_rag_answer, stream_rag_answer
from query_api.repositories.analytics_repo import record_query_log
from query_api.repositories.chunk_repo import search_similar_chunks
from query_api.schemas import QueryRequest, QueryResponse, SearchRequest, SearchResponse

router = APIRouter(tags=["rag"])


def _safe_record_query(
    pool: ConnectionPool,
    mode: str,
    payload: SearchRequest,
    result_count: int,
    started_at: float,
    status_code: int,
    client_hash: str,
    error_message: Optional[str] = None,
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
        )
    except Exception as log_exc:
        log_json("ERROR", "query_log_write_failed", error=str(log_exc))


@router.post("/search", response_model=SearchResponse, dependencies=[Depends(enforce_search_rate_limit)])
def search(
    payload: SearchRequest,
    client: OpenAI = Depends(get_openai_client),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_client_hash),
) -> SearchResponse:
    started = time.perf_counter()
    try:
        query_vec = embed_query(client, payload.query, model=settings.embedding_model)
        results = search_similar_chunks(
            pool=pool,
            query_embedding=query_vec,
            top_k=payload.top_k,
            speaker_name=payload.speaker_name,
            episode_id=payload.episode_id,
            min_similarity=payload.min_similarity,
        )
        _safe_record_query(pool, "search", payload, len(results), started, 200, client_hash)
        return SearchResponse(query=payload.query, results=results)
    except HTTPException as exc:
        _safe_record_query(pool, "search", payload, 0, started, exc.status_code, client_hash, str(exc.detail))
        raise
    except Exception as exc:
        _safe_record_query(pool, "search", payload, 0, started, 500, client_hash, str(exc))
        raise


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(enforce_rag_rate_limit)])
def query(
    payload: QueryRequest,
    client: OpenAI = Depends(get_openai_client),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_client_hash),
) -> QueryResponse:
    started = time.perf_counter()
    try:
        query_vec = embed_query(client, payload.query, model=settings.embedding_model)
        sources = search_similar_chunks(
            pool=pool,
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
        _safe_record_query(pool, "rag", payload, len(sources), started, 200, client_hash)
        return QueryResponse(
            query=payload.query,
            answer=answer,
            model=settings.chat_model,
            sources=sources,
        )
    except HTTPException as exc:
        _safe_record_query(pool, "rag", payload, 0, started, exc.status_code, client_hash, str(exc.detail))
        raise
    except Exception as exc:
        _safe_record_query(pool, "rag", payload, 0, started, 500, client_hash, str(exc))
        raise


@router.post("/query/stream", dependencies=[Depends(enforce_rag_rate_limit)])
def query_stream(
    payload: QueryRequest,
    client: OpenAI = Depends(get_openai_client),
    settings: Settings = Depends(get_settings),
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_client_hash),
) -> StreamingResponse:
    started = time.perf_counter()
    try:
        query_vec = embed_query(client, payload.query, model=settings.embedding_model)
        sources = search_similar_chunks(
            pool=pool,
            query_embedding=query_vec,
            top_k=payload.top_k,
            speaker_name=payload.speaker_name,
            episode_id=payload.episode_id,
            min_similarity=payload.min_similarity,
        )
    except HTTPException as exc:
        _safe_record_query(pool, "rag", payload, 0, started, exc.status_code, client_hash, str(exc.detail))
        raise
    except Exception as exc:
        _safe_record_query(pool, "rag", payload, 0, started, 500, client_hash, str(exc))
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
            _safe_record_query(pool, "rag", payload, len(sources), started, 200, client_hash)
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
            _safe_record_query(pool, "rag", payload, len(sources), started, 500, client_hash, str(exc))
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
