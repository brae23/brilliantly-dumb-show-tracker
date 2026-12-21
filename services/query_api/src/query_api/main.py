"""FastAPI application and core RAG endpoints for The Brilliantly Dumb Show."""

from contextlib import asynccontextmanager
import json
from typing import Iterator, List

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import OpenAI

from query_api.config import Settings, get_cors_origins, load_settings
from query_api.db import (
    create_pool,
    get_health_counts,
    list_episodes,
    list_speakers,
    search_similar_chunks,
)
from query_api.rag import embed_query, generate_rag_answer, stream_rag_answer
from query_api.schemas import (
    EpisodeSummary,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SearchResponse,
    SpeakerSummary,
)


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


def create_app() -> FastAPI:
    app = FastAPI(
        title="The Brilliantly Dumb Show — RAG Query API",
        version="0.1.0",
        description="Semantic search and grounded RAG Q&A over podcast transcripts in Neon pgvector.",
        lifespan=lifespan,
    )

    # Configure CORS from env or local Astro defaults
    cors_origins = get_cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _require_openai(request: Request) -> OpenAI:
        client = request.app.state.openai
        if client is None:
            raise HTTPException(
                status_code=503,
                detail="OPENAI_API_KEY is not configured on the server.",
            )
        return client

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
    def search(payload: SearchRequest, request: Request) -> SearchResponse:
        client = _require_openai(request)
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
        return SearchResponse(query=payload.query, results=results)

    @app.post("/query", response_model=QueryResponse, tags=["rag"])
    def query(payload: QueryRequest, request: Request) -> QueryResponse:
        client = _require_openai(request)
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
        )
        return QueryResponse(
            query=payload.query,
            answer=answer,
            model=settings.chat_model,
            sources=sources,
        )

    @app.post("/query/stream", tags=["rag"])
    def query_stream(payload: QueryRequest, request: Request) -> StreamingResponse:
        client = _require_openai(request)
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
                ):
                    yield _sse("token", {"token": token})
                yield _sse("done", {"done": True})
            except Exception as exc:
                yield _sse("error", {"detail": str(exc)})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()


def run() -> None:
    settings = load_settings()
    uvicorn.run(
        "query_api.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )


if __name__ == "__main__":
    run()
