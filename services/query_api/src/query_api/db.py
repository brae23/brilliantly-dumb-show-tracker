"""Database pool factory and backwards-compatible repository re-exports."""

from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from query_api.exceptions import ConflictError, NotFoundError, RateLimitExceeded, ValidationError
from query_api.repositories.analytics_repo import get_query_analytics, record_query_log
from query_api.repositories.catalog_repo import get_health_counts, list_episodes, list_speakers
from query_api.repositories.chunk_repo import search_similar_chunks, update_chunk_speaker
from query_api.repositories.correction_repo import (
    create_speaker_correction,
    list_speaker_corrections,
    review_speaker_correction,
)
from query_api.repositories.rate_limit_repo import (
    check_admin_auth_lockout,
    check_and_record_rate_limit,
    record_admin_auth_failure,
)


def create_pool(database_url: str) -> ConnectionPool:
    return ConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=2,
        configure=register_vector,
        check=ConnectionPool.check_connection,
        open=True,
    )


__all__ = [
    "ConflictError",
    "NotFoundError",
    "RateLimitExceeded",
    "ValidationError",
    "check_admin_auth_lockout",
    "check_and_record_rate_limit",
    "create_pool",
    "create_speaker_correction",
    "get_health_counts",
    "get_query_analytics",
    "list_episodes",
    "list_speaker_corrections",
    "list_speakers",
    "record_admin_auth_failure",
    "record_query_log",
    "review_speaker_correction",
    "search_similar_chunks",
    "update_chunk_speaker",
]
