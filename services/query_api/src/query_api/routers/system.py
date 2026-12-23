"""System health routes."""

from fastapi import APIRouter, Depends
from psycopg_pool import ConnectionPool

from query_api.dependencies import get_pool
from query_api.repositories.catalog_repo import get_health_counts
from query_api.schemas import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health(pool: ConnectionPool = Depends(get_pool)) -> HealthResponse:
    episode_count, chunk_count = get_health_counts(pool)
    return HealthResponse(
        status="ok",
        database="connected",
        episode_count=episode_count,
        chunk_count=chunk_count,
    )
