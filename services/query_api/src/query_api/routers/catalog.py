"""Episode and speaker catalog routes."""

from typing import List

from fastapi import APIRouter, Depends
from psycopg_pool import ConnectionPool

from query_api.dependencies import get_pool
from query_api.repositories.catalog_repo import list_episodes, list_speakers
from query_api.schemas import EpisodeSummary, SpeakerSummary

router = APIRouter(tags=["catalog"])


@router.get("/episodes", response_model=List[EpisodeSummary])
def episodes(pool: ConnectionPool = Depends(get_pool)) -> List[EpisodeSummary]:
    return list_episodes(pool)


@router.get("/speakers", response_model=List[SpeakerSummary])
def speakers(
    include_unresolved: bool = False,
    pool: ConnectionPool = Depends(get_pool),
) -> List[SpeakerSummary]:
    return list_speakers(pool, include_unresolved=include_unresolved)
