"""Public community speaker correction submission route."""

from fastapi import APIRouter, Depends
from psycopg_pool import ConnectionPool

from query_api.dependencies import get_pool, get_rate_limit_subject, require_not_banned
from query_api.repositories.correction_repo import create_speaker_correction
from query_api.schemas import SpeakerCorrectionRecord, SpeakerSuggestionRequest

router = APIRouter(tags=["corrections"])


@router.post(
    "/chunks/{chunk_id}/suggest-speaker",
    response_model=SpeakerCorrectionRecord,
    status_code=201,
    dependencies=[Depends(require_not_banned)],
)
def suggest_speaker(
    chunk_id: int,
    payload: SpeakerSuggestionRequest,
    pool: ConnectionPool = Depends(get_pool),
    client_hash: str = Depends(get_rate_limit_subject),
) -> SpeakerCorrectionRecord:
    return create_speaker_correction(
        pool=pool,
        chunk_id=chunk_id,
        suggested_speaker=payload.suggested_speaker,
        reason=payload.reason,
        reporter_hash=client_hash,
    )
