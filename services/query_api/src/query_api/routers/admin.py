"""Admin-gated speaker review queue, direct speaker override, and analytics routes."""

from typing import List, Literal

from fastapi import APIRouter, Depends
from psycopg_pool import ConnectionPool

from query_api.dependencies import get_pool, require_admin
from query_api.repositories.analytics_repo import get_query_analytics
from query_api.repositories.chunk_repo import update_chunk_speaker
from query_api.repositories.correction_repo import (
    list_speaker_corrections,
    review_speaker_correction,
)
from query_api.schemas import (
    AdminSpeakerUpdateRequest,
    AnalyticsResponse,
    SpeakerCorrectionRecord,
    SpeakerUpdateResponse,
)

router = APIRouter(tags=["admin"], dependencies=[Depends(require_admin)])


@router.patch("/chunks/{chunk_id}/speaker", response_model=SpeakerUpdateResponse)
def admin_update_speaker(
    chunk_id: int,
    payload: AdminSpeakerUpdateRequest,
    pool: ConnectionPool = Depends(get_pool),
) -> SpeakerUpdateResponse:
    update_chunk_speaker(pool=pool, chunk_id=chunk_id, speaker_name=payload.speaker_name)
    return SpeakerUpdateResponse(
        chunk_id=chunk_id,
        speaker_name=payload.speaker_name.strip(),
        status="updated",
    )


@router.get("/admin/corrections", response_model=List[SpeakerCorrectionRecord])
def admin_list_corrections(
    status: Literal["pending", "approved", "rejected", "all"] = "pending",
    limit: int = 100,
    pool: ConnectionPool = Depends(get_pool),
) -> List[SpeakerCorrectionRecord]:
    return list_speaker_corrections(
        pool=pool,
        status=status,
        limit=max(1, min(limit, 200)),
    )


@router.post("/admin/corrections/{correction_id}/approve", response_model=SpeakerCorrectionRecord)
def admin_approve_correction(
    correction_id: int,
    pool: ConnectionPool = Depends(get_pool),
) -> SpeakerCorrectionRecord:
    return review_speaker_correction(pool=pool, correction_id=correction_id, approve=True)


@router.post("/admin/corrections/{correction_id}/reject", response_model=SpeakerCorrectionRecord)
def admin_reject_correction(
    correction_id: int,
    pool: ConnectionPool = Depends(get_pool),
) -> SpeakerCorrectionRecord:
    return review_speaker_correction(pool=pool, correction_id=correction_id, approve=False)


@router.get("/admin/analytics", response_model=AnalyticsResponse)
def admin_analytics(
    days: int = 7,
    pool: ConnectionPool = Depends(get_pool),
) -> AnalyticsResponse:
    return get_query_analytics(pool=pool, days=max(1, min(days, 90)))
