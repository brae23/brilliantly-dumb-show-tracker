"""Speaker correction queue repository with atomic pending-status transitions."""

from typing import List, Optional

import psycopg
from psycopg_pool import ConnectionPool

from query_api.exceptions import ConflictError, NotFoundError, RateLimitExceeded, ValidationError
from query_api.schemas import SpeakerCorrectionRecord

_CORRECTION_SELECT = """
    SELECT
        sc.id,
        sc.chunk_id,
        c.episode_id,
        e.title,
        c.start_time,
        c.youtube_timestamp_url,
        c.text_content,
        sc.current_speaker,
        sc.suggested_speaker,
        sc.reason,
        sc.status,
        sc.created_at,
        sc.reviewed_at
    FROM speaker_corrections sc
    JOIN chunks c ON c.id = sc.chunk_id
    LEFT JOIN episodes e ON e.episode_id = c.episode_id
"""


def _row_to_correction(row) -> SpeakerCorrectionRecord:
    return SpeakerCorrectionRecord(
        id=int(row[0]),
        chunk_id=int(row[1]),
        episode_id=row[2],
        episode_title=row[3],
        start_time=float(row[4]),
        youtube_timestamp_url=row[5],
        text_content=row[6],
        current_speaker=row[7],
        suggested_speaker=row[8],
        reason=row[9],
        status=row[10],
        created_at=row[11],
        reviewed_at=row[12],
    )


def create_speaker_correction(
    pool: ConnectionPool,
    chunk_id: int,
    suggested_speaker: str,
    reason: Optional[str],
    reporter_hash: str,
    hourly_limit: int = 15,
) -> SpeakerCorrectionRecord:
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*)
            FROM speaker_corrections
            WHERE reporter_hash = %s
              AND created_at >= NOW() - INTERVAL '1 hour'
            """,
            (reporter_hash,),
        )
        if int(cur.fetchone()[0]) >= hourly_limit:
            raise RateLimitExceeded(
                "Too many speaker suggestions submitted recently. Please try again later.",
                retry_after_seconds=3600,
            )

        cur.execute("SELECT speaker_name FROM chunks WHERE id = %s", (chunk_id,))
        chunk_row = cur.fetchone()
        if chunk_row is None:
            raise NotFoundError(f"Chunk {chunk_id} not found.")

        current_speaker = chunk_row[0]
        cleaned_suggested = suggested_speaker.strip()
        if current_speaker.strip().lower() == cleaned_suggested.lower():
            raise ValidationError("Suggested speaker matches the current speaker.")

        try:
            cur.execute(
                """
                INSERT INTO speaker_corrections (
                    chunk_id, current_speaker, suggested_speaker, reason, reporter_hash, status
                )
                VALUES (%s, %s, %s, %s, %s, 'pending')
                RETURNING id
                """,
                (
                    chunk_id,
                    current_speaker,
                    cleaned_suggested,
                    reason.strip() if reason else None,
                    reporter_hash,
                ),
            )
            correction_id = int(cur.fetchone()[0])
            conn.commit()
        except psycopg.errors.UniqueViolation:
            conn.rollback()
            raise ConflictError("You already have a pending speaker suggestion for this clip.")

        cur.execute(f"{_CORRECTION_SELECT} WHERE sc.id = %s", (correction_id,))
        return _row_to_correction(cur.fetchone())


def list_speaker_corrections(
    pool: ConnectionPool,
    status: str = "pending",
    limit: int = 100,
) -> List[SpeakerCorrectionRecord]:
    where_sql = "" if status == "all" else "WHERE sc.status = %s"
    params: List[object] = [] if status == "all" else [status]
    params.append(limit)

    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"{_CORRECTION_SELECT} {where_sql} ORDER BY sc.created_at DESC LIMIT %s",
            params,
        )
        return [_row_to_correction(r) for r in cur.fetchall()]


def review_speaker_correction(
    pool: ConnectionPool,
    correction_id: int,
    approve: bool,
) -> SpeakerCorrectionRecord:
    new_status = "approved" if approve else "rejected"
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE speaker_corrections
            SET status = %s, reviewed_at = NOW()
            WHERE id = %s AND status = 'pending'
            RETURNING chunk_id, suggested_speaker
            """,
            (new_status, correction_id),
        )
        transitioned = cur.fetchone()
        if transitioned is None:
            cur.execute(
                "SELECT status FROM speaker_corrections WHERE id = %s",
                (correction_id,),
            )
            existing = cur.fetchone()
            if existing is None:
                raise NotFoundError(f"Correction {correction_id} not found.")
            raise ConflictError(
                f"Correction {correction_id} was already reviewed (status='{existing[0]}')."
            )

        if approve:
            new_speaker = str(transitioned[1]).strip()
            cur.execute(
                """
                UPDATE chunks
                SET
                    speaker_name = %s,
                    turns = CASE
                        WHEN turns IS NOT NULL THEN (
                            SELECT jsonb_agg(
                                CASE
                                    WHEN LOWER(elem->>'speaker') = LOWER(chunks.speaker_name)
                                    THEN jsonb_set(elem, '{speaker}', to_jsonb(%s::text))
                                    ELSE elem
                                END
                                ORDER BY ord
                            )
                            FROM jsonb_array_elements(turns) WITH ORDINALITY AS t(elem, ord)
                        )
                        ELSE turns
                    END
                WHERE id = %s
                """,
                (new_speaker, new_speaker, int(transitioned[0])),
            )
        conn.commit()

        cur.execute(f"{_CORRECTION_SELECT} WHERE sc.id = %s", (correction_id,))
        return _row_to_correction(cur.fetchone())
