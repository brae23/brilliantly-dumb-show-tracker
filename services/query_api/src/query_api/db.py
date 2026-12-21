"""Neon PostgreSQL + pgvector connection pool and query helpers."""

from typing import List, Optional, Tuple

from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from query_api.schemas import (
    ChunkResult,
    EpisodeSummary,
    SpeakerCorrectionRecord,
    SpeakerSummary,
)


def create_pool(database_url: str) -> ConnectionPool:
    return ConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=5,
        configure=register_vector,
        check=ConnectionPool.check_connection,
        open=True,
    )


def get_health_counts(pool: ConnectionPool) -> Tuple[int, int]:
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM episodes")
        episode_count = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM chunks")
        chunk_count = int(cur.fetchone()[0])
    return episode_count, chunk_count


def list_episodes(pool: ConnectionPool) -> List[EpisodeSummary]:
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                e.episode_id,
                e.title,
                e.youtube_url,
                e.duration_seconds,
                e.published_at,
                e.ingested_at,
                COUNT(c.id) AS chunk_count
            FROM episodes e
            LEFT JOIN chunks c ON c.episode_id = e.episode_id
            GROUP BY e.episode_id
            ORDER BY e.ingested_at DESC
            """
        )
        rows = cur.fetchall()

    return [
        EpisodeSummary(
            episode_id=row[0],
            title=row[1],
            youtube_url=row[2],
            duration_seconds=row[3],
            published_at=row[4],
            ingested_at=row[5],
            chunk_count=int(row[6]),
        )
        for row in rows
    ]


def list_speakers(
    pool: ConnectionPool,
    include_unresolved: bool = False,
) -> List[SpeakerSummary]:
    where_sql = (
        ""
        if include_unresolved
        else "WHERE speaker_name NOT LIKE 'SPEAKER_%' AND UPPER(speaker_name) != 'UNKNOWN'"
    )
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                speaker_name,
                COUNT(*) AS chunk_count,
                COUNT(DISTINCT episode_id) AS episode_count
            FROM chunks
            {where_sql}
            GROUP BY speaker_name
            ORDER BY chunk_count DESC, speaker_name ASC
            """
        )
        rows = cur.fetchall()

    return [
        SpeakerSummary(
            speaker_name=row[0],
            chunk_count=int(row[1]),
            episode_count=int(row[2]),
        )
        for row in rows
    ]


def search_similar_chunks(
    pool: ConnectionPool,
    query_embedding: List[float],
    top_k: int = 5,
    speaker_name: Optional[str] = None,
    episode_id: Optional[str] = None,
    min_similarity: Optional[float] = None,
) -> List[ChunkResult]:
    where_clauses = []
    filter_params: List[object] = []

    if speaker_name:
        where_clauses.append("LOWER(c.speaker_name) = LOWER(%s)")
        filter_params.append(speaker_name.strip())
    if episode_id:
        where_clauses.append("c.episode_id = %s")
        filter_params.append(episode_id.strip())
    if min_similarity is not None:
        where_clauses.append("(1 - (c.embedding <=> %s::vector)) >= %s")
        filter_params.extend([query_embedding, min_similarity])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    sql = f"""
        SELECT
            c.id,
            c.episode_id,
            e.title,
            c.chunk_index,
            c.speaker_name,
            c.text_content,
            c.start_time,
            c.end_time,
            c.youtube_timestamp_url,
            c.token_count,
            1 - (c.embedding <=> %s::vector) AS similarity
        FROM chunks c
        LEFT JOIN episodes e ON e.episode_id = c.episode_id
        {where_sql}
        ORDER BY c.embedding <=> %s::vector ASC
        LIMIT %s
    """

    params: List[object] = [query_embedding, *filter_params, query_embedding, top_k]

    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    return [
        ChunkResult(
            id=int(row[0]),
            episode_id=row[1],
            episode_title=row[2],
            chunk_index=int(row[3]),
            speaker_name=row[4],
            text_content=row[5],
            start_time=float(row[6]),
            end_time=float(row[7]),
            youtube_timestamp_url=row[8],
            token_count=int(row[9]),
            similarity=round(float(row[10]), 4),
        )
        for row in rows
    ]


def create_speaker_correction(
    pool: ConnectionPool,
    chunk_id: int,
    suggested_speaker: str,
    reason: Optional[str],
    reporter_hash: str,
    hourly_limit: int = 15,
) -> Optional[SpeakerCorrectionRecord]:
    """Insert a pending speaker correction; raises ValueError on rate limit or LookupError if chunk missing."""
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
        recent_count = int(cur.fetchone()[0])
        if recent_count >= hourly_limit:
            raise PermissionError("Rate limit exceeded. Please try again later.")

        cur.execute(
            """
            SELECT c.id, c.episode_id, e.title, c.start_time, c.youtube_timestamp_url,
                   c.text_content, c.speaker_name
            FROM chunks c
            LEFT JOIN episodes e ON e.episode_id = c.episode_id
            WHERE c.id = %s
            """,
            (chunk_id,),
        )
        chunk_row = cur.fetchone()
        if chunk_row is None:
            raise LookupError(f"Chunk {chunk_id} not found.")

        current_speaker = chunk_row[6]
        if current_speaker.strip().lower() == suggested_speaker.strip().lower():
            raise ValueError("Suggested speaker matches the current speaker.")

        cur.execute(
            """
            INSERT INTO speaker_corrections (
                chunk_id, current_speaker, suggested_speaker, reason, reporter_hash, status
            )
            VALUES (%s, %s, %s, %s, %s, 'pending')
            RETURNING id, status, created_at, reviewed_at
            """,
            (
                chunk_id,
                current_speaker,
                suggested_speaker.strip(),
                reason.strip() if reason else None,
                reporter_hash,
            ),
        )
        ins = cur.fetchone()
        conn.commit()

    return SpeakerCorrectionRecord(
        id=int(ins[0]),
        chunk_id=int(chunk_row[0]),
        episode_id=chunk_row[1],
        episode_title=chunk_row[2],
        start_time=float(chunk_row[3]),
        youtube_timestamp_url=chunk_row[4],
        text_content=chunk_row[5],
        current_speaker=current_speaker,
        suggested_speaker=suggested_speaker.strip(),
        reason=reason.strip() if reason else None,
        status=ins[1],
        created_at=ins[2],
        reviewed_at=ins[3],
    )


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
            f"""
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
            {where_sql}
            ORDER BY sc.created_at DESC
            LIMIT %s
            """,
            params,
        )
        rows = cur.fetchall()

    return [
        SpeakerCorrectionRecord(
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
        for row in rows
    ]


def review_speaker_correction(
    pool: ConnectionPool,
    correction_id: int,
    approve: bool,
) -> SpeakerCorrectionRecord:
    """Approve (updating chunks.speaker_name atomically) or reject a speaker correction."""
    new_status = "approved" if approve else "rejected"
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT sc.id, sc.chunk_id, sc.suggested_speaker, sc.status
            FROM speaker_corrections sc
            WHERE sc.id = %s
            """,
            (correction_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise LookupError(f"Correction {correction_id} not found.")

        chunk_id = int(row[1])
        suggested_speaker = row[2]

        if approve:
            cur.execute(
                "UPDATE chunks SET speaker_name = %s WHERE id = %s",
                (suggested_speaker, chunk_id),
            )

        cur.execute(
            """
            UPDATE speaker_corrections
            SET status = %s, reviewed_at = NOW()
            WHERE id = %s
            """,
            (new_status, correction_id),
        )
        conn.commit()

        cur.execute(
            """
            SELECT
                sc.id, sc.chunk_id, c.episode_id, e.title, c.start_time,
                c.youtube_timestamp_url, c.text_content, sc.current_speaker,
                sc.suggested_speaker, sc.reason, sc.status, sc.created_at, sc.reviewed_at
            FROM speaker_corrections sc
            JOIN chunks c ON c.id = sc.chunk_id
            LEFT JOIN episodes e ON e.episode_id = c.episode_id
            WHERE sc.id = %s
            """,
            (correction_id,),
        )
        updated = cur.fetchone()

    return SpeakerCorrectionRecord(
        id=int(updated[0]),
        chunk_id=int(updated[1]),
        episode_id=updated[2],
        episode_title=updated[3],
        start_time=float(updated[4]),
        youtube_timestamp_url=updated[5],
        text_content=updated[6],
        current_speaker=updated[7],
        suggested_speaker=updated[8],
        reason=updated[9],
        status=updated[10],
        created_at=updated[11],
        reviewed_at=updated[12],
    )


def update_chunk_speaker(
    pool: ConnectionPool,
    chunk_id: int,
    speaker_name: str,
) -> int:
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE chunks SET speaker_name = %s WHERE id = %s",
            (speaker_name.strip(), chunk_id),
        )
        updated = cur.rowcount
        conn.commit()
    if updated == 0:
        raise LookupError(f"Chunk {chunk_id} not found.")
    return updated
