"""Neon PostgreSQL + pgvector connection pool and query helpers."""

import random
from typing import List, Optional, Tuple

from pgvector.psycopg import register_vector
import psycopg
from psycopg_pool import ConnectionPool

from query_api.schemas import (
    AnalyticsResponse,
    ChunkResult,
    DailyQueryStat,
    EpisodeSummary,
    QueryLogEntry,
    SpeakerCorrectionRecord,
    SpeakerSummary,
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


class ConflictError(Exception):
    """Raised when a state transition or duplicate submission conflicts with existing DB state."""


def create_speaker_correction(
    pool: ConnectionPool,
    chunk_id: int,
    suggested_speaker: str,
    reason: Optional[str],
    reporter_hash: str,
    hourly_limit: int = 15,
) -> SpeakerCorrectionRecord:
    """Insert a pending speaker correction; enforces hourly rate limit and deduplicates pending reports."""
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
            raise RateLimitExceeded(
                "Too many speaker suggestions submitted recently. Please try again later.",
                retry_after_seconds=3600,
            )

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

        try:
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
        except psycopg.errors.UniqueViolation:
            conn.rollback()
            raise ConflictError("You already have a pending speaker suggestion for this clip.")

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
    """Atomically approve or reject a pending speaker correction (raises ConflictError if already reviewed)."""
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
                raise LookupError(f"Correction {correction_id} not found.")
            raise ConflictError(
                f"Correction {correction_id} was already reviewed (status='{existing[0]}')."
            )

        chunk_id = int(transitioned[0])
        suggested_speaker = transitioned[1]

        if approve:
            cur.execute(
                "UPDATE chunks SET speaker_name = %s WHERE id = %s",
                (suggested_speaker, chunk_id),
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


class RateLimitExceeded(Exception):
    def __init__(self, message: str, retry_after_seconds: int = 3600):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


def _increment_window(
    cur: psycopg.Cursor,
    bucket: str,
    client_hash: str,
    window_type: str,
) -> Tuple[int, int]:
    """Atomically increment a fixed-window counter and return (new_count, retry_after_seconds)."""
    if window_type == "15m":
        window_expr = "date_trunc('hour', NOW()) + INTERVAL '15 minutes' * FLOOR(EXTRACT(MINUTE FROM NOW()) / 15)"
        retry_expr = "GREATEST(30, CEIL(EXTRACT(EPOCH FROM (date_trunc('hour', NOW()) + INTERVAL '15 minutes' * (FLOOR(EXTRACT(MINUTE FROM NOW()) / 15) + 1) - NOW()))))"
    elif window_type == "1h":
        window_expr = "date_trunc('hour', NOW())"
        retry_expr = "GREATEST(60, CEIL(EXTRACT(EPOCH FROM (date_trunc('hour', NOW()) + INTERVAL '1 hour' - NOW()))))"
    else:
        window_expr = "date_trunc('day', NOW())"
        retry_expr = "GREATEST(60, CEIL(EXTRACT(EPOCH FROM (date_trunc('day', NOW()) + INTERVAL '1 day' - NOW()))))"

    cur.execute(
        f"""
        INSERT INTO rate_limit_windows (bucket, client_hash, window_type, window_start, request_count)
        VALUES (%s, %s, %s, {window_expr}, 1)
        ON CONFLICT (bucket, client_hash, window_type, window_start)
        DO UPDATE SET request_count = rate_limit_windows.request_count + 1
        RETURNING request_count, {retry_expr}
        """,
        (bucket, client_hash, window_type),
    )
    row = cur.fetchone()
    return int(row[0]), int(row[1])


def check_and_record_rate_limit(
    pool: ConnectionPool,
    bucket: str,
    client_hash: str,
    hourly_limit: int,
    daily_limit: Optional[int] = None,
    global_daily_limit: Optional[int] = None,
) -> None:
    """Atomic, TOCTOU-safe rate limiting + global daily circuit breaker in Neon."""
    label = "AI answer" if bucket == "rag" else "clip search"
    with pool.connection() as conn, conn.cursor() as cur:
        if global_daily_limit is not None:
            global_count, retry_secs = _increment_window(cur, bucket, "__global__", "24h")
            if global_count > global_daily_limit:
                conn.rollback()
                raise RateLimitExceeded(
                    "Daily archive capacity has been reached. Try Raw Clips mode or check back later.",
                    retry_after_seconds=retry_secs,
                )

        hourly_count, retry_1h = _increment_window(cur, bucket, client_hash, "1h")
        if hourly_count > hourly_limit:
            conn.rollback()
            raise RateLimitExceeded(
                f"Hourly {label} limit reached ({hourly_limit}/hour). Try Raw Clips mode or check back in {max(1, retry_1h // 60)} min.",
                retry_after_seconds=retry_1h,
            )

        if daily_limit is not None:
            daily_count, retry_24h = _increment_window(cur, bucket, client_hash, "24h")
            if daily_count > daily_limit:
                conn.rollback()
                raise RateLimitExceeded(
                    f"Daily {label} limit reached ({daily_limit}/day). Try Raw Clips mode or check back tomorrow.",
                    retry_after_seconds=retry_24h,
                )

        # Probabilistic cleanup (1 in 50 requests) using idx_rate_limit_windows_start
        if random.randint(1, 50) == 1:
            cur.execute(
                "DELETE FROM rate_limit_windows WHERE window_start < NOW() - INTERVAL '48 hours'"
            )
        conn.commit()


def check_admin_auth_lockout(
    pool: ConnectionPool,
    client_hash: str,
    max_failures_15m: int = 5,
) -> None:
    """Reject admin auth attempts if this client has exceeded the 15-minute failure cap."""
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT request_count
            FROM rate_limit_windows
            WHERE bucket = 'admin_auth'
              AND client_hash = %s
              AND window_type = '15m'
              AND window_start = date_trunc('hour', NOW()) + INTERVAL '15 minutes' * FLOOR(EXTRACT(MINUTE FROM NOW()) / 15)
            """,
            (client_hash,),
        )
        row = cur.fetchone()
        if row and int(row[0]) >= max_failures_15m:
            raise RateLimitExceeded(
                "Too many failed admin authentication attempts. Try again in 15 minutes.",
                retry_after_seconds=900,
            )


def record_admin_auth_failure(pool: ConnectionPool, client_hash: str) -> int:
    with pool.connection() as conn, conn.cursor() as cur:
        count, _ = _increment_window(cur, "admin_auth", client_hash, "15m")
        conn.commit()
        return count


def record_query_log(
    pool: ConnectionPool,
    mode: str,
    query_text: str,
    speaker_filter: Optional[str],
    episode_filter: Optional[str],
    result_count: int,
    latency_ms: int,
    status_code: int,
    client_hash: Optional[str],
    error_message: Optional[str] = None,
) -> None:
    """Persist a query log row in Neon for /admin analytics & error tracking."""
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO query_logs (
                mode,
                query_text,
                speaker_filter,
                episode_filter,
                result_count,
                latency_ms,
                status_code,
                error_message,
                client_hash
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                mode,
                query_text[:500],
                speaker_filter,
                episode_filter,
                result_count,
                max(0, latency_ms),
                status_code,
                error_message[:1000] if error_message else None,
                client_hash,
            ),
        )
        conn.commit()


def get_query_analytics(pool: ConnectionPool, days: int = 7) -> AnalyticsResponse:
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE created_at >= DATE_TRUNC('day', NOW())) AS queries_today,
                COUNT(DISTINCT client_hash) FILTER (WHERE created_at >= DATE_TRUNC('day', NOW())) AS users_today,
                COUNT(*) AS total_window,
                COUNT(*) FILTER (WHERE mode = 'rag') AS rag_window,
                COUNT(*) FILTER (WHERE mode = 'search') AS search_window,
                COUNT(*) FILTER (WHERE status_code >= 400) AS errors_window,
                COALESCE(ROUND(AVG(latency_ms)), 0) AS avg_latency_ms
            FROM query_logs
            WHERE created_at >= NOW() - make_interval(days => %s)
            """,
            (days,),
        )
        summary = cur.fetchone()

        cur.execute(
            """
            SELECT
                TO_CHAR(DATE_TRUNC('day', created_at), 'YYYY-MM-DD') AS day,
                COUNT(*) AS total_queries,
                COUNT(*) FILTER (WHERE mode = 'rag') AS rag_queries,
                COUNT(*) FILTER (WHERE mode = 'search') AS search_queries,
                COUNT(DISTINCT client_hash) AS unique_users,
                COUNT(*) FILTER (WHERE status_code >= 400) AS error_count,
                COALESCE(ROUND(AVG(latency_ms)), 0) AS avg_latency_ms
            FROM query_logs
            WHERE created_at >= NOW() - make_interval(days => %s)
            GROUP BY DATE_TRUNC('day', created_at)
            ORDER BY DATE_TRUNC('day', created_at) DESC
            """,
            (days,),
        )
        daily_rows = cur.fetchall()

        cur.execute(
            """
            SELECT
                id, mode, query_text, speaker_filter, episode_filter,
                result_count, latency_ms, status_code, error_message, created_at
            FROM query_logs
            ORDER BY created_at DESC
            LIMIT 25
            """
        )
        recent_rows = cur.fetchall()

        cur.execute(
            """
            SELECT
                id, mode, query_text, speaker_filter, episode_filter,
                result_count, latency_ms, status_code, error_message, created_at
            FROM query_logs
            WHERE status_code >= 400 OR error_message IS NOT NULL
            ORDER BY created_at DESC
            LIMIT 25
            """
        )
        error_rows = cur.fetchall()

    def _to_entry(row) -> QueryLogEntry:
        return QueryLogEntry(
            id=int(row[0]),
            mode=row[1],
            query_text=row[2],
            speaker_filter=row[3],
            episode_filter=row[4],
            result_count=int(row[5]),
            latency_ms=int(row[6]),
            status_code=int(row[7]),
            error_message=row[8],
            created_at=row[9],
        )

    return AnalyticsResponse(
        days=days,
        queries_today=int(summary[0] or 0),
        unique_users_today=int(summary[1] or 0),
        total_queries_window=int(summary[2] or 0),
        rag_queries_window=int(summary[3] or 0),
        search_queries_window=int(summary[4] or 0),
        error_count_window=int(summary[5] or 0),
        avg_latency_ms_window=int(summary[6] or 0),
        daily=[
            DailyQueryStat(
                day=r[0],
                total_queries=int(r[1]),
                rag_queries=int(r[2]),
                search_queries=int(r[3]),
                unique_users=int(r[4]),
                error_count=int(r[5]),
                avg_latency_ms=int(r[6]),
            )
            for r in daily_rows
        ],
        recent_queries=[_to_entry(r) for r in recent_rows],
        recent_errors=[_to_entry(r) for r in error_rows],
    )
