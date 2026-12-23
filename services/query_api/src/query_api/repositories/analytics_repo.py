"""Query logging and /admin analytics repository."""

from typing import Optional

from psycopg_pool import ConnectionPool

from query_api.schemas import AnalyticsResponse, DailyQueryStat, QueryLogEntry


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
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO query_logs (
                mode, query_text, speaker_filter, episode_filter,
                result_count, latency_ms, status_code, error_message, client_hash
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


def _row_to_log_entry(row) -> QueryLogEntry:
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
            SELECT id, mode, query_text, speaker_filter, episode_filter,
                   result_count, latency_ms, status_code, error_message, created_at
            FROM query_logs
            ORDER BY created_at DESC
            LIMIT 25
            """
        )
        recent_rows = cur.fetchall()

        cur.execute(
            """
            SELECT id, mode, query_text, speaker_filter, episode_filter,
                   result_count, latency_ms, status_code, error_message, created_at
            FROM query_logs
            WHERE status_code >= 400 OR error_message IS NOT NULL
            ORDER BY created_at DESC
            LIMIT 25
            """
        )
        error_rows = cur.fetchall()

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
        recent_queries=[_row_to_log_entry(r) for r in recent_rows],
        recent_errors=[_row_to_log_entry(r) for r in error_rows],
    )
