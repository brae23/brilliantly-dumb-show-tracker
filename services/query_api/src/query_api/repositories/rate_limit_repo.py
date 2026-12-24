"""Atomic Postgres fixed-window rate limiter & admin brute-force lockout."""

import random
from typing import Optional, Tuple

import psycopg
from psycopg_pool import ConnectionPool

from query_api.exceptions import RateLimitExceeded


def _increment_window(
    cur: psycopg.Cursor,
    bucket: str,
    client_hash: str,
    window_type: str,
) -> Tuple[int, int]:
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


def get_user_quota_usage(pool: ConnectionPool, client_hash: str) -> Tuple[int, int, int]:
    """Return (rag_hourly_used, rag_daily_used, search_hourly_used) for the current windows."""
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT bucket, window_type, request_count
            FROM rate_limit_windows
            WHERE client_hash = %s
              AND (
                (bucket = 'rag' AND window_type = '1h' AND window_start = date_trunc('hour', NOW()))
                OR (bucket = 'rag' AND window_type = '24h' AND window_start = date_trunc('day', NOW()))
                OR (bucket = 'search' AND window_type = '1h' AND window_start = date_trunc('hour', NOW()))
              )
            """,
            (client_hash,),
        )
        rows = cur.fetchall()

    rag_1h = 0
    rag_24h = 0
    search_1h = 0
    for bucket, window_type, count in rows:
        if bucket == "rag" and window_type == "1h":
            rag_1h = int(count)
        elif bucket == "rag" and window_type == "24h":
            rag_24h = int(count)
        elif bucket == "search" and window_type == "1h":
            search_1h = int(count)
    return rag_1h, rag_24h, search_1h
