"""Database-backed RBAC, user profile, and ban management against neon_auth."user"."""

from typing import Optional, Tuple

from psycopg_pool import ConnectionPool

from query_api.exceptions import ConflictError, NotFoundError
from query_api.schemas import AdminUserProfile


def is_user_admin(pool: ConnectionPool, user_id: str) -> bool:
    """Return True iff user_id exists in neon_auth."user" with role='admin',
    emailVerified=true, and banned=false. Zero hardcoded emails or IDs in app code."""
    if not user_id:
        return False
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT 1
            FROM neon_auth."user"
            WHERE id::text = %s
              AND LOWER(COALESCE(role, '')) = 'admin'
              AND COALESCE("emailVerified", FALSE) = TRUE
              AND COALESCE(banned, FALSE) = FALSE
            LIMIT 1
            """,
            (user_id,),
        )
        return cur.fetchone() is not None


def get_user_ban_status(pool: ConnectionPool, user_id: str) -> Tuple[bool, Optional[str]]:
    """Return (is_banned, ban_reason) for a Neon Auth user."""
    if not user_id:
        return False, None
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT COALESCE(banned, FALSE), "banReason"
            FROM neon_auth."user"
            WHERE id::text = %s
            LIMIT 1
            """,
            (user_id,),
        )
        row = cur.fetchone()
        if not row:
            return False, None
        return bool(row[0]), row[1]


def get_user_profile(pool: ConnectionPool, user_id: str) -> AdminUserProfile:
    """Fetch Neon Auth user details + query_logs summary for the admin profile modal."""
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id::text, name, email, COALESCE(role, 'user'), COALESCE(banned, FALSE),
                   "banReason", "createdAt"
            FROM neon_auth."user"
            WHERE id::text = %s
            LIMIT 1
            """,
            (user_id,),
        )
        user_row = cur.fetchone()
        if not user_row:
            raise NotFoundError(f"User {user_id} not found.")

        cur.execute(
            """
            SELECT
                COUNT(*) AS total_queries,
                COUNT(*) FILTER (WHERE created_at >= NOW() - INTERVAL '24 hours') AS queries_24h,
                MAX(created_at) AS last_query_at
            FROM query_logs
            WHERE user_id = %s
            """,
            (user_id,),
        )
        stats_row = cur.fetchone()

        cur.execute(
            """
            SELECT client_ip, client_country
            FROM query_logs
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (user_id,),
        )
        last_origin = cur.fetchone()

    return AdminUserProfile(
        id=user_row[0],
        name=user_row[1],
        email=user_row[2],
        role=user_row[3],
        banned=bool(user_row[4]),
        ban_reason=user_row[5],
        created_at=user_row[6],
        total_queries=int(stats_row[0] or 0) if stats_row else 0,
        queries_last_24h=int(stats_row[1] or 0) if stats_row else 0,
        last_query_at=stats_row[2] if stats_row else None,
        last_ip=last_origin[0] if last_origin else None,
        last_country=last_origin[1] if last_origin else None,
    )


def set_user_ban_status(
    pool: ConnectionPool,
    user_id: str,
    banned: bool,
    ban_reason: Optional[str] = None,
) -> AdminUserProfile:
    """Ban or unban a non-admin user in neon_auth."user"."""
    cleaned_reason = (ban_reason or "").strip()[:500] or None
    if not banned:
        cleaned_reason = None

    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT COALESCE(role, 'user')
            FROM neon_auth."user"
            WHERE id::text = %s
            LIMIT 1
            """,
            (user_id,),
        )
        row = cur.fetchone()
        if not row:
            raise NotFoundError(f"User {user_id} not found.")
        if banned and str(row[0]).lower() == "admin":
            raise ConflictError("Admin accounts cannot be banned.")

        cur.execute(
            """
            UPDATE neon_auth."user"
            SET banned = %s,
                "banReason" = %s,
                "updatedAt" = NOW()
            WHERE id::text = %s
            """,
            (banned, cleaned_reason, user_id),
        )
        conn.commit()

    return get_user_profile(pool, user_id)
