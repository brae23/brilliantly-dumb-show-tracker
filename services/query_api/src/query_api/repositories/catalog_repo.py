"""Episode and speaker catalog queries."""

from typing import List, Tuple

from psycopg_pool import ConnectionPool

from query_api.schemas import EpisodeSummary, SpeakerSummary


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
