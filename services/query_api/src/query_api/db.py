"""Neon PostgreSQL + pgvector connection pool and query helpers."""

from typing import List, Optional, Tuple

from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from query_api.schemas import ChunkResult, EpisodeSummary, SpeakerSummary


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


def list_speakers(pool: ConnectionPool) -> List[SpeakerSummary]:
    with pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                speaker_name,
                COUNT(*) AS chunk_count,
                COUNT(DISTINCT episode_id) AS episode_count
            FROM chunks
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
        where_clauses.append("LOWER(speaker_name) = LOWER(%s)")
        filter_params.append(speaker_name.strip())
    if episode_id:
        where_clauses.append("episode_id = %s")
        filter_params.append(episode_id.strip())
    if min_similarity is not None:
        where_clauses.append("(1 - (embedding <=> %s::vector)) >= %s")
        filter_params.extend([query_embedding, min_similarity])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    sql = f"""
        SELECT
            id,
            episode_id,
            chunk_index,
            speaker_name,
            text_content,
            start_time,
            end_time,
            youtube_timestamp_url,
            token_count,
            1 - (embedding <=> %s::vector) AS similarity
        FROM chunks
        {where_sql}
        ORDER BY embedding <=> %s::vector ASC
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
            chunk_index=int(row[2]),
            speaker_name=row[3],
            text_content=row[4],
            start_time=float(row[5]),
            end_time=float(row[6]),
            youtube_timestamp_url=row[7],
            token_count=int(row[8]),
            similarity=round(float(row[9]), 4),
        )
        for row in rows
    ]
