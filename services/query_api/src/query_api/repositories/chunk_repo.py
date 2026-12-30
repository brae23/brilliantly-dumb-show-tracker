"""Vector similarity search and chunk speaker updates."""

from typing import List, Optional

from psycopg_pool import ConnectionPool

from query_api.exceptions import NotFoundError
from query_api.schemas import ChunkResult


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
        where_clauses.append("(1 - (c.embedding <=> %s::halfvec)) >= %s")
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
            1 - (c.embedding <=> %s::halfvec) AS similarity
        FROM chunks c
        LEFT JOIN episodes e ON e.episode_id = c.episode_id
        {where_sql}
        ORDER BY c.embedding <=> %s::halfvec ASC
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
        raise NotFoundError(f"Chunk {chunk_id} not found.")
    return updated
