"""Vector similarity search and chunk speaker updates."""

from typing import Any, List, Optional

from psycopg_pool import ConnectionPool

from query_api.exceptions import NotFoundError
from query_api.schemas import ChunkResult, SpeakerTurn


def _parse_turns(raw_turns: Any) -> Optional[List[SpeakerTurn]]:
    if not isinstance(raw_turns, list) or not raw_turns:
        return None
    parsed: List[SpeakerTurn] = []
    for item in raw_turns:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        speaker = str(item.get("speaker") or "UNKNOWN").strip() or "UNKNOWN"
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        parsed.append(SpeakerTurn(speaker=speaker, start=start, end=end, text=text))
    return parsed or None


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
            1 - (c.embedding <=> %s::halfvec) AS similarity,
            c.turns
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
            turns=_parse_turns(row[11]) if len(row) > 11 else None,
        )
        for row in rows
    ]


def update_chunk_speaker(
    pool: ConnectionPool,
    chunk_id: int,
    speaker_name: str,
) -> int:
    cleaned = speaker_name.strip()
    with pool.connection() as conn, conn.cursor() as cur:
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
            (cleaned, cleaned, chunk_id),
        )
        updated = cur.rowcount
        conn.commit()
    if updated == 0:
        raise NotFoundError(f"Chunk {chunk_id} not found.")
    return updated
