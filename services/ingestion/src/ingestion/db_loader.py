"""Embed locked HybridSemanticChunker chunks and load them into Neon PostgreSQL (pgvector).

Usage:
  cd services/ingestion
  $env:DATABASE_URL = "postgresql://user:pass@ep-xxx.us-east-2.aws.neon.tech/neondb?sslmode=require"
  $env:OPENAI_API_KEY = "sk-..."
  uv run load-db --init-schema --create-hnsw-index
"""

import argparse
import json
import math
import os
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector

from ingestion.chunker import HybridSemanticChunker

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SAMPLES_DIR = REPO_ROOT / "data" / "samples"
SQL_DIR = Path(__file__).resolve().parents[2] / "sql"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 500


def _load_env_file(env_path: Path) -> None:
    """Load key=value pairs from a local env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _embed_texts(
    client: OpenAI,
    texts: List[str],
    model: str = EMBEDDING_MODEL,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> List[List[float]]:
    embeddings: List[List[float]] = []
    total_batches = math.ceil(len(texts) / batch_size)
    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = start + batch_size
        batch = texts[start:end]
        print(
            f"  Embedding chunk batch {batch_idx + 1}/{total_batches} "
            f"({len(batch)} chunks) with {model}..."
        )
        response = client.embeddings.create(model=model, input=batch)
        embeddings.extend(item.embedding for item in response.data)
    return embeddings


def init_schema(conn: psycopg.Connection) -> None:
    sql_files = [
        "001_init_pgvector_schema.sql",
        "003_speaker_corrections.sql",
        "004_rate_limits.sql",
        "005_query_logs.sql",
        "006_security_hardening.sql",
        "007_query_log_details.sql",
        "008_speaker_name_constraints.sql",
        "010_chunk_turns.sql",
    ]
    with conn.cursor() as cur:
        for fname in sql_files:
            cur.execute((SQL_DIR / fname).read_text(encoding="utf-8"))
    conn.commit()
    print(f"Initialized pgvector schema ({', '.join(sql_files)}).")


def create_hnsw_index(conn: psycopg.Connection) -> None:
    index_sql = (SQL_DIR / "002_create_hnsw_index.sql").read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(index_sql)
    conn.commit()
    print("Created HNSW vector index (idx_chunks_embedding_hnsw).")


_TITLE_WHITESPACE_RE = re.compile(r"\s+")
_TITLE_DISALLOWED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co"})
_MAX_EPISODE_TITLE_LEN = 200


def _sanitize_episode_title(raw: Optional[str]) -> Optional[str]:
    """Strip invisible/control characters and angle brackets from external YouTube titles."""
    if not raw:
        return None
    normalized = unicodedata.normalize("NFKC", str(raw))
    cleaned = "".join(
        ch
        for ch in normalized
        if unicodedata.category(ch) not in _TITLE_DISALLOWED_CATEGORIES and ch not in "<>"
    )
    cleaned = _TITLE_WHITESPACE_RE.sub(" ", cleaned).strip()[:_MAX_EPISODE_TITLE_LEN]
    return cleaned or None


def fetch_youtube_title(episode_id: str, timeout: float = 5.0) -> Optional[str]:
    """Fetch the YouTube video title via YouTube's public oEmbed endpoint."""
    watch_url = f"https://www.youtube.com/watch?v={episode_id}"
    oembed_url = (
        "https://www.youtube.com/oembed?"
        + urllib.parse.urlencode({"url": watch_url, "format": "json"})
    )
    try:
        with urllib.request.urlopen(oembed_url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return _sanitize_episode_title(data.get("title", ""))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def backfill_episode_titles(conn: psycopg.Connection) -> int:
    """Populate episodes.title via YouTube oEmbed for any rows where title IS NULL."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT episode_id FROM episodes WHERE title IS NULL OR TRIM(title) = '' ORDER BY episode_id"
        )
        episode_ids = [row[0] for row in cur.fetchall()]

    if not episode_ids:
        print("All episodes already have titles.")
        return 0

    updated = 0
    with conn.cursor() as cur:
        for ep_id in episode_ids:
            title = fetch_youtube_title(ep_id)
            if title:
                cur.execute(
                    "UPDATE episodes SET title = %s WHERE episode_id = %s",
                    (title, ep_id),
                )
                updated += 1
                print(f"  Updated {ep_id} -> {title}")
            else:
                print(f"  Could not fetch title for {ep_id}")
    conn.commit()
    return updated


def load_episode_json(
    conn: psycopg.Connection,
    json_path: Path,
    chunker: HybridSemanticChunker,
    openai_client: OpenAI,
    overwrite: bool = False,
) -> int:
    episode_id = json_path.stem
    youtube_url = f"https://www.youtube.com/watch?v={episode_id}"

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM chunks WHERE episode_id = %s", (episode_id,))
        existing_count = cur.fetchone()[0]
        if existing_count > 0 and not overwrite:
            print(
                f"Skipping episode {episode_id}: already has {existing_count} chunks "
                "(use --overwrite to reload)."
            )
            return 0

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    segments = [s for s in payload.get("segments", []) if s.get("text", "").strip()]
    if not segments:
        print(f"Skipping episode {episode_id}: no non-empty segments found.")
        return 0

    duration_seconds = float(segments[-1].get("end") or 0.0)
    title = _sanitize_episode_title(payload.get("title")) or fetch_youtube_title(episode_id)
    published_at = payload.get("published_at")
    print(f"\nProcessing episode {episode_id} ({len(segments)} segments, {duration_seconds:.1f}s)...")

    chunks = chunker.chunk_transcript(
        sentences=segments,
        episode_id=episode_id,
        youtube_base_url=youtube_url,
    )
    print(f"  Created {len(chunks)} chunks with locked HybridSemanticChunker defaults.")

    chunk_texts = [c["text_content"] for c in chunks]
    chunk_embeddings = _embed_texts(openai_client, chunk_texts)

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO episodes (episode_id, title, youtube_url, duration_seconds, published_at)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (episode_id) DO UPDATE
                SET title = COALESCE(EXCLUDED.title, episodes.title),
                    youtube_url = EXCLUDED.youtube_url,
                    duration_seconds = EXCLUDED.duration_seconds,
                    published_at = COALESCE(EXCLUDED.published_at, episodes.published_at),
                    ingested_at = NOW()
            """,
            (episode_id, title, youtube_url, duration_seconds, published_at),
        )

        if overwrite:
            cur.execute("DELETE FROM chunks WHERE episode_id = %s", (episode_id,))

        rows = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, chunk_embeddings)):
            meta = chunk["metadata"]
            text_content = chunk["text_content"]
            turns_json = json.dumps(chunk["turns"], ensure_ascii=False) if chunk.get("turns") else None
            rows.append(
                (
                    episode_id,
                    idx,
                    text_content,
                    embedding,
                    meta.get("speaker_name", "UNKNOWN"),
                    float(meta["start_time"]),
                    float(meta["end_time"]),
                    meta.get("youtube_timestamp_url"),
                    meta.get("split_reason", "semantic"),
                    chunker._count_tokens(text_content),
                    turns_json,
                )
            )

        cur.executemany(
            """
            INSERT INTO chunks (
                episode_id,
                chunk_index,
                text_content,
                embedding,
                speaker_name,
                start_time,
                end_time,
                youtube_timestamp_url,
                split_reason,
                token_count,
                turns
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (episode_id, chunk_index) DO UPDATE
                SET text_content = EXCLUDED.text_content,
                    embedding = EXCLUDED.embedding,
                    speaker_name = EXCLUDED.speaker_name,
                    start_time = EXCLUDED.start_time,
                    end_time = EXCLUDED.end_time,
                    youtube_timestamp_url = EXCLUDED.youtube_timestamp_url,
                    split_reason = EXCLUDED.split_reason,
                    token_count = EXCLUDED.token_count,
                    turns = EXCLUDED.turns
            """,
            rows,
        )

    conn.commit()
    print(f"  Loaded {len(rows)} chunks for episode {episode_id} into PostgreSQL.")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chunk, embed, and load WhisperX transcript JSONs into Neon pgvector."
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=DEFAULT_SAMPLES_DIR,
        help=f"Directory containing raw WhisperX transcript JSONs (default: {DEFAULT_SAMPLES_DIR})",
    )
    parser.add_argument(
        "--init-schema",
        action="store_true",
        help="Run 001_init_pgvector_schema.sql before loading chunks",
    )
    parser.add_argument(
        "--create-hnsw-index",
        action="store_true",
        help="Run 002_create_hnsw_index.sql post-load",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing chunks if an episode is already present in DB",
    )
    parser.add_argument(
        "--backfill-titles",
        action="store_true",
        help="Backfill missing YouTube titles in episodes table via oEmbed and exit",
    )
    args = parser.parse_args()

    _load_env_file(REPO_ROOT / ".env.local")

    database_url: Optional[str] = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError(
            "PostgreSQL connection string is required. Set DATABASE_URL in environment or .env.local."
        )

    if args.backfill_titles:
        with psycopg.connect(database_url) as conn:
            count = backfill_episode_titles(conn)
        print(f"\nDone! Backfilled titles for {count} episode(s).")
        return

    samples_dir = args.samples_dir.resolve()
    json_files = sorted(samples_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No transcript JSON files found in {samples_dir}")

    openai_client = OpenAI()
    chunker = HybridSemanticChunker(openai_client=openai_client)

    with psycopg.connect(database_url) as conn:
        if args.init_schema:
            init_schema(conn)
        register_vector(conn)

        total_loaded = 0
        for json_path in json_files:
            total_loaded += load_episode_json(
                conn=conn,
                json_path=json_path,
                chunker=chunker,
                openai_client=openai_client,
                overwrite=args.overwrite,
            )

        if args.create_hnsw_index:
            create_hnsw_index(conn)

    print(f"\nDone! Total chunks loaded: {total_loaded}")


if __name__ == "__main__":
    main()
