-- 001_init_pgvector_schema.sql
-- Neon PostgreSQL + pgvector schema for The Brilliantly Dumb Show RAG Pipeline.
-- Enforces Decoupled Relational Metadata: `text_content` holds pure spoken dialogue
-- (NO speaker prefixes) so `speaker_name` can be updated asynchronously via SQL
-- without re-embedding vectors.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS episodes (
    episode_id VARCHAR(32) PRIMARY KEY,
    title TEXT,
    youtube_url TEXT NOT NULL,
    duration_seconds DOUBLE PRECISION,
    published_at TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    episode_id VARCHAR(32) NOT NULL REFERENCES episodes(episode_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text_content TEXT NOT NULL,
    embedding vector(1536) NOT NULL,
    speaker_name VARCHAR(128) NOT NULL DEFAULT 'UNKNOWN',
    start_time DOUBLE PRECISION NOT NULL,
    end_time DOUBLE PRECISION NOT NULL,
    youtube_timestamp_url TEXT,
    split_reason VARCHAR(32) NOT NULL CHECK (split_reason IN ('semantic', 'max_tokens')),
    token_count INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (episode_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_episode_id ON chunks (episode_id);
CREATE INDEX IF NOT EXISTS idx_chunks_speaker_name ON chunks (speaker_name);
