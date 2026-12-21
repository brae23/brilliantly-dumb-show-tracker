-- 005_query_logs.sql
-- Query volume, latency, unique daily searchers, and error tracking in Neon.

CREATE TABLE IF NOT EXISTS query_logs (
    id BIGSERIAL PRIMARY KEY,
    mode VARCHAR(24) NOT NULL CHECK (mode IN ('rag', 'search')),
    query_text TEXT NOT NULL,
    speaker_filter VARCHAR(128),
    episode_filter VARCHAR(32),
    result_count INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    status_code INTEGER NOT NULL DEFAULT 200,
    error_message TEXT,
    client_hash VARCHAR(64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created_at
    ON query_logs (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_query_logs_status_created
    ON query_logs (status_code, created_at DESC);
