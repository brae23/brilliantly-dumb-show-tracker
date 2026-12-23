-- 006_security_hardening.sql
-- 1. Atomic fixed-window rate-limit counter table (eliminates TOCTOU race conditions
--    and per-request full-table DELETEs under concurrent AWS Lambda invocations).
-- 2. Partial unique index on speaker_corrections preventing duplicate pending reports
--    from the same reporter on the same chunk.

CREATE TABLE IF NOT EXISTS rate_limit_windows (
    bucket VARCHAR(32) NOT NULL,
    client_hash VARCHAR(64) NOT NULL,
    window_type VARCHAR(16) NOT NULL CHECK (window_type IN ('15m', '1h', '24h')),
    window_start TIMESTAMPTZ NOT NULL,
    request_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (bucket, client_hash, window_type, window_start)
);

CREATE INDEX IF NOT EXISTS idx_rate_limit_windows_start
    ON rate_limit_windows (window_start);

CREATE UNIQUE INDEX IF NOT EXISTS idx_speaker_corrections_pending_unique
    ON speaker_corrections (chunk_id, reporter_hash)
    WHERE status = 'pending' AND reporter_hash IS NOT NULL;
