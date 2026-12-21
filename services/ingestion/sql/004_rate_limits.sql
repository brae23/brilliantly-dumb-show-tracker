-- 004_rate_limits.sql
-- Serverless-safe sliding-window rate limiting & global daily circuit breaker in Neon.

CREATE TABLE IF NOT EXISTS api_rate_limits (
    id BIGSERIAL PRIMARY KEY,
    bucket VARCHAR(24) NOT NULL CHECK (bucket IN ('rag', 'search')),
    client_hash VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_api_rate_limits_bucket_client_time
    ON api_rate_limits (bucket, client_hash, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_api_rate_limits_bucket_time
    ON api_rate_limits (bucket, created_at DESC);
