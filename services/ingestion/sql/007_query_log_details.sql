-- 007_query_log_details.sql
-- Enrich query_logs with user attribution, origin metadata (IP/country/UA), and TTFT latency.

ALTER TABLE query_logs
    ADD COLUMN IF NOT EXISTS user_id TEXT,
    ADD COLUMN IF NOT EXISTS client_ip VARCHAR(64),
    ADD COLUMN IF NOT EXISTS client_country VARCHAR(8),
    ADD COLUMN IF NOT EXISTS user_agent VARCHAR(255),
    ADD COLUMN IF NOT EXISTS ttft_ms INTEGER;

CREATE INDEX IF NOT EXISTS idx_query_logs_user_id
    ON query_logs (user_id, created_at DESC);
