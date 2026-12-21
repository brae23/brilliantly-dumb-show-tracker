-- 003_speaker_corrections.sql
-- Community-submitted speaker correction queue with admin review (Option 2A).

CREATE TABLE IF NOT EXISTS speaker_corrections (
    id BIGSERIAL PRIMARY KEY,
    chunk_id BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    current_speaker VARCHAR(128) NOT NULL,
    suggested_speaker VARCHAR(128) NOT NULL,
    reason TEXT,
    reporter_hash VARCHAR(64),
    status VARCHAR(24) NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    reviewed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_speaker_corrections_status
    ON speaker_corrections (status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_speaker_corrections_chunk_id
    ON speaker_corrections (chunk_id);
