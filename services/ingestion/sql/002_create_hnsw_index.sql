-- 002_create_hnsw_index.sql
-- Run post-load after bulk backfills so HNSW graph construction is fast and balanced.

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks
    USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64);
