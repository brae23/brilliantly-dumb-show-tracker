-- 009_halfvec_embeddings.sql
-- Convert 32-bit vector(1536) embeddings to 16-bit halfvec(1536) to cut Neon storage
-- and HNSW index size in half with <0.1% cosine similarity delta.

DROP INDEX IF EXISTS idx_chunks_embedding_hnsw;

ALTER TABLE chunks
    ALTER COLUMN embedding TYPE halfvec(1536)
    USING embedding::halfvec(1536);

CREATE INDEX idx_chunks_embedding_hnsw
    ON chunks
    USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64);

ANALYZE chunks;
