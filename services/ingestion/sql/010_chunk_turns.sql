-- 010_chunk_turns.sql
-- Store merged per-speaker dialogue turns alongside each chunk so the UI and RAG
-- prompt can attribute lines to individual speakers without re-embedding vectors.
--
-- Schema of each element in `turns` JSONB array:
--   {"speaker": "Joey Coldcuts", "start": 502.1, "end": 567.3, "text": "..."}
--
-- Nullable for backwards compatibility with rows loaded before this migration.

ALTER TABLE chunks
ADD COLUMN IF NOT EXISTS turns JSONB;
