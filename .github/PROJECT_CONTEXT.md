# SYSTEM CONTEXT: The Brilliantly Dumb Show - Podcast RAG Pipeline

## 1. High-Level Overview
* **Goal:** Automated RAG pipeline for podcast archives (YouTube audio -> WhisperX -> pgvector -> LLM search).
* **Architecture:** Monorepo with static Astro frontend, FastAPI Query API, Fargate ingestion, and Terraform IaC.
* **Current Execution Mode:** Local development mode (running scripts via Python/`uv` directly; Docker not yet configured).

## 2. Tech Stack & Monorepo Structure
* **Monorepo Layout:**
  * `services/ingestion/`: WhisperX ASR, Pyannote diarization, semantic chunking scripts.
  * `services/query_api/`: FastAPI service handling vector similarity queries and LLM prompt generation.
  * `apps/web/`: Astro static frontend (SSG) hosted on AWS S3 + CloudFront.
  * `infrastructure/`: Terraform IaC for provisioning RDS PostgreSQL (pgvector), ECS Fargate, S3, CloudFront, Lambda, and IAM.
* **Environment & Package Management:** Python 3.11+, managed strictly via `uv` (`uv run`, `pyproject.toml`).
* **Models & APIs:**
  * ASR/Diarization: WhisperX (`large-v2`, CUDA `float16` on local RTX 4060 via `torch==2.5.1+cu121`, `ctranslate2==4.9.2` cuDNN 9) + Pyannote (`pyannote-audio==3.3.2`).
  * Embeddings: OpenAI `text-embedding-3-small` (1536-dim).
  * LLM Inference: OpenAI `gpt-4o-mini` (RAG generation & speaker identity resolution).
  * Database: Neon PostgreSQL + `pgvector` extension (HNSW index post-load).

## 3. Data & Schema Standards
* **Local Raw Staging:** Raw WhisperX output saved as JSON in `/data/samples/` to decouple transcription from chunking iterations.
* **Chunking Strategy (Locked via Sample & Lock Sweep):** `HybridSemanticChunker` (`window_size=2`, `breakpoint_percentile=95.0`, `max_tokens=400`).
  * Verified across 3 Golden Sample episodes (~4.2h, 4,944 segments): **79.0% Semantic Split Ratio**, **192.2 avg tokens/chunk** (~314 chunks total).
* **Database Schema Layout:**
  * `episodes`: `episode_id` (YouTube ID PK), `title`, `youtube_url`, `duration_seconds`, `published_at`, `ingested_at`.
  * `chunks`: `id`, `episode_id` (FK), `chunk_index`, `text_content` (pure spoken dialogue, NO speaker tags), `embedding` (`vector(1536)`), `speaker_name` (relational `VARCHAR`), `start_time`, `end_time`, `youtube_timestamp_url`, `split_reason`, `token_count`.

## 4. Key Architectural Decisions (DO NOT OVERRIDE)
1. **Decoupled Relational Metadata:** Spoken dialogue is embedded without speaker prefixes. Speaker names are stored in separate relational columns to allow async SQL updates without re-embedding text vectors.
2. **2-Stage Backfill Strategy:** Test parameters and run sweeps on local raw JSONs (*Sample & Lock*) prior to running the full production archive backfill.
3. **Frontend Architecture:** Astro (Static Site Generation / SSG) deployed to S3/CloudFront. Zero egress/bandwidth costs under expected volume (< 150k monthly requests).

## 5. Current State & Active Focus
* **Status:** Local dev mode (no Docker setup yet). Python env managed with `uv` on Windows + RTX 4060 CUDA (`cu121`).
* **Completed:**
  * Local RTX 4060 GPU WhisperX + Pyannote transcription/alignment/diarization pipeline (`uv run ingestion`).
  * Generated 3 Golden Sample JSONs in `data/samples/` (`9J3Ro9_JmWc`, `JOGp33CG9Sc`, `_1w58cGEWXE`).
  * Completed `HybridSemanticChunker` parameter sweeps (`data/sweep_results.json`, `data/sweep_results_v2.json`) and locked `window_size=2`, `breakpoint_percentile=95.0`, `max_tokens=400` (79.0% Semantic Split Ratio, 192.2 avg tokens).
  * Created Neon `pgvector` SQL schema (`services/ingestion/sql/`), embed-and-load CLI (`uv run load-db`), and async speaker identity resolver (`uv run resolve-speakers`).
  * Provisioned Neon PostgreSQL (`steep-mode-82578685`), loaded all 3 Golden Samples (314 chunks, HNSW index active), and resolved 97.1% of speaker labels via SQL `UPDATE` without re-embedding.
  * Built and verified `services/query_api/` (FastAPI + `psycopg_pool` + `pgvector` + `gpt-4o-mini` RAG with `/health`, `/episodes`, `/speakers`, `/search`, `/query`, and SSE `/query/stream`).
  * Built `apps/web/` (Astro SSG Minimalist Studio frontend with Light/Dark mode, SSE streaming answers, clickable citations, filtered resolved speakers, and YouTube episode titles).
  * Backfilled YouTube episode titles into Neon via oEmbed (`load-db --backfill-titles`).
  * Updated `HybridSemanticChunker` to assign `speaker_name` by dominant speaker (most spoken words), and added Option 2A community speaker corrections (`speaker_corrections` table, `POST /chunks/{id}/suggest-speaker`, admin-gated `/admin/corrections` review endpoints, inline `"Wrong speaker?"` popover, and `/admin` review queue page).
* **Active Focus:** Stage 2 production archive backfill across the full YouTube podcast catalog, followed by Docker containerization and `infrastructure/` Terraform IaC (AWS S3 + CloudFront for Astro SSG, Fargate/API deployment).