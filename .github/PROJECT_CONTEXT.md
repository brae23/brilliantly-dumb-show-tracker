# SYSTEM CONTEXT: The Brilliantly Dumb Show - Podcast RAG Pipeline

## 1. High-Level Overview
* **Goal:** Automated RAG pipeline for podcast archives (YouTube audio -> WhisperX -> pgvector -> LLM search).
* **Architecture:** Monorepo with static Astro SSG frontend + `/api/*` edge proxy (Cloudflare Pages), serverless FastAPI Query API (AWS Lambda Container + Function URL `RESPONSE_STREAM`), Neon PostgreSQL (`pgvector`), local RTX 4060 / optional AWS Batch GPU Spot ingestion, and Terraform IaC.
* **Current Execution Mode:** Local development verified end-to-end; Docker (`services/query_api/Dockerfile`) and Terraform IaC (`infrastructure/`) authored and ready for first AWS deployment.

## 2. Tech Stack & Monorepo Structure
* **Monorepo Layout:**
  * `services/ingestion/`: WhisperX ASR, Pyannote diarization, semantic chunking scripts.
  * `services/query_api/`: FastAPI service handling vector similarity queries, SSE streaming RAG answers, and speaker correction review APIs (deployed as an AWS Lambda Container Image via AWS Lambda Web Adapter).
  * `apps/web/`: Astro static frontend (SSG) hosted on Cloudflare Pages (`$0/mo`), with `functions/api/[[path]].ts` streaming `/api/*` to AWS Lambda (`X-Origin-Verify` + `CF-Connecting-IP`) and `public/_headers` enforcing CSP/HSTS.
  * `infrastructure/`: Terraform IaC for provisioning ECR, AWS Lambda (`RESPONSE_STREAM` Function URL), SSM Parameter Store IAM read permissions, and CloudWatch Logs.
* **Environment & Package Management:** Python 3.11+, managed strictly via `uv` (`uv run`, `pyproject.toml`).
* **Models & APIs:**
  * ASR/Diarization: WhisperX (`large-v2`, CUDA `float16` on local RTX 4060 via `torch==2.5.1+cu121`, `ctranslate2==4.9.2` cuDNN 9) + Pyannote (`pyannote-audio==3.3.2`).
  * Embeddings: OpenAI `text-embedding-3-small` (1536-dim).
  * LLM Inference: OpenAI `gpt-4o-mini` (RAG generation / SSE streaming) & `gpt-4o` (async speaker identity resolution).
  * Database: Neon PostgreSQL + `pgvector` extension (HNSW index post-load).

## 3. Data & Schema Standards
* **Local Raw Staging:** Raw WhisperX output saved as JSON in `/data/samples/` to decouple transcription from chunking iterations.
* **Chunking Strategy (Locked via Sample & Lock Sweep):** `HybridSemanticChunker` (`window_size=2`, `breakpoint_percentile=95.0`, `max_tokens=400`).
  * Verified across 3 Golden Sample episodes (~4.2h, 4,944 segments): **79.0% Semantic Split Ratio**, **192.2 avg tokens/chunk** (~314 chunks total).
* **Database Schema Layout:**
  * `episodes`: `episode_id` (YouTube ID PK), `title`, `youtube_url`, `duration_seconds`, `published_at`, `ingested_at`.
  * `chunks`: `id`, `episode_id` (FK), `chunk_index`, `text_content` (pure spoken dialogue, NO speaker tags), `embedding` (`vector(1536)`), `speaker_name` (dominant speaker by word count, relational `VARCHAR`), `start_time`, `end_time`, `youtube_timestamp_url`, `split_reason`, `token_count`.
  * `speaker_corrections`: `id`, `chunk_id` (FK), `current_speaker`, `suggested_speaker`, `reason`, `reporter_hash`, `status` (`pending`/`approved`/`rejected`), `created_at`, `reviewed_at`.

## 4. Key Architectural Decisions (DO NOT OVERRIDE)
1. **Decoupled Relational Metadata:** Spoken dialogue is embedded without speaker prefixes. Speaker names are stored in separate relational columns to allow async SQL updates without re-embedding text vectors.
2. **2-Stage Backfill Strategy:** Test parameters and run sweeps on local raw JSONs (*Sample & Lock*) prior to running the full production archive backfill.
3. **Frontend Architecture:** Astro (Static Site Generation / SSG) deployed on Cloudflare Pages ($0/mo, Git auto-deploys, unlimited static bandwidth, free edge WAF) with a Pages Function (`functions/api/[[path]].ts`) streaming `/api/*` to AWS Lambda.
4. **Serverless Query API (AWS Lambda over ECS Fargate):** `services/query_api/` runs as an AWS Lambda Container Image with AWS Lambda Web Adapter and a `RESPONSE_STREAM` Function URL proxied behind Cloudflare Pages `/api/*` (~$0–$1/mo vs ~$26–$30/mo for ALB + Fargate, with native SSE streaming and zero mixed-content/CORS issues).
5. **GPU Ingestion Strategy:** Standard ECS Fargate lacks GPUs; run Stage 2 backfill either locally on the RTX 4060 ($0 compute, residential IP avoids YouTube bot blocks) or via AWS Batch GPU Spot (`g4dn.xlarge`/`g5.xlarge`) reading staged audio from S3.

## 5. Current State & Active Focus
* **Status:** Local end-to-end stack verified; Docker + Serverless AWS Terraform IaC authored locally (uncommitted, pending `terraform init` / `docker build` validation).
* **Completed:**
  * Local RTX 4060 GPU WhisperX + Pyannote transcription/alignment/diarization pipeline (`uv run ingestion`).
  * Generated 3 Golden Sample JSONs in `data/samples/` (`9J3Ro9_JmWc`, `JOGp33CG9Sc`, `_1w58cGEWXE`).
  * Completed `HybridSemanticChunker` parameter sweeps (`data/sweep_results.json`, `data/sweep_results_v2.json`) and locked `window_size=2`, `breakpoint_percentile=95.0`, `max_tokens=400` (79.0% Semantic Split Ratio, 192.2 avg tokens).
  * Created Neon `pgvector` SQL schema (`services/ingestion/sql/`), embed-and-load CLI (`uv run load-db`), and async speaker identity resolver (`uv run resolve-speakers`).
  * Provisioned Neon PostgreSQL, loaded all 3 Golden Samples (314 chunks, HNSW index active), and resolved 97.1% of speaker labels via SQL `UPDATE` without re-embedding.
  * Built and verified `services/query_api/` (FastAPI + `psycopg_pool` + `pgvector` + `gpt-4o-mini` RAG with `/health`, `/episodes`, `/speakers`, `/search`, `/query`, and SSE `/query/stream`).
  * Built `apps/web/` (Astro SSG Minimalist Studio frontend with Light/Dark mode, SSE streaming answers, clickable citations, filtered resolved speakers, and YouTube episode titles).
  * Backfilled YouTube episode titles into Neon via oEmbed (`load-db --backfill-titles`).
  * Updated `HybridSemanticChunker` to assign `speaker_name` by dominant speaker (most spoken words), and added Option 2A community speaker corrections (`speaker_corrections` table, `POST /chunks/{id}/suggest-speaker`, admin-gated `/admin/corrections` review endpoints, inline `"Wrong speaker?"` popover, and `/admin` review queue page).
  * Authored `services/query_api/Dockerfile` (multi-stage `uv` + AWS Lambda Web Adapter) and `infrastructure/` Terraform IaC (ECR + AWS Lambda `RESPONSE_STREAM` Function URL + private S3 + CloudFront `/api/*` proxy).
  * Completed 3-phase security hardening & clean-architecture refactor: atomic Postgres rate-limit windows (`006_security_hardening.sql`), CloudFront `X-Origin-Verify` + `CloudFront-Viewer-Address` HMAC-SHA256 IP hashing, AWS SSM Parameter Store `SecureString` secrets ($0/mo), CloudFront CSP/HSTS headers, `safeYoutubeUrl()` + in-memory admin key, modular `query_api` (`routers/`, `repositories/`, `dependencies.py`, `exceptions.py`) with `pytest` suite, and ingestion path/Pydantic validation.
  * Added automated monorepo security scanning (`.github/workflows/security-scan.yml`) + Dependabot (`.github/dependabot.yml`): runs on every push to `main`, PRs to `main`, nightly at `07:00 UTC`, and `workflow_dispatch`. Uses checksum-verified Trivy (`HIGH,CRITICAL` blocking on root npm, `apps/web`, `services/query_api` deps + container image/Dockerfile, and `infrastructure/` Terraform; non-blocking advisory warnings on `services/ingestion` local-GPU ML stack) and Gitleaks (`--redact`, blocking on any secret), uploading SARIF to GitHub Security and JSON/SARIF artifacts for future automated remediation. Time-boxed exceptions live in `.trivyignore.yaml` and Gitleaks allowlists in `.gitleaks.toml`.
* **Active Focus:** Completing Stage 2 archive backfill on RTX 4060 (resumable `uv run backfill --retry-failed`), then deploying live (AWS SSM secrets → ECR push → `terraform apply` → connect Cloudflare Pages to GitHub + custom domain).