# Release Notes — Security Hardening & Architecture Refactor

- **Release Date:** 2026-12-23
- **Branch:** `main`
- **Commits:**
  - `895a381` — Phase A: Security Hardening (Database, Query API, Terraform IaC, Ingestion Docker)
  - `e256754` — Phase B: Frontend Hardening & Shared Library Extraction
  - `80acf74` — Phase C: `query_api` Clean Architecture Refactor, `pytest` Suite & Ingestion Hygiene

---

## Overview

This release hardens the production attack surface across the FastAPI backend, Astro frontend, Neon PostgreSQL schema, and AWS Terraform infrastructure while keeping the monthly AWS footprint near \$0–\$2/month. It also decomposes `services/query_api/` into modular routers, repositories, and FastAPI `Depends()` providers backed by a new `pytest` test suite.

---

## Phase A — Security Hardening (`895a381`)

### 1. Atomic Rate Limiting & Non-Spoofable Client Identity
- **New Migration ([`006_security_hardening.sql`](../../services/ingestion/sql/006_security_hardening.sql)):**
  - Added `rate_limit_windows` with atomic `INSERT ... ON CONFLICT DO UPDATE SET count = count + 1 RETURNING count`, eliminating the TOCTOU race condition under concurrent Lambda invocations.
  - Added partial unique index `idx_speaker_corrections_pending_unique` on `(chunk_id, reporter_hash) WHERE status = 'pending'` to prevent duplicate pending flags from the same client.
- **IP Extraction & Peppering:** Replaced `X-Forwarded-For[0]` trust with CloudFront's non-spoofable `CloudFront-Viewer-Address` header (stripping `:port`, falling back to `request.client.host` locally) and switched from unsalted SHA-256 to HMAC-SHA256 keyed by `IP_HASH_SECRET`.
- **Expanded Circuit Breakers:** Added `SEARCH_GLOBAL_DAILY_LIMIT` (default `5000`/day) alongside `RAG_GLOBAL_DAILY_LIMIT` (`1500`/day) so `/search` cannot be abused for unbounded embedding spend.

### 2. Origin Verification, Lambda Caps & Zero-Cost Secrets
- **CloudFront Origin Guard:** CloudFront injects a shared `X-Origin-Verify` header on `/api/*` origin requests. FastAPI middleware validates it with `hmac.compare_digest` (skipping `/health`) and returns `403 Forbidden` to direct Function URL callers.
- **AWS SSM Parameter Store (`SecureString`):** Removed `DATABASE_URL`, `OPENAI_API_KEY`, and `ADMIN_API_KEY` from Lambda environment variables and Terraform state. Lambda now reads `/bds-rag/prod/*` via least-privilege IAM permissions (`ssm:GetParametersByPath`) once on cold start (Standard tier = \$0/mo).
- **Concurrency & Pool Caps:** Set `reserved_concurrent_executions = 10` on Lambda and reduced `psycopg_pool` `max_size` from `5` to `2` per warm container to prevent Neon connection exhaustion and denial-of-wallet spikes.
- **Production Lockdown:** Disabled `/docs`, `/redoc`, and `/openapi.json` when `ENVIRONMENT=prod`; restricted CORS to `allow_credentials=False`, explicit methods (`GET`, `POST`, `PATCH`, `OPTIONS`), explicit headers (`Content-Type`, `Accept`, `X-Admin-Key`), and `extra_cors_origins = []` in production Terraform.
- **Deletion Protection:** Set `force_delete = false` on ECR and `force_destroy = false` on the frontend S3 bucket; un-ignored `infrastructure/.terraform.lock.hcl`.

### 3. Admin Auth Hardening, Replay Protection & Input Validation
- **Brute-Force Lockout & Audit Logs:** Added an `admin_auth` rate-limit bucket (`10` failures / 15 min) and structured `admin_auth_failed` log events; invalid `X-Admin-Key` headers on public routes are now logged instead of silently ignored.
- **Atomic Correction Reviews:** `review_speaker_correction()` enforces `WHERE id = %s AND status = 'pending' RETURNING ...` and returns `409 Conflict` if a correction has already been reviewed.
- **Request Bounds & SQL Safety:** Added `max_length=128` on `speaker_name` and `max_length=32` + `^[A-Za-z0-9_-]+$` regex on `episode_id` in `SearchRequest`; replaced string-concatenated SQL intervals with `make_interval(days => %s)`; gated `uvicorn` auto-reload behind `UVICORN_RELOAD=true`; removed runtime `assert` statements.

### 4. Prompt Injection & SSE Error Hygiene
- **Sanitized SSE Errors:** Unhandled exceptions in `/query/stream` now log the traceback server-side with `request_id` and emit only a generic error event to the client (`{"detail": "Stream interrupted due to an internal error.", "request_id": ...}`).
- **Prompt Delimiters:** Wrapped user questions and retrieved transcript chunks in `<user_question>` and `<transcript_excerpts>` XML tags with explicit instructions to treat both as untrusted data.

### 5. CloudFront Security Headers & Container Hardening
- **Response Headers Policy:** Attached `aws_cloudfront_response_headers_policy` enforcing HSTS (`max_age = 31536000`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and a strict Content Security Policy (`default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'`).
- **Ingestion Container:** Updated [`services/ingestion/Dockerfile`](../../services/ingestion/Dockerfile) to run as non-root `appuser` with `uv sync --frozen --no-dev` and added [`services/ingestion/.dockerignore`](../../services/ingestion/.dockerignore).

---

## Phase B — Frontend Hardening & Lib Extraction (`e256754`)

- **Shared TypeScript Modules (`apps/web/src/lib/`):** Extracted [`types.ts`](../../apps/web/src/lib/types.ts), [`sanitize.ts`](../../apps/web/src/lib/sanitize.ts), [`format.ts`](../../apps/web/src/lib/format.ts), and [`theme.ts`](../../apps/web/src/lib/theme.ts), removing ~160 lines of duplicated helpers across `index.astro` and `admin.astro`.
- **URL Scheme Validation (`safeYoutubeUrl()`):** All YouTube timestamp links are parsed via `new URL()` and restricted to `https:` with an allowlisted YouTube hostname (`youtube.com`, `www.youtube.com`, `m.youtube.com`, `youtu.be`), closing `javascript:` URI injection vectors.
- **In-Memory Admin Key:** Removed `sessionStorage` persistence (`bds-admin-key`) from `/admin`; the admin key is now held in page memory only for the active tab session.
- **Mode/Limit Sync:** Hidden and disabled the `Top 12` option in `#topk-select` whenever Ask AI mode is active so requests stay within the backend's `top_k <= 8` RAG limit.

---

## Phase C — Clean Architecture Refactor, Tests & Ingestion Hygiene (`80acf74`)

- **Modular `query_api` Structure:**
  - `routers/`: `system.py`, `catalog.py`, `rag.py`, `corrections.py`, `admin.py`
  - `repositories/`: `catalog_repo.py`, `chunk_repo.py`, `correction_repo.py`, `rate_limit_repo.py`, `analytics_repo.py`
  - Core modules: `dependencies.py` (FastAPI `Depends()` providers for auth, rate limits, pool, and OpenAI), `exceptions.py`, `logging_utils.py`, thin `db.py` compatibility facade, and ~140-line `main.py` app factory.
- **Unit Test Suite:** Added [`services/query_api/tests/test_security_and_api.py`](../../services/query_api/tests/test_security_and_api.py) with 6 tests covering `extract_client_ip`, production `/docs` disabling + `X-Origin-Verify`, schema bounds, XML prompt delimiters, `409`/`429` error responses, and SSE error sanitization.
- **Ingestion Hygiene:**
  - Validated `video_id` against `^[A-Za-z0-9_-]{6,32}$` and asserted `target.resolve().is_relative_to(output_dir.resolve())` in [`downloader.py`](../../services/ingestion/src/ingestion/downloader.py).
  - Removed `--database-url` CLI flags from [`db_loader.py`](../../services/ingestion/src/ingestion/db_loader.py) and [`speaker_resolver.py`](../../services/ingestion/src/ingestion/speaker_resolver.py) so DB credentials cannot leak into shell history or process listings.
  - Added Pydantic validation (`SpeakerResolutionPayload`, `max_length=128`, character allowlist, strict confidence enum) to LLM speaker-resolution output in `speaker_resolver.py`.

---

## Operational & Migration Checklist

Before running `terraform apply` for production:

1. **Database Migration:** Apply `services/ingestion/sql/006_security_hardening.sql` (already applied to Neon `main` branch; also wired into `uv run load-db --init-schema`).
2. **AWS SSM Parameter Store:** Populate the 5 `SecureString` parameters under `/bds-rag/prod/` (`database-url`, `openai-api-key`, `admin-api-key`, `origin-verify-secret`, `ip-hash-secret`) using the commands in [`infrastructure/README.md`](../../infrastructure/README.md).
3. **Update Local `infrastructure/terraform.tfvars`:** Remove the deprecated plaintext variables (`database_url`, `openai_api_key`, `admin_api_key`) and set `origin_verify_secret` to match `/bds-rag/prod/origin-verify-secret`.
4. **Admin UI Workflow:** Note that `/admin` no longer persists `X-Admin-Key` in `sessionStorage`; re-enter the key when opening a new tab or refreshing.
5. **Credential Hygiene:** Rotate the Neon database password before public launch if it was ever exposed in local logs.

---

## Verification Summary

| Check | Command | Result |
| :--- | :--- | :--- |
| Terraform Validation | `terraform -chdir=infrastructure validate` | Passed (`Success! The configuration is valid.`) |
| Astro Static Build | `npm run build` (`apps/web`) | Passed (`2 page(s) built in 2.69s`) |
| API Security & Unit Tests | `uv run pytest -v` (`services/query_api`) | Passed (`6 passed`) |
| Live Neon API Smoke Test | `GET /health`, `/episodes`, `/speakers` | `200 OK` (`154` episodes, `9,638` chunks, `37` speakers) |
