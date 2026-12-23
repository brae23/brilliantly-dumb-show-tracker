# The Brilliantly Dumb Show — Podcast Archive & AI Search

An automated podcast indexing, semantic search, and grounded AI Q&A application for *The Brilliantly Dumb Show* YouTube catalog. Ask natural-language questions across episodes, stream cited AI answers in real time, or search raw transcript clips—every result links straight to the exact YouTube timestamp.

---

## What Problem Does This Solve?

Long-form, multi-host podcasts accumulate hundreds of hours of unscripted conversation—running jokes, sports and golf picks, recurring stories, and guest interviews—buried inside hour-plus YouTube videos.

* **YouTube search only sees titles and descriptions**, not what was actually said 47 minutes into an episode.
* **Auto-generated captions** lack speaker attribution, break awkwardly across thoughts, and cannot synthesize answers across multiple episodes.
* **Naive RAG pipelines** bake speaker labels into embedded text (forcing expensive re-embedding whenever diarization labels are fixed) or rely on always-on cloud GPUs and containers that are costly to run for a community archive.

This project solves those problems by turning raw YouTube podcast audio into a **speaker-attributed, semantically chunked vector archive** with a **near-zero-cost serverless web stack (~$0–$2/mo)** and a **human-in-the-loop speaker correction workflow**.

---

## Key Features

* **Grounded AI Answers (SSE Streaming):** Ask questions in plain English (*"Who did Mikey V pick to win the Masters?"*, *"What did Bob say about Sugar Sean?"*) and watch `gpt-4o-mini` stream answers token-by-token with inline `[1]`, `[2]` citations grounded strictly in retrieved transcript excerpts.
* **Raw Clip Discovery:** Switch to **Raw Clips** mode for direct `pgvector` semantic similarity search without LLM synthesis.
* **Speaker & Episode Filtering:** Filter searches by resolved host/guest name (e.g., *Bob*, *Mikey V*, *Joey Coldcuts*, *Jet*, *Ticket*) or a specific episode, with clickable YouTube timestamp links (`?t=...s`) on every clip.
* **Community Speaker Corrections & Admin Dashboard (`/admin`):** Listeners can flag misattributed clips inline via `"Wrong speaker?"`. Admins authenticate with an in-memory `X-Admin-Key` (never persisted to `sessionStorage`) to approve/reject corrections atomically (`409 Conflict` on replay, updating Neon in place without re-embedding) and monitor daily query volume, unique searchers, latency, and error logs.
* **Defense-in-Depth Rate Limiting & Origin Hardening:** Atomic Postgres fixed-window counters (`rate_limit_windows`) with per-client HMAC-SHA256 IP hashing from `CF-Connecting-IP`, global daily circuit breakers for both RAG and raw search, admin brute-force lockout, Cloudflare Pages Function `X-Origin-Verify` header validation, and AWS SSM Parameter Store `SecureString` secrets.

---

## Architecture

The system is split into two decoupled halves—an **offline GPU ingestion pipeline** and a **serverless query & web stack**—connected through **Neon PostgreSQL (`pgvector`)**.

```mermaid
flowchart LR
    subgraph Ingestion ["Offline GPU Ingestion (services/ingestion)"]
        YT["YouTube Episodes (yt-dlp)"] --> WX["WhisperX large-v2 + Pyannote Diarization"]
        WX --> JSON["Staged Raw JSONs (data/archive)"]
        JSON --> CHUNK["HybridSemanticChunker + OpenAI Embeddings"]
        CHUNK --> DB[(Neon PostgreSQL + pgvector HNSW)]
        JSON -.->|"Async Speaker Resolution (gpt-4o)"| DB
    end

    subgraph Serving ["Serverless Production Stack (Cloudflare Pages + AWS Lambda)"]
        USER["User Browser"] --> CF["Cloudflare Pages (HTTPS + CSP/HSTS + Free Edge WAF)"]
        CF -->|"/*"| SSG["Astro SSG Static Assets"]
        CF -->|"/api/* (Pages Function + X-Origin-Verify)"| LAMBDA["AWS Lambda Container + Web Adapter (FastAPI SSE)"]
        SSM["AWS SSM Parameter Store (SecureString)"] -.->|"Cold-start secrets"| LAMBDA
        LAMBDA <-->|"pgvector Cosine Search + Atomic Rate Limits/Logs"| DB
        LAMBDA <-->|"Embeddings + gpt-4o-mini Stream"| OAI["OpenAI API"]
    end
```

### Core Architectural Decisions

1. **Decoupled Relational Metadata (Zero Re-Embedding on Speaker Fixes)**
   Spoken dialogue (`chunks.text_content`) is embedded as pure text *without* speaker prefixes. Speaker identity (`chunks.speaker_name`) is stored in a separate relational column. This allows `gpt-4o` async speaker resolution (`uv run resolve-speakers`) and admin-approved community corrections to update speaker attribution via standard SQL `UPDATE` statements without ever regenerating embeddings.
2. **Hybrid Semantic Chunking (Sample & Lock)**
   Raw WhisperX transcripts are staged locally as JSON before chunking, decoupling GPU transcription from chunking experiments. `HybridSemanticChunker` computes sliding-window (`window_size=2`) `text-embedding-3-small` cosine distances between adjacent utterances and splits at the 95th-percentile semantic shift (`breakpoint_percentile=95.0`) with a hard `max_tokens=400` guardrail, assigning `speaker_name` by dominant word count.
3. **Pausable, Resumable Local GPU Backfill**
   Running WhisperX + Pyannote locally on a CUDA GPU (e.g., RTX 4060) costs $0 in cloud compute and avoids datacenter YouTube bot blocks. The `uv run backfill` orchestrator maintains a channel manifest (`data/backfill_manifest.json`) and per-episode checkpoint state (`data/backfill_state.json`), supports graceful `Ctrl+C` pausing, thermal cooldowns, and auto-deletes downloaded MP3s once transcribed.
4. **Hardened Serverless Stack (Cloudflare Pages + AWS Lambda SSE)**
   Instead of running an always-on ALB + ECS Fargate service (~$26–$30/mo), `apps/web/` deploys directly to **Cloudflare Pages** ($0/mo, Git-integrated auto-deploys, unlimited static bandwidth, CSP/HSTS via `public/_headers`, and free edge WAF), while `services/query_api/` runs as an **AWS Lambda Container Image** with the **AWS Lambda Web Adapter**, a `RESPONSE_STREAM` Function URL, and `reserved_concurrent_executions = 10`. A lightweight Pages Function (`functions/api/[[path]].ts`) streams `/api/*` straight to Lambda, injecting `X-Origin-Verify` and forwarding `CF-Connecting-IP`. Runtime secrets are fetched from AWS SSM Parameter Store (`SecureString`, $0/mo) on cold start rather than stored in Terraform state.

---

## Database Schema (Neon PostgreSQL + `pgvector`)

SQL migrations live in [`services/ingestion/sql/`](services/ingestion/sql/):

| Table | Purpose |
| :--- | :--- |
| `episodes` | Episode catalog keyed by YouTube `episode_id`, storing title (via YouTube oEmbed), URL, duration, and timestamps. |
| `chunks` | Semantically chunked transcript segments with `vector(1536)` embeddings, HNSW cosine index (`m=16, ef_construction=64`), dominant `speaker_name`, start/end times, `youtube_timestamp_url`, `split_reason`, and `token_count`. |
| `speaker_corrections` | Community-submitted `"Wrong speaker?"` queue (`pending` / `approved` / `rejected`) with HMAC-hashed reporter ID, atomic `pending`-only review transitions, and a partial unique index preventing duplicate pending flags per chunk/reporter. |
| `rate_limit_windows` | Atomic fixed-window counter table (`INSERT ... ON CONFLICT DO UPDATE`) enforcing per-client limits (`rag`, `search`, `suggest_speaker`, `admin_auth` brute-force lockout) and global daily circuit breakers (`rag`, `search`). |
| `api_rate_limits` | Legacy sliding-window rate-limit table retained for backwards compatibility (superseded by `rate_limit_windows` in `006_security_hardening.sql`). |
| `query_logs` | Per-request analytics tracking query text, mode, active filters, result count, latency (`ms`), HTTP status, and errors. |

---

## Repository Structure

```text
.
├── apps/
│   └── web/                    # Astro static frontend (SSG) hosted on Cloudflare Pages
│       ├── functions/api/      # Cloudflare Pages Function ([[path]].ts) proxying /api/* -> AWS Lambda SSE
│       ├── public/             # Static _headers (HSTS, CSP, nosniff, X-Frame-Options: DENY)
│       └── src/
│           ├── lib/            # Shared TypeScript modules (types, sanitize/safeYoutubeUrl, format, theme)
│           └── pages/          # index.astro (search/RAG) and admin.astro (review queue & analytics)
├── docs/
│   └── releases/               # Release notes and operational migration guides
├── services/
│   ├── ingestion/              # Python (uv) GPU transcription, diarization, chunking, DB loader & backfill CLIs
│   │   ├── sql/                # Neon PostgreSQL + pgvector DDL, HNSW index, and security migrations (001–006)
│   │   └── src/ingestion/      # downloader, transcriber, chunker, db_loader, speaker_resolver, backfill
│   └── query_api/              # FastAPI RAG & admin API + multi-stage AWS Lambda Web Adapter Dockerfile
│       ├── src/query_api/      # main, config, dependencies, exceptions, logging_utils, rag, schemas, routers/, repositories/
│       └── tests/              # pytest security & API test suite
├── infrastructure/             # Terraform IaC (ECR, AWS Lambda Function URL, SSM IAM, CloudWatch Logs)
├── data/
│   ├── samples/                # Golden Sample raw WhisperX JSONs used for chunker calibration
│   └── sweep_results*.json     # HybridSemanticChunker parameter sweep benchmarks
└── neon.ts                     # Neon project & branch policy configuration
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **ASR & Diarization** | Python 3.11/3.12 (`uv`), `yt-dlp`, WhisperX (`large-v2`, CUDA `float16`), PyTorch CUDA 12.1, `pyannote-audio` |
| **Chunking & Embeddings** | `HybridSemanticChunker`, `tiktoken` (`cl100k_base`), OpenAI `text-embedding-3-small` (1536-dim) |
| **LLM Inference** | OpenAI `gpt-4o-mini` (SSE RAG answers), `gpt-4o` (async speaker identity resolution) |
| **Database** | Neon PostgreSQL + `pgvector` (HNSW index), `psycopg` / `psycopg_pool` |
| **Backend API** | FastAPI, Pydantic, Uvicorn, AWS Lambda Web Adapter (`RESPONSE_STREAM`) |
| **Frontend** | Astro (Static Site Generation / SSG), vanilla TypeScript & CSS (Light/Dark themes) |
| **Infrastructure** | Cloudflare Pages (+ Pages Functions & WAF), Terraform, AWS ECR, AWS Lambda, AWS SSM Parameter Store, CloudWatch Logs |

---

## Local Development

### Prerequisites
* **Python 3.11–3.12** and [`uv`](https://docs.astral.sh/uv/)
* **Node.js 20+** (for the Astro frontend)
* **Neon PostgreSQL** database URL (`DATABASE_URL`) and **OpenAI API key** (`OPENAI_API_KEY`)
* *(For GPU ingestion only)* NVIDIA CUDA GPU + Hugging Face token (`HF_TOKEN`) with access to `pyannote/speaker-diarization-3.1`

Create a `.env.local` file at the repo root:
```env
DATABASE_URL="postgresql://user:pass@ep-xxx.us-east-2.aws.neon.tech/neondb?sslmode=require"
OPENAI_API_KEY="sk-..."
ADMIN_API_KEY="your-admin-secret"
```

### 1. Run the Query API (and Tests)
```powershell
cd services/query_api
uv run query-api
# Serves FastAPI on http://127.0.0.1:8000 (set UVICORN_RELOAD=true for auto-reload; /docs enabled in dev)

# Run the security & API unit test suite
uv run pytest -v
```

### 2. Run the Astro Frontend
```powershell
cd apps/web
npm install
npm run dev
# Serves the web app on http://localhost:4321 (points to http://127.0.0.1:8000 by default)
```

### 3. Ingestion & Backfill Workflows (`services/ingestion/`)
```powershell
cd services/ingestion

# Initialize Neon schema, embed staged JSONs, and build the HNSW index
uv run load-db --init-schema --create-hnsw-index

# Resolve Pyannote SPEAKER_XX labels to canonical cast names via gpt-4o
uv run resolve-speakers --dry-run
uv run resolve-speakers

# Run the resumable channel backfill (Ctrl+C pauses cleanly after the current step)
uv run backfill --channel-url "https://www.youtube.com/@TheBrilliantlyDumbShow/videos" --init-only
uv run backfill --status
uv run backfill --max-episodes 5 --batch-size 8 --cooldown-seconds 30
```

---

## Production Deployment & Releases

Backend deployment (SSM Parameter Store secrets, ECR, and AWS Lambda `RESPONSE_STREAM` Function URL) is managed via Terraform in [`infrastructure/`](infrastructure/), and the Astro frontend + `/api/*` edge proxy deploys automatically via **Cloudflare Pages**. See [`infrastructure/README.md`](infrastructure/README.md) for the step-by-step deployment guide.

Recent release notes:
* [2026-12-23 — Security Hardening & Clean Architecture Refactor](docs/releases/2026-12-23-security-hardening-and-architecture.md)

---

## License

[MIT](LICENSE)
