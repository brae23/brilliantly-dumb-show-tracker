# Multi-stage production Dockerfile for services/query_api (FastAPI + uv + AWS Lambda Web Adapter)
# Works both on AWS Lambda (Function URL with RESPONSE_STREAM for SSE) and locally via `docker run -p 8000:8000`.

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Install dependencies first for layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy source and install the package
COPY src ./src
RUN uv sync --frozen --no-dev

# --- Runtime Stage ---
FROM python:3.12-slim-bookworm AS runtime

# AWS Lambda Web Adapter enables running FastAPI + uvicorn + SSE streaming on Lambda with zero code changes
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.8.4 /lambda-adapter /opt/extensions/lambda-adapter

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    QUERY_API_HOST="0.0.0.0" \
    QUERY_API_PORT="8000" \
    AWS_LWA_PORT="8000" \
    AWS_LWA_INVOKE_MODE="response_stream" \
    AWS_LWA_READINESS_CHECK_PATH="/health"

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appuser /app/src /app/src

USER appuser

EXPOSE 8000

CMD ["uvicorn", "query_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
