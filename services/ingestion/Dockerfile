# Hardened container for services/ingestion (non-root, frozen lockfile)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

WORKDIR /app

COPY --chown=appuser:appuser pyproject.toml uv.lock ./
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser sql ./sql

RUN uv sync --frozen --no-dev && chown -R appuser:appuser /app

USER appuser

ENV PATH="/app/.venv/bin:$PATH"

ENTRYPOINT ["ingestion"]
