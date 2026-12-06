# services/ingestion/Dockerfile
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN python -m pip install --upgrade pip setuptools wheel uv
RUN uv sync --refresh

ENV PATH="/app/.venv/bin:$PATH"

ENTRYPOINT ["ingestion"]
CMD ["--url", ""]