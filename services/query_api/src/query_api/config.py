"""Configuration loader for the Query API service."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


def _find_env_file(filename: str = ".env.local") -> Optional[Path]:
    """Walk parent directories for a local env file (returns None inside containers/Lambda)."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / filename
        if candidate.is_file():
            return candidate
    return None


def _load_env_file(env_path: Optional[Path]) -> None:
    """Load key=value pairs from a local env file without overriding existing env vars."""
    if env_path is None or not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    database_url: str
    openai_api_key: str
    admin_api_key: str
    embedding_model: str
    chat_model: str
    max_answer_tokens: int
    rag_rate_limit_hourly: int
    rag_rate_limit_daily: int
    rag_global_daily_limit: int
    search_rate_limit_hourly: int
    cors_origins: List[str]
    host: str
    port: int


def get_cors_origins() -> List[str]:
    _load_env_file(_find_env_file())
    cors_raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:4321,http://127.0.0.1:4321,http://localhost:3000",
    )
    return [o.strip() for o in cors_raw.split(",") if o.strip()]


def _clean_env(name: str, default: str = "") -> str:
    """Read an env var and strip whitespace + accidental wrapping quotes (e.g. from docker --env-file)."""
    return os.getenv(name, default).strip().strip('"').strip("'")


def load_settings() -> Settings:
    _load_env_file(_find_env_file())

    database_url = _clean_env("DATABASE_URL")
    if not database_url:
        raise ValueError(
            "DATABASE_URL is required (set in environment or repo-root .env.local)."
        )

    openai_api_key = _clean_env("OPENAI_API_KEY")
    admin_api_key = _clean_env("ADMIN_API_KEY")

    return Settings(
        database_url=database_url,
        openai_api_key=openai_api_key,
        admin_api_key=admin_api_key,
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        chat_model=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        max_answer_tokens=int(os.getenv("MAX_ANSWER_TOKENS", "350")),
        rag_rate_limit_hourly=int(os.getenv("RAG_RATE_LIMIT_HOURLY", "10")),
        rag_rate_limit_daily=int(os.getenv("RAG_RATE_LIMIT_DAILY", "30")),
        rag_global_daily_limit=int(os.getenv("RAG_GLOBAL_DAILY_LIMIT", "1000")),
        search_rate_limit_hourly=int(os.getenv("SEARCH_RATE_LIMIT_HOURLY", "60")),
        cors_origins=get_cors_origins(),
        host=os.getenv("QUERY_API_HOST", "127.0.0.1"),
        port=int(os.getenv("QUERY_API_PORT", "8000")),
    )
