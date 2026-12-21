"""Configuration loader for the Query API service."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_env_file(env_path: Path) -> None:
    """Load key=value pairs from a local env file without overriding existing env vars."""
    if not env_path.is_file():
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
    cors_origins: List[str]
    host: str
    port: int


def get_cors_origins() -> List[str]:
    _load_env_file(REPO_ROOT / ".env.local")
    cors_raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:4321,http://127.0.0.1:4321,http://localhost:3000",
    )
    return [o.strip() for o in cors_raw.split(",") if o.strip()]


def load_settings() -> Settings:
    _load_env_file(REPO_ROOT / ".env.local")

    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise ValueError(
            "DATABASE_URL is required (set in environment or repo-root .env.local)."
        )

    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    admin_api_key = os.getenv("ADMIN_API_KEY", "").strip()

    return Settings(
        database_url=database_url,
        openai_api_key=openai_api_key,
        admin_api_key=admin_api_key,
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        chat_model=os.getenv("CHAT_MODEL", "gpt-4o-mini"),
        cors_origins=get_cors_origins(),
        host=os.getenv("QUERY_API_HOST", "127.0.0.1"),
        port=int(os.getenv("QUERY_API_PORT", "8000")),
    )
