"""Configuration loader for the Query API service (env vars, .env.local, and AWS SSM)."""

from dataclasses import dataclass
import os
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


def _load_ssm_parameters(prefix: str) -> None:
    """Fetch SecureString parameters from AWS SSM Parameter Store (Standard tier = $0/mo).
    Populates os.environ only for keys not already set. Runs once on Lambda cold start.
    """
    normalized = "/" + prefix.strip("/") + "/"
    import boto3  # Lazy import so local dev without SSM never initializes boto3

    client = boto3.client("ssm", region_name=os.getenv("AWS_REGION", "us-east-2"))
    next_token: Optional[str] = None
    mapping = {
        "database-url": "DATABASE_URL",
        "openai-api-key": "OPENAI_API_KEY",
        "origin-verify-secret": "ORIGIN_VERIFY_SECRET",
        "ip-hash-secret": "IP_HASH_SECRET",
    }

    while True:
        kwargs = {
            "Path": normalized,
            "Recursive": False,
            "WithDecryption": True,
        }
        if next_token:
            kwargs["NextToken"] = next_token
        resp = client.get_parameters_by_path(**kwargs)
        for param in resp.get("Parameters", []):
            leaf = param["Name"].rsplit("/", 1)[-1].lower()
            env_key = mapping.get(leaf)
            if env_key and not os.getenv(env_key):
                os.environ[env_key] = str(param["Value"]).strip()
        next_token = resp.get("NextToken")
        if not next_token:
            break


def _clean_env(name: str, default: str = "") -> str:
    """Read an env var and strip whitespace + accidental wrapping quotes (e.g. from docker --env-file)."""
    return os.getenv(name, default).strip().strip('"').strip("'")


@dataclass(frozen=True)
class Settings:
    environment: str
    database_url: str
    openai_api_key: str
    origin_verify_secret: str
    ip_hash_secret: str
    neon_auth_base_url: str
    neon_auth_jwks_url: str
    require_auth: bool
    embedding_model: str
    chat_model: str
    max_answer_tokens: int
    rag_min_similarity: float
    enable_input_moderation: bool
    rag_rate_limit_hourly: int
    rag_rate_limit_daily: int
    rag_global_daily_limit: int
    search_rate_limit_hourly: int
    search_global_daily_limit: int
    admin_auth_max_failures_15m: int
    cors_origins: List[str]
    host: str
    port: int


def get_cors_origins() -> List[str]:
    _load_env_file(_find_env_file())
    env = _clean_env("ENVIRONMENT", "dev").lower()
    default_cors = (
        ""
        if env == "prod"
        else "http://localhost:4321,http://127.0.0.1:4321,http://localhost:3000"
    )
    cors_raw = os.getenv("CORS_ORIGINS", default_cors)
    return [o.strip() for o in cors_raw.split(",") if o.strip()]


def load_settings() -> Settings:
    _load_env_file(_find_env_file())

    ssm_prefix = _clean_env("SSM_PARAM_PREFIX")
    if ssm_prefix:
        _load_ssm_parameters(ssm_prefix)

    database_url = _clean_env("DATABASE_URL")
    if not database_url:
        raise ValueError(
            "DATABASE_URL is required (set in environment, AWS SSM, or repo-root .env.local)."
        )

    environment = _clean_env("ENVIRONMENT", "dev").lower()
    openai_api_key = _clean_env("OPENAI_API_KEY")
    origin_verify_secret = _clean_env("ORIGIN_VERIFY_SECRET")
    ip_hash_secret = _clean_env("IP_HASH_SECRET") or "dev-local-pepper"
    neon_auth_base_url = _clean_env("NEON_AUTH_BASE_URL").rstrip("/")
    neon_auth_jwks_url = _clean_env("NEON_AUTH_JWKS_URL") or (
        f"{neon_auth_base_url}/.well-known/jwks.json" if neon_auth_base_url else ""
    )
    require_auth_raw = _clean_env("REQUIRE_AUTH")
    require_auth = (
        require_auth_raw.lower() in ("1", "true", "yes")
        if require_auth_raw
        else bool(neon_auth_base_url)
    )
    allow_unauth_prod = _clean_env("ALLOW_UNAUTHENTICATED_PROD", "false").lower() in (
        "1",
        "true",
        "yes",
    )
    if environment == "prod" and not require_auth and not allow_unauth_prod:
        raise ValueError(
            "ENVIRONMENT=prod requires authentication (configure NEON_AUTH_BASE_URL or "
            "REQUIRE_AUTH=true, or explicitly set ALLOW_UNAUTHENTICATED_PROD=true)."
        )

    return Settings(
        environment=environment,
        database_url=database_url,
        openai_api_key=openai_api_key,
        origin_verify_secret=origin_verify_secret,
        ip_hash_secret=ip_hash_secret,
        neon_auth_base_url=neon_auth_base_url,
        neon_auth_jwks_url=neon_auth_jwks_url,
        require_auth=require_auth,
        embedding_model=_clean_env("EMBEDDING_MODEL", "text-embedding-3-small"),
        chat_model=_clean_env("CHAT_MODEL", "gpt-4o-mini"),
        max_answer_tokens=int(_clean_env("MAX_ANSWER_TOKENS", "350")),
        rag_min_similarity=max(0.0, min(1.0, float(_clean_env("RAG_MIN_SIMILARITY", "0.25")))),
        enable_input_moderation=_clean_env("ENABLE_INPUT_MODERATION", "false").lower() in ("1", "true", "yes"),
        rag_rate_limit_hourly=int(_clean_env("RAG_RATE_LIMIT_HOURLY", "10")),
        rag_rate_limit_daily=int(_clean_env("RAG_RATE_LIMIT_DAILY", "30")),
        rag_global_daily_limit=int(_clean_env("RAG_GLOBAL_DAILY_LIMIT", "1000")),
        search_rate_limit_hourly=int(_clean_env("SEARCH_RATE_LIMIT_HOURLY", "60")),
        search_global_daily_limit=int(_clean_env("SEARCH_GLOBAL_DAILY_LIMIT", "5000")),
        admin_auth_max_failures_15m=int(_clean_env("ADMIN_AUTH_MAX_FAILURES_15M", "5")),
        cors_origins=get_cors_origins(),
        host=_clean_env("QUERY_API_HOST", "127.0.0.1"),
        port=int(_clean_env("QUERY_API_PORT", "8000")),
    )
