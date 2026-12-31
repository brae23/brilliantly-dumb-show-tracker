"""Pydantic request and response models for the Query API."""

from datetime import datetime
import re
from typing import List, Optional
import unicodedata

from pydantic import BaseModel, Field, field_validator

_SPACE_RUN_RE = re.compile(r" +")
_LINE_BREAK_RE = re.compile(r"[\r\n\t]+")
_DISALLOWED_UNICODE_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co"})
# Strict character allowlist for speaker names injected into RAG prompts:
# prevents XML tags, newlines, pipes, brackets, or multi-sentence directives.
SPEAKER_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9 .'\-]{0,47}$"
SPEAKER_FILTER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9 .'\-_]{0,63}$"


def sanitize_query_text(value: str) -> str:
    """Normalize Unicode and strip invisible/control/BiDi/tag smuggling characters."""
    normalized = unicodedata.normalize("NFKC", value)
    single_line = _LINE_BREAK_RE.sub(" ", normalized)
    cleaned = "".join(
        ch for ch in single_line if unicodedata.category(ch) not in _DISALLOWED_UNICODE_CATEGORIES
    )
    return _SPACE_RUN_RE.sub(" ", cleaned).strip()


def _normalize_speaker_input(value: Optional[str]) -> Optional[str]:
    if value is None or not isinstance(value, str):
        return value
    # Strip only ASCII spaces (preserve \n/\r/\t so pattern validation rejects them)
    return _SPACE_RUN_RE.sub(" ", value.strip(" "))


class HealthResponse(BaseModel):
    status: str
    database: str
    episode_count: int
    chunk_count: int


class EpisodeSummary(BaseModel):
    episode_id: str
    title: Optional[str] = None
    youtube_url: str
    duration_seconds: Optional[float] = None
    published_at: Optional[datetime] = None
    ingested_at: datetime
    chunk_count: int


class SpeakerSummary(BaseModel):
    speaker_name: str
    chunk_count: int
    episode_count: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300, description="Natural language search query")
    top_k: int = Field(default=5, ge=1, le=12, description="Number of chunks to return")
    speaker_name: Optional[str] = Field(
        default=None,
        max_length=64,
        pattern=SPEAKER_FILTER_PATTERN,
        description="Optional exact speaker_name filter (e.g., 'Bob', 'Mikey V')",
    )
    episode_id: Optional[str] = Field(
        default=None,
        max_length=32,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Optional YouTube episode_id filter",
    )
    min_similarity: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Optional minimum cosine similarity threshold"
    )

    @field_validator("query", mode="before")
    @classmethod
    def _clean_query(cls, v: object) -> object:
        if not isinstance(v, str):
            return v
        return sanitize_query_text(v)

    @field_validator("speaker_name", mode="before")
    @classmethod
    def _clean_speaker_filter(cls, v: Optional[str]) -> Optional[str]:
        cleaned = _normalize_speaker_input(v)
        return cleaned or None


class SpeakerTurn(BaseModel):
    speaker: str
    start: float
    end: float
    text: str


class ChunkResult(BaseModel):
    id: int
    episode_id: str
    episode_title: Optional[str] = None
    chunk_index: int
    speaker_name: str
    text_content: str
    start_time: float
    end_time: float
    youtube_timestamp_url: Optional[str] = None
    token_count: int
    similarity: float
    turns: Optional[List[SpeakerTurn]] = None


class SearchResponse(BaseModel):
    query: str
    results: List[ChunkResult]


class QueryRequest(SearchRequest):
    top_k: int = Field(default=5, ge=1, le=8, description="Number of source chunks passed to the LLM (max 8)")


class QueryResponse(BaseModel):
    query: str
    answer: str
    model: str
    sources: List[ChunkResult]


class SpeakerSuggestionRequest(BaseModel):
    suggested_speaker: str = Field(
        ...,
        min_length=1,
        max_length=48,
        pattern=SPEAKER_NAME_PATTERN,
    )
    reason: Optional[str] = Field(default=None, max_length=500)

    @field_validator("suggested_speaker", mode="before")
    @classmethod
    def _clean_suggested_speaker(cls, v: str) -> str:
        return _normalize_speaker_input(v) or ""


class SpeakerCorrectionRecord(BaseModel):
    id: int
    chunk_id: int
    episode_id: str
    episode_title: Optional[str] = None
    start_time: float
    youtube_timestamp_url: Optional[str] = None
    text_content: str
    current_speaker: str
    suggested_speaker: str
    reason: Optional[str] = None
    status: str
    created_at: datetime
    reviewed_at: Optional[datetime] = None


class AdminSpeakerUpdateRequest(BaseModel):
    speaker_name: str = Field(
        ...,
        min_length=1,
        max_length=48,
        pattern=SPEAKER_NAME_PATTERN,
    )

    @field_validator("speaker_name", mode="before")
    @classmethod
    def _clean_admin_speaker(cls, v: str) -> str:
        return _normalize_speaker_input(v) or ""


class SpeakerUpdateResponse(BaseModel):
    chunk_id: int
    speaker_name: str
    status: str


class DailyQueryStat(BaseModel):
    day: str
    total_queries: int
    rag_queries: int
    search_queries: int
    unique_users: int
    error_count: int
    avg_latency_ms: int


class QueryLogEntry(BaseModel):
    id: int
    mode: str
    query_text: str
    speaker_filter: Optional[str] = None
    episode_filter: Optional[str] = None
    result_count: int
    latency_ms: int
    ttft_ms: Optional[int] = None
    status_code: int
    error_message: Optional[str] = None
    user_id: Optional[str] = None
    user_name: Optional[str] = None
    user_email: Optional[str] = None
    user_role: Optional[str] = None
    user_banned: bool = False
    client_ip: Optional[str] = None
    client_country: Optional[str] = None
    user_agent: Optional[str] = None
    created_at: datetime


class AnalyticsResponse(BaseModel):
    days: int
    queries_today: int
    unique_users_today: int
    total_queries_window: int
    rag_queries_window: int
    search_queries_window: int
    error_count_window: int
    avg_latency_ms_window: int
    avg_ttft_ms_window: Optional[int] = None
    daily: List[DailyQueryStat]
    recent_queries: List[QueryLogEntry]
    recent_errors: List[QueryLogEntry]


class QuotaResponse(BaseModel):
    is_admin: bool = False
    is_banned: bool = False
    ban_reason: Optional[str] = None
    rag_hourly_used: int
    rag_hourly_limit: int
    rag_hourly_remaining: int
    rag_daily_used: int
    rag_daily_limit: int
    rag_daily_remaining: int
    search_hourly_used: int
    search_hourly_limit: int
    search_hourly_remaining: int


class BanUserRequest(BaseModel):
    reason: Optional[str] = Field(default=None, max_length=500)


class AdminUserProfile(BaseModel):
    id: str
    name: Optional[str] = None
    email: Optional[str] = None
    role: str
    banned: bool
    ban_reason: Optional[str] = None
    created_at: Optional[datetime] = None
    total_queries: int = 0
    queries_last_24h: int = 0
    last_query_at: Optional[datetime] = None
    last_ip: Optional[str] = None
    last_country: Optional[str] = None
