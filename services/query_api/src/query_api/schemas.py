"""Pydantic request and response models for the Query API."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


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
    query: str = Field(..., min_length=1, max_length=1000, description="Natural language search query")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to return")
    speaker_name: Optional[str] = Field(
        default=None, description="Optional exact speaker_name filter (e.g., 'Bob', 'Mikey V')"
    )
    episode_id: Optional[str] = Field(
        default=None, description="Optional YouTube episode_id filter"
    )
    min_similarity: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Optional minimum cosine similarity threshold"
    )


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


class SearchResponse(BaseModel):
    query: str
    results: List[ChunkResult]


class QueryRequest(SearchRequest):
    pass


class QueryResponse(BaseModel):
    query: str
    answer: str
    model: str
    sources: List[ChunkResult]


class SpeakerSuggestionRequest(BaseModel):
    suggested_speaker: str = Field(..., min_length=1, max_length=128)
    reason: Optional[str] = Field(default=None, max_length=500)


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
    speaker_name: str = Field(..., min_length=1, max_length=128)


class SpeakerUpdateResponse(BaseModel):
    chunk_id: int
    speaker_name: str
    status: str
