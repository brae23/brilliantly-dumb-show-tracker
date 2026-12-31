"""Unit tests for dialogue turn construction and zero-cost turns backfill."""

from ingestion.backfill_turns import (
    assign_segments_to_chunks,
    build_chunk_turns,
    recover_speaker_mapping,
)
from ingestion.chunker import HybridSemanticChunker


def test_chunker_builds_merged_turns():
    chunker = HybridSemanticChunker.__new__(HybridSemanticChunker)
    sentences = [
        {"speaker": "SPEAKER_01", "start": 10.04, "end": 12.22, "text": " First line. "},
        {"speaker": "SPEAKER_01", "start": 12.5, "end": 14.91, "text": "Second line."},
        {"speaker": "SPEAKER_02", "start": 15.0, "end": 16.4, "text": "Reply!"},
    ]
    payload = chunker._build_chunk_payload(
        sentences=sentences,
        episode_id="ep1",
        split_reason="semantic",
        youtube_base_url="https://www.youtube.com/watch?v=ep1",
    )
    assert payload["metadata"]["speaker_name"] == "SPEAKER_01"
    assert payload["turns"] == [
        {"speaker": "SPEAKER_01", "start": 10.0, "end": 14.9, "text": "First line. Second line."},
        {"speaker": "SPEAKER_02", "start": 15.0, "end": 16.4, "text": "Reply!"},
    ]


def test_backfill_assignment_and_speaker_recovery():
    segments = [
        {"speaker": "SPEAKER_05", "start": 0.0, "end": 5.0, "text": "one two three four five"},
        {"speaker": "SPEAKER_01", "start": 5.0, "end": 8.0, "text": "short reply"},
        {"speaker": "SPEAKER_01", "start": 8.0, "end": 20.0, "text": "long speech by bob here indeed"},
        {"speaker": "SPEAKER_03", "start": 20.1, "end": 22.0, "text": "minor voice"},
    ]
    chunks = [
        {"id": 1, "speaker_name": "Joey Coldcuts", "start_time": 0.0, "end_time": 8.0, "text_content": "..."},
        {"id": 2, "speaker_name": "Bob", "start_time": 8.0, "end_time": 22.0, "text_content": "..."},
    ]

    buckets = assign_segments_to_chunks(segments, chunks)
    assert [len(b) for b in buckets] == [2, 2]

    mapping = recover_speaker_mapping(buckets, chunks)
    assert mapping == {"SPEAKER_05": "Joey Coldcuts", "SPEAKER_01": "Bob"}

    turns_chunk_2 = build_chunk_turns(
        segments=buckets[1],
        speaker_mapping=mapping,
        fallback_speaker="Bob",
        fallback_start=8.0,
        fallback_end=22.0,
        fallback_text="...",
    )
    assert turns_chunk_2 == [
        {"speaker": "Bob", "start": 8.0, "end": 20.0, "text": "long speech by bob here indeed"},
        {"speaker": "SPEAKER_03", "start": 20.1, "end": 22.0, "text": "minor voice"},
    ]
