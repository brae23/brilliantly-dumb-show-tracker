"""Zero-cost backfill of `chunks.turns` JSONB from archived local WhisperX JSONs.

Recovers episode-level `SPEAKER_XX -> Canonical Name` mappings deterministically
from existing `chunks.speaker_name` rows (majority vote, zero LLM calls) and
populates `chunks.turns` without modifying `chunks.embedding`, `chunks.text_content`,
or `chunks.speaker_name`.

Usage:
  cd services/ingestion
  uv run backfill-turns --episode-id 1KRxfTuEg0s --dry-run
  uv run backfill-turns
"""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import psycopg

from ingestion.db_loader import DEFAULT_SAMPLES_DIR, REPO_ROOT, _load_env_file

DEFAULT_ARCHIVE_DIR = REPO_ROOT / "data" / "archive"


def _is_resolved_speaker(name: Optional[str]) -> bool:
    if not name:
        return False
    cleaned = name.strip()
    if not cleaned:
        return False
    upper = cleaned.upper()
    return upper != "UNKNOWN" and not upper.startswith("SPEAKER_")


def _dominant_raw_speaker(segments: Sequence[Dict[str, Any]]) -> str:
    """Mirror HybridSemanticChunker._dominant_speaker on raw WhisperX segments."""
    word_counts: Dict[str, int] = {}
    for s in segments:
        spk = str(s.get("speaker") or "UNKNOWN").strip() or "UNKNOWN"
        words = len(str(s.get("text") or "").strip().split())
        word_counts[spk] = word_counts.get(spk, 0) + max(words, 1)

    identified = {k: v for k, v in word_counts.items() if k.upper() != "UNKNOWN"}
    pool = identified or word_counts
    if not pool:
        return "UNKNOWN"
    return max(pool.items(), key=lambda item: item[1])[0]


def assign_segments_to_chunks(
    segments: Sequence[Dict[str, Any]],
    chunks: Sequence[Dict[str, Any]],
) -> List[List[Dict[str, Any]]]:
    """Assign ordered WhisperX segments to ordered DB chunks without boundary duplication.

    Each chunk dict must contain `start_time` and `end_time`.
    """
    if not chunks:
        return []

    buckets: List[List[Dict[str, Any]]] = [[] for _ in chunks]
    num_chunks = len(chunks)
    cursor = 0

    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", seg_start))
        seg_mid = (seg_start + seg_end) / 2.0

        # Advance cursor monotonically when segment clearly belongs to a later chunk
        while cursor + 1 < num_chunks:
            curr_end = float(chunks[cursor]["end_time"])
            next_start = float(chunks[cursor + 1]["start_time"])
            # Advance if segment starts at/after next chunk's start (with tiny float slack)
            # and either extends past curr_end or matches next_start cleanly
            if seg_start >= next_start - 0.02 and (
                seg_mid >= next_start - 0.02 or seg_end > curr_end + 0.02
            ):
                cursor += 1
            elif seg_start > curr_end + 0.05:
                cursor += 1
            else:
                break

        buckets[cursor].append(seg)

    return buckets


def recover_speaker_mapping(
    chunk_segments: Sequence[Sequence[Dict[str, Any]]],
    chunks: Sequence[Dict[str, Any]],
) -> Dict[str, str]:
    """Recover `{raw_SPEAKER_XX: canonical_name}` via majority vote against DB chunks."""
    votes: Dict[str, Counter[str]] = defaultdict(Counter)

    for segs, chunk in zip(chunk_segments, chunks):
        db_speaker = str(chunk.get("speaker_name") or "").strip()
        if not _is_resolved_speaker(db_speaker):
            continue
        raw_dom = _dominant_raw_speaker(segs)
        if raw_dom.upper().startswith("SPEAKER_"):
            votes[raw_dom][db_speaker] += 1

    mapping: Dict[str, str] = {}
    for raw_spk, counter in votes.items():
        mapping[raw_spk] = counter.most_common(1)[0][0]
    return mapping


def build_chunk_turns(
    segments: Sequence[Dict[str, Any]],
    speaker_mapping: Dict[str, str],
    fallback_speaker: str,
    fallback_start: float,
    fallback_end: float,
    fallback_text: str,
) -> List[Dict[str, Any]]:
    """Merge consecutive same-speaker segments into compact turn objects."""
    if not segments:
        return [
            {
                "speaker": fallback_speaker,
                "start": round(float(fallback_start), 1),
                "end": round(float(fallback_end), 1),
                "text": fallback_text.strip(),
            }
        ]

    # If all segments belong to a single raw speaker and the DB chunk has a resolved name
    # (e.g., from an admin manual correction), honor the DB chunk's speaker name.
    raw_speakers = {str(s.get("speaker") or "UNKNOWN").strip() or "UNKNOWN" for s in segments}
    single_speaker_override = (
        fallback_speaker if len(raw_speakers) == 1 and _is_resolved_speaker(fallback_speaker) else None
    )

    turns: List[Dict[str, Any]] = []
    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        raw_spk = str(seg.get("speaker") or "UNKNOWN").strip() or "UNKNOWN"
        resolved_spk = single_speaker_override or speaker_mapping.get(raw_spk, raw_spk)
        start = round(float(seg.get("start", fallback_start)), 1)
        end = round(float(seg.get("end", start)), 1)

        if turns and turns[-1]["speaker"] == resolved_spk:
            turns[-1]["text"] = f"{turns[-1]['text']} {text}"
            turns[-1]["end"] = max(turns[-1]["end"], end)
        else:
            turns.append(
                {
                    "speaker": resolved_spk,
                    "start": start,
                    "end": end,
                    "text": text,
                }
            )

    return turns


def find_episode_json(episode_id: str, search_dirs: Sequence[Path]) -> Optional[Path]:
    for directory in search_dirs:
        candidate = directory / f"{episode_id}.json"
        if candidate.is_file():
            return candidate
    return None


def backfill_episode(
    conn: psycopg.Connection,
    episode_id: str,
    json_path: Path,
    dry_run: bool = False,
) -> Tuple[int, int, int]:
    """Backfill `chunks.turns` for one episode. Returns (chunks_updated, total_turns, unresolved_turns)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, chunk_index, speaker_name, start_time, end_time, text_content
            FROM chunks
            WHERE episode_id = %s
            ORDER BY chunk_index ASC
            """,
            (episode_id,),
        )
        rows = cur.fetchall()

    if not rows:
        return 0, 0, 0

    chunks = [
        {
            "id": int(r[0]),
            "chunk_index": int(r[1]),
            "speaker_name": str(r[2]),
            "start_time": float(r[3]),
            "end_time": float(r[4]),
            "text_content": str(r[5]),
        }
        for r in rows
    ]

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    segments = [s for s in payload.get("segments", []) if str(s.get("text") or "").strip()]
    chunk_segments = assign_segments_to_chunks(segments, chunks)
    speaker_mapping = recover_speaker_mapping(chunk_segments, chunks)

    updates: List[Tuple[str, int]] = []
    total_turns = 0
    unresolved_turns = 0

    for chunk, segs in zip(chunks, chunk_segments):
        turns = build_chunk_turns(
            segments=segs,
            speaker_mapping=speaker_mapping,
            fallback_speaker=chunk["speaker_name"],
            fallback_start=chunk["start_time"],
            fallback_end=chunk["end_time"],
            fallback_text=chunk["text_content"],
        )
        total_turns += len(turns)
        unresolved_turns += sum(1 for t in turns if not _is_resolved_speaker(t["speaker"]))
        updates.append((json.dumps(turns, ensure_ascii=False), chunk["id"]))

        if dry_run and chunk["chunk_index"] == 8:
            print(f"  [Sample chunk_index=8, id={chunk['id']}, dominant={chunk['speaker_name']}]")
            for t in turns:
                snippet = t["text"][:100] + ("..." if len(t["text"]) > 100 else "")
                print(f"    [{t['start']:6.1f}-{t['end']:6.1f}] {t['speaker']:<15} {snippet}")

    if dry_run:
        print(
            f"  [DRY RUN] {episode_id}: {len(updates)} chunks, {total_turns} turns "
            f"({unresolved_turns} unresolved), recovered mapping={speaker_mapping}"
        )
        return len(updates), total_turns, unresolved_turns

    with conn.cursor() as cur:
        cur.executemany(
            "UPDATE chunks SET turns = %s::jsonb WHERE id = %s",
            updates,
        )
    conn.commit()
    return len(updates), total_turns, unresolved_turns


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill chunks.turns JSONB from archived local WhisperX JSON transcripts."
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=DEFAULT_ARCHIVE_DIR,
        help=f"Primary directory containing archived WhisperX JSONs (default: {DEFAULT_ARCHIVE_DIR})",
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=DEFAULT_SAMPLES_DIR,
        help=f"Secondary directory containing sample WhisperX JSONs (default: {DEFAULT_SAMPLES_DIR})",
    )
    parser.add_argument(
        "--episode-id",
        type=str,
        default=None,
        help="Optional single episode_id to backfill (default: all episodes missing turns)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute turns even for episodes that already have turns populated",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview recovered speaker mappings and turn counts without writing to PostgreSQL",
    )
    args = parser.parse_args()

    _load_env_file(REPO_ROOT / ".env.local")
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError(
            "PostgreSQL connection string is required. Set DATABASE_URL in environment or .env.local."
        )

    search_dirs = [args.archive_dir.resolve(), args.samples_dir.resolve()]

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            if args.episode_id:
                cur.execute(
                    "SELECT episode_id FROM episodes WHERE episode_id = %s",
                    (args.episode_id,),
                )
            elif args.overwrite:
                cur.execute("SELECT episode_id FROM episodes ORDER BY episode_id")
            else:
                cur.execute(
                    """
                    SELECT DISTINCT episode_id
                    FROM chunks
                    WHERE turns IS NULL
                    ORDER BY episode_id
                    """
                )
            episode_ids = [row[0] for row in cur.fetchall()]

        if not episode_ids:
            print("All chunks already have `turns` populated (use --overwrite to recompute).")
            return

        print(f"Found {len(episode_ids)} episode(s) to backfill.")
        total_chunks = 0
        total_turns = 0
        total_unresolved = 0
        missing_json: List[str] = []

        for idx, ep_id in enumerate(episode_ids, start=1):
            json_path = find_episode_json(ep_id, search_dirs)
            if json_path is None:
                missing_json.append(ep_id)
                print(f"  [SKIP] {ep_id}: no local WhisperX JSON found")
                continue

            c_cnt, t_cnt, u_cnt = backfill_episode(
                conn=conn,
                episode_id=ep_id,
                json_path=json_path,
                dry_run=args.dry_run,
            )
            total_chunks += c_cnt
            total_turns += t_cnt
            total_unresolved += u_cnt

            if not args.dry_run and (idx % 25 == 0 or idx == len(episode_ids)):
                print(
                    f"  Progress: {idx}/{len(episode_ids)} episodes "
                    f"({total_chunks:,} chunks, {total_turns:,} turns)"
                )

    mode = "DRY RUN" if args.dry_run else "DONE"
    resolved_pct = (
        ((total_turns - total_unresolved) / total_turns * 100.0) if total_turns else 100.0
    )
    print(
        f"\n[{mode}] Processed {len(episode_ids) - len(missing_json)}/{len(episode_ids)} episodes | "
        f"Chunks: {total_chunks:,} | Turns: {total_turns:,} | "
        f"Resolved speaker turns: {resolved_pct:.1f}% ({total_unresolved:,} unresolved)"
    )
    if missing_json:
        print(f"Episodes missing local JSON ({len(missing_json)}): {', '.join(missing_json)}")


if __name__ == "__main__":
    main()
