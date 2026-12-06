"""Parameter sweep for HybridSemanticChunker across Golden Sample transcript JSONs.

Sweeps:
  - window_size in [1, 2]
  - breakpoint_percentile in [75.0, 80.0, 85.0]
  - max_tokens = 400 (configurable)

Reuses sliding-window embeddings per (episode, window_size) across percentiles so
OpenAI embedding calls are only made once per window size per episode.

Usage:
  cd services/ingestion
  $env:OPENAI_API_KEY = "sk-..."
  uv run python run_sweep.py
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import tiktoken

from ingestion.chunker import HybridSemanticChunker

DEFAULT_SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "samples"
WINDOW_SIZES = [1, 2, 3]
BREAKPOINT_PERCENTILES = [90.0, 93.0, 95.0, 96.0, 97.0]
TARGET_RATIO_MIN = 75.0
TARGET_RATIO_MAX = 80.0


def load_sample_transcripts(samples_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    if not samples_dir.exists():
        raise FileNotFoundError(f"Samples directory does not exist: {samples_dir}")

    json_files = sorted(samples_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(
            f"No transcript JSON files found in {samples_dir}. "
            "Run the transcription pipeline first to generate the 3 Golden Sample JSONs."
        )

    transcripts: Dict[str, List[Dict[str, Any]]] = {}
    for path in json_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        segments = payload.get("segments", [])
        # Filter out empty segments if any
        segments = [s for s in segments if s.get("text", "").strip()]
        transcripts[path.stem] = segments
    return transcripts


def summarize_chunks(
    chunks: List[Dict[str, Any]],
    tokenizer: tiktoken.Encoding,
) -> Dict[str, Any]:
    total = len(chunks)
    if total == 0:
        return {
            "total_chunks": 0,
            "semantic_splits": 0,
            "max_tokens_splits": 0,
            "semantic_split_ratio": 0.0,
            "avg_tokens": 0.0,
            "p95_tokens": 0.0,
            "max_chunk_tokens": 0,
        }

    semantic_splits = sum(
        1 for c in chunks if c["metadata"].get("split_reason") == "semantic"
    )
    max_tokens_splits = sum(
        1 for c in chunks if c["metadata"].get("split_reason") == "max_tokens"
    )
    token_counts = [len(tokenizer.encode(c["text_content"])) for c in chunks]

    return {
        "total_chunks": total,
        "semantic_splits": semantic_splits,
        "max_tokens_splits": max_tokens_splits,
        "semantic_split_ratio": (semantic_splits / total) * 100.0,
        "avg_tokens": float(np.mean(token_counts)),
        "p95_tokens": float(np.percentile(token_counts, 95)),
        "max_chunk_tokens": int(max(token_counts)),
    }


def run_sweep(
    samples_dir: Path,
    window_sizes: List[int] = WINDOW_SIZES,
    percentiles: List[float] = BREAKPOINT_PERCENTILES,
    max_tokens: int = 400,
) -> List[Dict[str, Any]]:
    transcripts = load_sample_transcripts(samples_dir)
    print(f"Loaded {len(transcripts)} Golden Sample transcript(s) from {samples_dir}:")
    for episode_id, segments in transcripts.items():
        print(f"  - {episode_id}: {len(segments)} segments")

    tokenizer = tiktoken.get_encoding("cl100k_base")
    results: List[Dict[str, Any]] = []

    for window_size in window_sizes:
        print(f"\n=== Precomputing embeddings for window_size={window_size} ===")
        embedder = HybridSemanticChunker(
            window_size=window_size,
            breakpoint_percentile=percentiles[0],
            max_tokens=max_tokens,
        )
        embeddings_by_episode: Dict[str, List[List[float]]] = {}
        for episode_id, segments in transcripts.items():
            if len(segments) > 1:
                print(f"  Episode {episode_id} ({len(segments)} segments)...")
                embeddings_by_episode[episode_id] = embedder._get_window_embeddings(segments)
            else:
                embeddings_by_episode[episode_id] = []

        for percentile in percentiles:
            chunker = HybridSemanticChunker(
                openai_client=embedder.client,
                window_size=window_size,
                breakpoint_percentile=percentile,
                max_tokens=max_tokens,
            )

            all_chunks: List[Dict[str, Any]] = []
            per_episode: Dict[str, Dict[str, Any]] = {}

            for episode_id, segments in transcripts.items():
                youtube_base_url = f"https://www.youtube.com/watch?v={episode_id}"
                ep_chunks = chunker.chunk_transcript(
                    sentences=segments,
                    episode_id=episode_id,
                    youtube_base_url=youtube_base_url,
                    precomputed_embeddings=embeddings_by_episode[episode_id]
                    if len(segments) > 1
                    else None,
                )
                all_chunks.extend(ep_chunks)
                per_episode[episode_id] = summarize_chunks(ep_chunks, tokenizer)

            aggregate = summarize_chunks(all_chunks, tokenizer)
            results.append(
                {
                    "window_size": window_size,
                    "breakpoint_percentile": percentile,
                    "max_tokens": max_tokens,
                    "aggregate": aggregate,
                    "per_episode": per_episode,
                }
            )

    return results


def print_summary_table(results: List[Dict[str, Any]]) -> None:
    print("\n" + "=" * 102)
    print(
        f"{'Win':>3} | {'Pct':>5} | {'Chunks':>6} | {'Semantic':>8} | "
        f"{'MaxTok':>6} | {'Sem Ratio':>9} | {'Avg Tok':>7} | {'P95 Tok':>7} | {'Max Tok':>7} | Status"
    )
    print("-" * 102)
    for row in results:
        agg = row["aggregate"]
        ratio = agg["semantic_split_ratio"]
        in_target = TARGET_RATIO_MIN <= ratio <= TARGET_RATIO_MAX
        status = "TARGET (75-80%)" if in_target else ""
        print(
            f"{row['window_size']:>3} | "
            f"{row['breakpoint_percentile']:>5.1f} | "
            f"{agg['total_chunks']:>6} | "
            f"{agg['semantic_splits']:>8} | "
            f"{agg['max_tokens_splits']:>6} | "
            f"{ratio:>8.1f}% | "
            f"{agg['avg_tokens']:>7.1f} | "
            f"{agg['p95_tokens']:>7.1f} | "
            f"{agg['max_chunk_tokens']:>7} | "
            f"{status}"
        )
    print("=" * 102)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep HybridSemanticChunker parameters across Golden Sample JSONs."
    )
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=DEFAULT_SAMPLES_DIR,
        help=f"Directory containing raw WhisperX sample JSONs (default: {DEFAULT_SAMPLES_DIR})",
    )
    parser.add_argument(
        "--window-sizes",
        type=int,
        nargs="+",
        default=WINDOW_SIZES,
        help=f"Sliding window sizes to sweep (default: {WINDOW_SIZES})",
    )
    parser.add_argument(
        "--percentiles",
        type=float,
        nargs="+",
        default=BREAKPOINT_PERCENTILES,
        help=f"Breakpoint percentiles to sweep (default: {BREAKPOINT_PERCENTILES})",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=400,
        help="Hard token cap per chunk (default: 400)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full sweep results as JSON",
    )
    args = parser.parse_args()

    results = run_sweep(
        args.samples_dir.resolve(),
        window_sizes=args.window_sizes,
        percentiles=args.percentiles,
        max_tokens=args.max_tokens,
    )
    print_summary_table(results)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved detailed sweep results to {args.output_json}")


if __name__ == "__main__":
    main()
