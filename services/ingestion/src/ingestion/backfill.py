"""Pausable, resumable Stage 2 archive backfill orchestrator for The Brilliantly Dumb Show.

Designed for multi-session / lower-wattage USB-C laptop runs:
  - Fetches & saves a persistent episode manifest from a YouTube channel or playlist (oldest -> newest by default).
  - Tracks per-episode progress in `data/backfill_state.json` (transcribed -> loaded -> resolved).
  - Press Ctrl+C once to pause gracefully after the current step finishes (no partial/corrupted state).
  - Come back hours or days later and run `uv run backfill` to resume seamlessly where you left off.
  - Supports `--max-episodes N`, `--cooldown-seconds`, `--batch-size 8`, and auto-deletes MP3s after transcription.

Usage:
  cd services/ingestion
  # 1. Build the episode manifest once (oldest -> newest, filtering out Shorts/clips < 20 min):
  uv run backfill --channel-url "https://www.youtube.com/@TheBrilliantlyDumbShow/videos" --init-only

  # 2. Check progress anytime:
  uv run backfill --status

  # 3. Run a session (e.g. 5 episodes, lower GPU batch size, 30s thermal cooldown between episodes):
  uv run backfill --max-episodes 5 --batch-size 8 --cooldown-seconds 30
"""

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time
from typing import Any, Dict, List, Optional

import psycopg
import yt_dlp
from openai import OpenAI
from pgvector.psycopg import register_vector

from ingestion.chunker import HybridSemanticChunker
from ingestion.db_loader import (
    REPO_ROOT,
    _load_env_file,
    load_episode_json,
)
from ingestion.downloader import download_video
from ingestion.speaker_resolver import (
    CONFIDENCE_RANK,
    DEFAULT_MODEL as RESOLVER_MODEL,
    _build_turns_from_json,
    _format_transcript_sample,
    _get_unresolved_episodes,
    apply_speaker_updates,
    resolve_episode_speakers,
)
from ingestion.transcriber import transcribe_video

DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUTPUT_DIR = DATA_DIR / "archive"
DEFAULT_MANIFEST_PATH = DATA_DIR / "backfill_manifest.json"
DEFAULT_STATE_PATH = DATA_DIR / "backfill_state.json"

_PAUSE_REQUESTED = False


def _handle_sigint(signum, frame):
    global _PAUSE_REQUESTED
    if _PAUSE_REQUESTED:
        print("\n[ABORT] Second Ctrl+C received — exiting immediately.")
        raise KeyboardInterrupt
    _PAUSE_REQUESTED = True
    print(
        "\n[PAUSE REQUESTED] Will finish the current step cleanly, save checkpoint, and exit. "
        "(Press Ctrl+C again to abort immediately.)"
    )


def _auto_load_local_credentials() -> None:
    """Load DATABASE_URL from .env.local and optional HF_TOKEN / OPENAI_API_KEY from .env/*.txt."""
    _load_env_file(REPO_ROOT / ".env.local")

    hf_file = REPO_ROOT / ".env" / "hf_token.txt"
    if not os.getenv("HF_TOKEN") and hf_file.is_file():
        os.environ["HF_TOKEN"] = hf_file.read_text(encoding="utf-8").strip()

    openai_file = REPO_ROOT / ".env" / "openai-api-key-bds.txt"
    if not os.getenv("OPENAI_API_KEY") and openai_file.is_file():
        os.environ["OPENAI_API_KEY"] = openai_file.read_text(encoding="utf-8").strip()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def fetch_channel_manifest(
    channel_url: str,
    min_duration_seconds: int = 1200,
    order: str = "oldest",
) -> List[Dict[str, Any]]:
    """Fetch video metadata via yt-dlp --flat-playlist without downloading audio."""
    print(f"Fetching episode list from: {channel_url}")
    ydl_opts = {
        "extract_flat": True,
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"deno": {}, "node": {}},
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_url, download=False)

    raw_entries = info.get("entries", []) if isinstance(info, dict) else []
    episodes: List[Dict[str, Any]] = []
    skipped_short = 0

    for entry in raw_entries:
        if not entry:
            continue
        vid = entry.get("id")
        if not vid:
            continue
        duration = entry.get("duration")
        if duration is not None and duration < min_duration_seconds:
            skipped_short += 1
            continue
        episodes.append(
            {
                "episode_id": vid,
                "title": entry.get("title") or vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "duration_seconds": duration,
            }
        )

    # YouTube channel /videos tab returns newest -> oldest; reverse for chronological Episode 1 -> latest
    if order == "oldest":
        episodes.reverse()

    print(
        f"Discovered {len(episodes)} full-length episode(s) "
        f"(filtered out {skipped_short} clip(s) under {min_duration_seconds // 60} min)."
    )
    return episodes


def _find_existing_transcript(episode_id: str, output_dir: Path) -> Optional[Path]:
    """Check archive dir and golden samples dir for an existing raw WhisperX JSON."""
    for folder in (output_dir, DATA_DIR / "samples"):
        candidate = folder / f"{episode_id}.json"
        if candidate.is_file():
            return candidate
    return None


def _get_loaded_episode_ids(conn: psycopg.Connection) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT episode_id FROM chunks")
        return {row[0] for row in cur.fetchall()}


def _render_progress_bar(done: int, total: int, width: int = 26) -> str:
    if total <= 0:
        return "[" + "░" * width + "] 0/0 (0.0%)"
    ratio = min(1.0, max(0.0, done / total))
    filled = int(round(ratio * width))
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {done}/{total} ({ratio * 100:.1f}%)"


def print_progress_report(
    manifest: List[Dict[str, Any]],
    state: Dict[str, Any],
    db_loaded_ids: Optional[set[str]] = None,
) -> None:
    ep_states: Dict[str, Dict[str, Any]] = state.get("episodes", {})
    total = len(manifest)
    completed = 0
    failed = 0
    in_progress = 0
    durations_sec: List[float] = []

    for ep in manifest:
        ep_id = ep["episode_id"]
        st = ep_states.get(ep_id, {})
        status = st.get("status", "pending")
        if status == "completed" or (db_loaded_ids and ep_id in db_loaded_ids and status == "pending"):
            completed += 1
        elif status == "failed":
            failed += 1
        elif status in ("transcribed", "loaded"):
            in_progress += 1
        if st.get("elapsed_seconds"):
            durations_sec.append(float(st["elapsed_seconds"]))

    remaining = max(0, total - completed - failed)
    avg_min = (sum(durations_sec) / len(durations_sec) / 60.0) if durations_sec else None
    eta_str = (
        f"avg {avg_min:.1f}m/ep | ETA ~{(avg_min * remaining) / 60.0:.1f}h"
        if avg_min is not None
        else "ETA calibrating after first episode"
    )

    print("\n" + "=" * 86)
    print(f"BACKFILL PROGRESS: {_render_progress_bar(completed, total)}")
    print(
        f"  Completed: {completed} | Remaining: {remaining} | "
        f"Partial: {in_progress} | Failed: {failed}"
    )
    print(f"  Timing:    {eta_str}")
    print("=" * 86)


def _get_battery_percent() -> Optional[int]:
    """Return current battery percentage (0-100) on Windows via Win32 API, or None if unavailable."""
    if sys.platform != "win32":
        return None

    class _SystemPowerStatus(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_byte),
            ("BatteryFlag", ctypes.c_byte),
            ("BatteryLifePercent", ctypes.c_byte),
            ("SystemStatusFlag", ctypes.c_byte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        ]

    status = _SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    pct = status.BatteryLifePercent & 0xFF
    # 255 means unknown / no battery (e.g., desktop PC)
    if pct == 255 or pct > 100:
        return None
    return int(pct)


def _wait_for_battery_if_low(
    min_battery: int,
    resume_battery: int,
    poll_seconds: int = 30,
) -> None:
    """Pause GPU work when battery drops below min_battery until it charges to resume_battery."""
    if min_battery <= 0 or _PAUSE_REQUESTED:
        return
    pct = _get_battery_percent()
    if pct is None or pct >= min_battery:
        return

    print(
        f"\n  [BATTERY GUARD] Battery at {pct}% (< {min_battery}%). "
        f"Pausing GPU work until battery reaches {resume_battery}% (Ctrl+C to exit cleanly)..."
    )
    while not _PAUSE_REQUESTED:
        pct = _get_battery_percent()
        if pct is None or pct >= resume_battery:
            print(f"\n  [BATTERY GUARD] Battery reached {pct}% (>= {resume_battery}%). Resuming backfill!")
            return
        print(f"    waiting for charge: {pct}% / {resume_battery}%...", end="\r", flush=True)
        for _ in range(poll_seconds):
            if _PAUSE_REQUESTED:
                return
            time.sleep(1)


def _wait_for_internet(host: str = "www.youtube.com", port: int = 443, poll_seconds: int = 30) -> bool:
    """Block until DNS/internet is reachable again (returns False if user requested pause)."""
    try:
        socket.getaddrinfo(host, port)
        return True
    except OSError:
        pass

    print(
        f"\n  [NETWORK GUARD] Internet/DNS unreachable ({host}). "
        "Pausing backfill until connection returns (Ctrl+C to exit cleanly)..."
    )
    while not _PAUSE_REQUESTED:
        try:
            socket.getaddrinfo(host, port)
            print("\n  [NETWORK GUARD] Internet connection restored! Resuming backfill.")
            return True
        except OSError:
            print("    waiting for internet connection...", end="\r", flush=True)
            for _ in range(poll_seconds):
                if _PAUSE_REQUESTED:
                    return False
                time.sleep(1)
    return False


def _interruptible_cooldown(seconds: int) -> None:
    if seconds <= 0 or _PAUSE_REQUESTED:
        return
    print(f"  [Cooldown] Resting {seconds}s for laptop thermals/battery (Ctrl+C to pause)...")
    for remaining in range(seconds, 0, -1):
        if _PAUSE_REQUESTED:
            return
        if remaining % 10 == 0 or remaining <= 5:
            print(f"    resuming in {remaining}s...", end="\r", flush=True)
        time.sleep(1)
    print(" " * 40, end="\r", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pausable, resumable Stage 2 backfill for The Brilliantly Dumb Show."
    )
    parser.add_argument(
        "--channel-url",
        type=str,
        default=None,
        help="YouTube channel /videos or playlist URL to build or refresh the episode manifest",
    )
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="Re-fetch the YouTube manifest even if data/backfill_manifest.json already exists",
    )
    parser.add_argument(
        "--min-duration",
        type=int,
        default=1200,
        help="Minimum video length in seconds to include (default: 1200 = 20 min, skips Shorts/clips)",
    )
    parser.add_argument(
        "--order",
        choices=["oldest", "newest"],
        default="oldest",
        help="Episode processing order when creating manifest (default: oldest = start from Ep 1)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to episode manifest JSON (default: {DEFAULT_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=DEFAULT_STATE_PATH,
        help=f"Path to resumable checkpoint state JSON (default: {DEFAULT_STATE_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for raw WhisperX transcript JSONs (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Stop cleanly after processing N episodes this session (great for USB-C / overnight chunks)",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=int,
        default=30,
        help="Seconds to pause between episodes for laptop thermals/battery (default: 30)",
    )
    parser.add_argument(
        "--min-battery",
        type=int,
        default=20,
        help="Pause GPU work if laptop battery falls below this %% (default: 20; 0 to disable)",
    )
    parser.add_argument(
        "--resume-battery",
        type=int,
        default=50,
        help="Resume GPU work once laptop battery charges back to this %% (default: 50)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="WhisperX GPU batch size (default: 8 for lower USB-C power draw; use 16 on full AC)",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep downloaded .mp3 files after transcription (default: delete .mp3 to save disk space)",
    )
    parser.add_argument(
        "--skip-resolve",
        action="store_true",
        help="Skip gpt-4o speaker resolution step (you can run `uv run resolve-speakers` later)",
    )
    parser.add_argument(
        "--min-confidence",
        choices=["low", "medium", "high"],
        default="high",
        help="Minimum confidence for automatic speaker resolution (default: high)",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry episodes previously marked as failed",
    )
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Only build/update the episode manifest and exit without transcribing",
    )
    parser.add_argument(
        "--cookies",
        type=Path,
        default=None,
        help="Path to a Netscape-format cookies.txt file for authenticated YouTube downloads",
    )
    parser.add_argument(
        "--cookies-from-browser",
        type=str,
        default=None,
        help="Browser name to load YouTube cookies from (e.g., firefox, edge, chrome)",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print current backfill progress summary and exit",
    )
    args = parser.parse_args()

    _auto_load_local_credentials()

    # 1. Load or create manifest
    manifest_path = args.manifest.resolve()
    state_path = args.state.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.channel_url and (args.refresh_manifest or not manifest_path.is_file()):
        manifest = fetch_channel_manifest(
            channel_url=args.channel_url,
            min_duration_seconds=args.min_duration,
            order=args.order,
        )
        _save_json_atomic(manifest_path, manifest)
        print(f"Saved manifest ({len(manifest)} episodes) to {manifest_path}")
    elif manifest_path.is_file():
        manifest = _load_json(manifest_path, [])
    else:
        raise FileNotFoundError(
            f"No manifest found at {manifest_path}. "
            "Run once with --channel-url <youtube_channel_or_playlist_url> --init-only"
        )

    state: Dict[str, Any] = _load_json(state_path, {"episodes": {}})
    ep_states: Dict[str, Dict[str, Any]] = state.setdefault("episodes", {})

    database_url = os.getenv("DATABASE_URL", "").strip().strip('"').strip("'")
    db_loaded_ids: set[str] = set()
    if database_url:
        try:
            with psycopg.connect(database_url) as conn:
                db_loaded_ids = _get_loaded_episode_ids(conn)
        except Exception as exc:
            print(f"Warning: could not check Neon DB for existing episodes: {exc}")

    # Sync any episodes already in Neon (e.g. the 3 Golden Samples!) into state as completed
    synced_existing = 0
    for ep in manifest:
        ep_id = ep["episode_id"]
        if ep_id in db_loaded_ids and ep_states.get(ep_id, {}).get("status") != "completed":
            ep_states[ep_id] = {
                **ep_states.get(ep_id, {}),
                "status": "completed",
                "title": ep.get("title"),
                "updated_at": _utc_now(),
            }
            synced_existing += 1
    if synced_existing:
        _save_json_atomic(state_path, state)
        print(f"Synced {synced_existing} already-loaded episode(s) from Neon into {state_path.name}.")

    print_progress_report(manifest, state, db_loaded_ids)

    if args.init_only or args.status:
        return

    if not database_url:
        raise ValueError("DATABASE_URL is required (set in .env.local or environment).")
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is required (set in environment or .env/openai-api-key-bds.txt).")
    if not os.getenv("HF_TOKEN"):
        raise ValueError("HF_TOKEN is required for Pyannote (set in environment or .env/hf_token.txt).")

    signal.signal(signal.SIGINT, _handle_sigint)

    openai_client = OpenAI()
    chunker = HybridSemanticChunker(openai_client=openai_client)
    min_rank = CONFIDENCE_RANK[args.min_confidence]
    processed_this_session = 0

    consecutive_bot_errors = 0
    for idx, ep in enumerate(manifest, start=1):
        if _PAUSE_REQUESTED:
            break
        if args.max_episodes is not None and processed_this_session >= args.max_episodes:
            print(f"\nReached --max-episodes={args.max_episodes} for this session. Pausing cleanly.")
            break

        ep_id = ep["episode_id"]
        ep_title = ep.get("title") or ep_id
        ep_url = ep["url"]
        st = ep_states.get(ep_id, {})
        status = st.get("status", "pending")

        if status == "completed":
            continue
        if status == "failed" and not args.retry_failed:
            continue

        _wait_for_battery_if_low(args.min_battery, args.resume_battery)
        if _PAUSE_REQUESTED:
            break
        if not _wait_for_internet():
            break

        ep_started = time.perf_counter()
        bat_pct = _get_battery_percent()
        bat_label = f" | Battery: {bat_pct}%" if bat_pct is not None else ""
        print(f"\n[{idx}/{len(manifest)}] Processing: {ep_title} ({ep_id}){bat_label}")

        try:
            # Stage 1: Download + Transcribe + Diarize (skip if JSON already exists)
            transcript_path = _find_existing_transcript(ep_id, output_dir)
            if transcript_path is None:
                print("  [1/4] Downloading audio...")
                audio_path = download_video(
                    ep_url,
                    output_dir,
                    cookies_file=args.cookies,
                    cookies_from_browser=args.cookies_from_browser,
                )

                if _PAUSE_REQUESTED:
                    print("  [Paused before GPU transcription]")
                    break

                print(f"  [2/4] Transcribing, aligning & diarizing on RTX 4060 (batch_size={args.batch_size})...")
                transcript_path = transcribe_video(audio_path, batch_size=args.batch_size)

                # Embed YouTube title in the saved JSON for clean DB upserts
                payload = json.loads(transcript_path.read_text(encoding="utf-8"))
                if ep_title and not payload.get("title"):
                    payload["title"] = ep_title
                    transcript_path.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

                if not args.keep_audio and audio_path.is_file():
                    audio_path.unlink(missing_ok=True)
                    print(f"  Deleted temporary audio file ({audio_path.name}).")

                ep_states[ep_id] = {
                    "status": "transcribed",
                    "title": ep_title,
                    "transcript_path": str(transcript_path),
                    "updated_at": _utc_now(),
                }
                _save_json_atomic(state_path, state)
            else:
                print(f"  [1-2/4] Reusing existing transcript: {transcript_path.name}")

            if _PAUSE_REQUESTED:
                print("  [Paused after transcription checkpoint]")
                break

            # Open a fresh Neon connection per episode so Neon scale-to-zero never drops
            # an idle connection while WhisperX is running on the GPU.
            with psycopg.connect(database_url) as conn:
                register_vector(conn)

                # Stage 2: Chunk, embed & load into Neon
                if ep_states.get(ep_id, {}).get("status") != "loaded":
                    print("  [3/4] Chunking, embedding & loading into Neon...")
                    load_episode_json(
                        conn=conn,
                        json_path=transcript_path,
                        chunker=chunker,
                        openai_client=openai_client,
                        overwrite=False,
                    )
                    ep_states[ep_id] = {
                        **ep_states.get(ep_id, {}),
                        "status": "loaded",
                        "title": ep_title,
                        "updated_at": _utc_now(),
                    }
                    _save_json_atomic(state_path, state)

                if _PAUSE_REQUESTED:
                    print("  [Paused after Neon load checkpoint]")
                    break

                # Stage 3: Async speaker resolution via gpt-4o
                if not args.skip_resolve:
                    unresolved = _get_unresolved_episodes(conn, episode_id=ep_id)
                    target_speakers = unresolved.get(ep_id, [])
                    if target_speakers:
                        print(f"  [4/4] Resolving {len(target_speakers)} speaker label(s) via {RESOLVER_MODEL}...")
                        turns = _build_turns_from_json(transcript_path)
                        sample_text = _format_transcript_sample(turns, target_speakers)
                        mappings = resolve_episode_speakers(
                            client=openai_client,
                            episode_id=ep_id,
                            target_speakers=target_speakers,
                            transcript_sample=sample_text,
                            model=RESOLVER_MODEL,
                        )
                        accepted: Dict[str, str] = {}
                        for spk in target_speakers:
                            info = mappings.get(spk, {})
                            name = str(info.get("name", "UNKNOWN")).strip()
                            conf = str(info.get("confidence", "low")).strip().lower()
                            if (
                                name
                                and name.upper() != "UNKNOWN"
                                and not name.upper().startswith("SPEAKER_")
                                and CONFIDENCE_RANK.get(conf, 0) >= min_rank
                            ):
                                accepted[spk] = name
                        if accepted:
                            updated = apply_speaker_updates(conn, ep_id, accepted)
                            print(f"  Resolved speakers: {accepted} ({updated} chunks updated)")
                    else:
                        print("  [4/4] Speakers already resolved.")

            elapsed = round(time.perf_counter() - ep_started, 1)
            ep_states[ep_id] = {
                **ep_states.get(ep_id, {}),
                "status": "completed",
                "title": ep_title,
                "elapsed_seconds": elapsed,
                "updated_at": _utc_now(),
            }
            _save_json_atomic(state_path, state)
            processed_this_session += 1
            consecutive_bot_errors = 0
            print(f"  Completed {ep_id} in {elapsed / 60.0:.1f} min.")
            print_progress_report(manifest, state)

            if (
                not _PAUSE_REQUESTED
                and (args.max_episodes is None or processed_this_session < args.max_episodes)
            ):
                _interruptible_cooldown(args.cooldown_seconds)

        except KeyboardInterrupt:
            print("\nInterrupted! Saving state...")
            _save_json_atomic(state_path, state)
            break
        except Exception as exc:
            ep_states[ep_id] = {
                **ep_states.get(ep_id, {}),
                "status": "failed",
                "title": ep_title,
                "error": str(exc),
                "updated_at": _utc_now(),
            }
            _save_json_atomic(state_path, state)
            err_lower = str(exc).lower()
            if "sign in to confirm" in err_lower or "not a bot" in err_lower:
                consecutive_bot_errors += 1
                print(
                    f"  [ERROR] Episode {ep_id} hit YouTube bot check "
                    f"({consecutive_bot_errors}/3 consecutive)."
                )
                if consecutive_bot_errors >= 3:
                    print(
                        "\n[RATE LIMIT GUARD] 3 consecutive YouTube sign-in / bot-check errors.\n"
                        "  Pausing cleanly so remaining episodes aren't marked failed.\n"
                        "  Resume later with --retry-failed, or pass --cookies <path-to-cookies.txt> "
                        "(or --cookies-from-browser firefox) with --cooldown-seconds 30."
                    )
                    break
            else:
                consecutive_bot_errors = 0
                print(f"  [ERROR] Episode {ep_id} failed: {exc} (saved to state; continuing)")

    print("\nSession ended cleanly. Final progress:")
    print_progress_report(manifest, state)


if __name__ == "__main__":
    main()
