import argparse
from pathlib import Path
from typing import List

from ingestion.downloader import download_video
from ingestion.transcriber import transcribe_video

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[4] / "data" / "samples"


def _load_urls(url: str | None, urls_file: Path | None) -> List[str]:
    if url:
        return [url.strip()]
    assert urls_file is not None
    lines = urls_file.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def run_pipeline():
    print("Starting WhisperX ingestion pipeline...")
    parser = argparse.ArgumentParser(
        description="Process podcast episodes with WhisperX."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--url", type=str, help="Single podcast episode YouTube URL"
    )
    input_group.add_argument(
        "--urls-file",
        type=Path,
        help="Path to a text file with one YouTube URL per line",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save downloaded audio and transcript JSONs (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run transcription even if the output JSON already exists",
    )
    args = parser.parse_args()

    urls = _load_urls(args.url, args.urls_file)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx, episode_url in enumerate(urls, start=1):
        print(f"\n[{idx}/{len(urls)}] Starting ingestion pipeline for: {episode_url}")
        print(f"Downloading audio from URL: {episode_url} to directory: {output_dir}")
        downloaded_file = download_video(episode_url, output_dir)
        print(f"Downloaded file to: {downloaded_file}")

        expected_json = downloaded_file.with_suffix(".json")
        if expected_json.exists() and not args.overwrite:
            print(f"Skipping transcription; output already exists: {expected_json}")
            continue

        print(f"Beginning transcription, alignment, and diarization of: {downloaded_file}")
        transcription = transcribe_video(downloaded_file)
        print(f"Transcription processing completed. Output: {transcription}")


if __name__ == "__main__":
    run_pipeline()