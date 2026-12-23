from pathlib import Path
import re

import yt_dlp

_VALID_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{6,32}$")


def download_video(url: str, output_dir: Path) -> Path:
    """
    Download the video from the given URL and save it to the specified output directory.

    Args:
        url (str): The URL of the video to download.
        output_dir (Path): The directory where the downloaded video will be saved.

    Returns:
        Path: The path to the downloaded video file.
    """
    resolved_dir = output_dir.resolve()
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': str(resolved_dir / '%(id)s.%(ext)s'),
        'js_runtimes': {'deno': {}, 'node': {}},
        'remote_components': ['ejs:github'],
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '128',
        }],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info_dict = ydl.extract_info(url, download=True)

    video_id = str(info_dict.get('id', '')).strip()
    if not _VALID_VIDEO_ID.match(video_id):
        raise ValueError(f"Refusing unexpected video ID from yt-dlp: {video_id!r}")

    target_path = (resolved_dir / f"{video_id}.mp3").resolve()
    if not target_path.is_relative_to(resolved_dir):
        raise ValueError(f"Resolved audio path escapes output directory: {target_path}")
    return target_path