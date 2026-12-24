from pathlib import Path
import re
from typing import Optional

import yt_dlp

_VALID_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{6,32}$")


def download_video(
    url: str,
    output_dir: Path,
    cookies_file: Optional[Path] = None,
    cookies_from_browser: Optional[str] = None,
) -> Path:
    """
    Download the video from the given URL and save it to the specified output directory.

    Args:
        url (str): The URL of the video to download.
        output_dir (Path): The directory where the downloaded video will be saved.
        cookies_file (Optional[Path]): Path to a Netscape-format cookies.txt file for YouTube auth.
        cookies_from_browser (Optional[str]): Browser name (e.g. 'firefox', 'edge', 'chrome') for yt-dlp cookies.

    Returns:
        Path: The path to the downloaded video file.
    """
    resolved_dir = output_dir.resolve()
    ydl_opts: dict = {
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
    if cookies_file is not None:
        resolved_cookies = cookies_file.resolve()
        if not resolved_cookies.is_file():
            raise FileNotFoundError(f"Cookies file not found: {resolved_cookies}")
        ydl_opts['cookiefile'] = str(resolved_cookies)
    elif cookies_from_browser:
        ydl_opts['cookiesfrombrowser'] = (cookies_from_browser.strip(),)
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info_dict = ydl.extract_info(url, download=True)

    video_id = str(info_dict.get('id', '')).strip()
    if not _VALID_VIDEO_ID.match(video_id):
        raise ValueError(f"Refusing unexpected video ID from yt-dlp: {video_id!r}")

    target_path = (resolved_dir / f"{video_id}.mp3").resolve()
    if not target_path.is_relative_to(resolved_dir):
        raise ValueError(f"Resolved audio path escapes output directory: {target_path}")
    return target_path