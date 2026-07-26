"""Media probing — extract metadata from media files via ffprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING

from klipto.exceptions import FFmpegNotFoundError, InvalidMediaError
from klipto.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class MediaInfo:
    """Metadata extracted from a media file."""

    path: Path
    duration: float
    has_video: bool
    has_audio: bool
    video_codec: str | None = None
    audio_codec: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    width: int | None = None
    height: int | None = None


def validate_ffmpeg(ffmpeg_path: str = "ffmpeg") -> None:
    """Verify that ffmpeg and ffprobe are available.

    Args:
        ffmpeg_path: Path or name of the ffmpeg binary.

    Raises:
        FFmpegNotFoundError: If ffmpeg or ffprobe cannot be found.
    """
    ffprobe_path = ffmpeg_path.replace("ffmpeg", "ffprobe")
    for binary in (ffmpeg_path, ffprobe_path):
        if shutil.which(binary) is None:
            raise FFmpegNotFoundError(
                f"'{binary}' not found on PATH. Install FFmpeg: https://ffmpeg.org/download.html"
            )


def probe(path: Path, *, ffmpeg_path: str = "ffmpeg") -> MediaInfo:
    """Probe a media file and return its metadata.

    Args:
        path: Path to the media file.
        ffmpeg_path: Path or name of the ffmpeg binary.

    Returns:
        MediaInfo with extracted metadata.

    Raises:
        InvalidMediaError: If the file does not exist or cannot be probed.
        FFmpegNotFoundError: If ffprobe is not available.
    """
    if not path.exists():
        raise InvalidMediaError(f"File not found: {path}")

    ffprobe_bin = ffmpeg_path.replace("ffmpeg", "ffprobe")
    validate_ffmpeg(ffmpeg_path)

    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]

    log.debug("probing_media", path=str(path))

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except subprocess.CalledProcessError as exc:
        raise InvalidMediaError(f"ffprobe failed for '{path}': {exc.stderr}") from exc
    except subprocess.TimeoutExpired as exc:
        raise InvalidMediaError(f"ffprobe timed out for '{path}'") from exc

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise InvalidMediaError(f"Invalid ffprobe output for '{path}'") from exc

    streams: list[dict[str, object]] = data.get("streams", [])
    fmt: dict[str, object] = data.get("format", {})

    video_stream: dict[str, object] | None = None
    audio_stream: dict[str, object] | None = None

    for stream in streams:
        codec_type = stream.get("codec_type")
        if codec_type == "video" and video_stream is None:
            video_stream = stream
        elif codec_type == "audio" and audio_stream is None:
            audio_stream = stream

    duration_str = fmt.get("duration")
    if duration_str is None and audio_stream:
        duration_str = audio_stream.get("duration")
    if duration_str is None and video_stream:
        duration_str = video_stream.get("duration")

    try:
        duration = float(str(duration_str)) if duration_str else 0.0
    except (ValueError, TypeError):
        duration = 0.0

    def _get(
        stream: dict[str, object] | None,
        key: str,
    ) -> str | None:
        if stream and key in stream:
            return str(stream[key])
        return None

    info = MediaInfo(
        path=path,
        duration=duration,
        has_video=video_stream is not None,
        has_audio=audio_stream is not None,
        video_codec=_get(video_stream, "codec_name"),
        audio_codec=_get(audio_stream, "codec_name"),
        sample_rate=(int(_get(audio_stream, "sample_rate") or "0") or None),
        channels=(int(_get(audio_stream, "channels") or "0") or None),
        width=(int(_get(video_stream, "width") or "0") or None),
        height=(int(_get(video_stream, "height") or "0") or None),
    )

    log.info(
        "media_probed",
        path=str(path),
        duration=info.duration,
        has_video=info.has_video,
        has_audio=info.has_audio,
    )

    return info
