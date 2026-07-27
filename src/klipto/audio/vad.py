"""Voice Activity Detection and silence removal using Silero VAD."""

from __future__ import annotations

import ffmpeg  # type: ignore

try:
    from silero_vad import (  # type: ignore
        get_speech_timestamps,
        load_silero_vad,
        read_audio,
    )
except ImportError:
    pass

from typing import TYPE_CHECKING

from klipto.exceptions import InvalidMediaError
from klipto.logging import get_logger
from klipto.media.probe import probe

if TYPE_CHECKING:
    import typing
from pathlib import Path

log = get_logger(__name__)


def detect_speech(audio_path: Path) -> list[dict[str, float]]:
    """Detect speech in an audio file.

    Args:
        audio_path: Path to the audio or video file.

    Returns:
        A list of dictionaries with 'start' and 'end' keys (in seconds)
        representing the segments where speech was detected.

    Raises:
        FileNotFoundError: If the file does not exist.
        InvalidMediaError: If the file has no audio stream.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    info = probe(audio_path)
    if not info.has_audio:
        raise InvalidMediaError(f"No audio stream found in {audio_path}")

    log.info("detecting_speech", path=str(audio_path))

    model = load_silero_vad()
    wav = read_audio(str(audio_path))

    # get_speech_timestamps returns list of dicts: {'start': float, 'end': float}
    timestamps = get_speech_timestamps(wav, model, return_seconds=True)

    log.info("speech_detected", segments=len(timestamps))
    return typing.cast(list[dict[str, float]], timestamps)


def remove_silence(audio_path: Path, output_path: Path) -> Path:
    """Remove silence from an audio/video file based on speech timestamps.

    Args:
        audio_path: Input file.
        output_path: Output file.

    Returns:
        The path to the output file.
    """
    timestamps = detect_speech(audio_path)

    if not timestamps:
        log.warning("no_speech_detected_for_removal", path=str(audio_path))
        raise RuntimeError(f"No speech detected in {audio_path}")

    info = probe(audio_path)

    # We build a complex filtergraph to slice and concat
    in_file = ffmpeg.input(str(audio_path))
    streams = []

    for segment in timestamps:
        start = segment["start"]
        end = segment["end"]

        if info.has_video:
            v_seg = in_file.video.filter("trim", start=start, end=end).filter(
                "setpts", "PTS-STARTPTS"
            )
            a_seg = in_file.audio.filter("atrim", start=start, end=end).filter(
                "asetpts", "PTS-STARTPTS"
            )
            streams.extend([v_seg, a_seg])
        else:
            a_seg = in_file.audio.filter("atrim", start=start, end=end).filter(
                "asetpts", "PTS-STARTPTS"
            )
            streams.append(a_seg)

    v_count = 1 if info.has_video else 0
    a_count = 1 if info.has_audio else 0

    joined = ffmpeg.concat(*streams, v=v_count, a=a_count)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("rendering_silence_removed_file", output=str(output_path))
    try:
        (
            ffmpeg.output(joined, str(output_path), y=None).run(
                capture_stdout=True, capture_stderr=True
            )
        )
    except ffmpeg.Error as e:
        log.error("ffmpeg_silence_removal_failed", error=e.stderr.decode("utf8", errors="ignore"))
        raise RuntimeError("FFmpeg silence removal failed.") from e

    return output_path
