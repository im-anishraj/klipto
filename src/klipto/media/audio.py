"""Audio extraction from media files via FFmpeg."""

from __future__ import annotations

from typing import TYPE_CHECKING

import ffmpeg

from klipto.exceptions import AudioExtractionError, InvalidMediaError
from klipto.logging import get_logger
from klipto.media.probe import probe
from klipto.types import AudioFormat

if TYPE_CHECKING:
    from pathlib import Path

log = get_logger(__name__)

# Codec mapping for ffmpeg output
_FORMAT_CODEC_MAP: dict[AudioFormat, str] = {
    AudioFormat.WAV: "pcm_s16le",
    AudioFormat.MP3: "libmp3lame",
    AudioFormat.FLAC: "flac",
    AudioFormat.AAC: "aac",
}


def extract_audio(
    input_path: Path,
    output_path: Path,
    *,
    audio_format: AudioFormat = AudioFormat.WAV,
    sample_rate: int = 16000,
    mono: bool = True,
    ffmpeg_path: str = "ffmpeg",
) -> Path:
    """Extract audio from a media file.

    Args:
        input_path: Path to the input media file.
        output_path: Path for the output audio file.
        audio_format: Output audio format.
        sample_rate: Output sample rate in Hz. Defaults to 16kHz (optimal for Whisper).
        mono: If True, downmix to mono. Defaults to True (optimal for Whisper).
        ffmpeg_path: Path or name of the ffmpeg binary.

    Returns:
        Path to the extracted audio file.

    Raises:
        InvalidMediaError: If the input file has no audio stream.
        AudioExtractionError: If FFmpeg extraction fails.
    """
    # Validate input
    info = probe(input_path, ffmpeg_path=ffmpeg_path)
    if not info.has_audio:
        raise InvalidMediaError(f"No audio stream found in '{input_path}'")

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    codec = _FORMAT_CODEC_MAP[audio_format]
    channels = 1 if mono else 2

    log.info(
        "extracting_audio",
        input=str(input_path),
        output=str(output_path),
        format=audio_format.value,
        sample_rate=sample_rate,
        channels=channels,
    )

    try:
        (
            ffmpeg.input(str(input_path))
            .output(
                str(output_path),
                acodec=codec,
                ar=sample_rate,
                ac=channels,
            )
            .overwrite_output()
            .run(
                cmd=ffmpeg_path,
                capture_stdout=True,
                capture_stderr=True,
            )
        )
    except ffmpeg.Error as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else "Unknown error"
        raise AudioExtractionError(
            f"FFmpeg failed to extract audio from '{input_path}': {stderr}"
        ) from exc

    if not output_path.exists():
        raise AudioExtractionError(f"Audio extraction produced no output file: '{output_path}'")

    log.info("audio_extracted", output=str(output_path), size_bytes=output_path.stat().st_size)
    return output_path
