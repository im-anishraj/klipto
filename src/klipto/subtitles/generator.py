"""Generator for subtitle files from transcription results."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pysubs2  # type: ignore[import-untyped]

from klipto.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from klipto.transcription.models import TranscriptionResult

log = get_logger(__name__)

SubtitleFormat = Literal["srt", "vtt", "ass"]


def generate_subtitles(
    transcription: TranscriptionResult,
    output_path: Path,
    fmt: SubtitleFormat = "srt",
) -> Path:
    """Generate a subtitle file from a transcription result.

    Args:
        transcription: The transcription result object.
        output_path: Path where the subtitle file should be saved.
        fmt: The output format ("srt", "vtt", "ass"). Defaults to "srt".

    Returns:
        The path to the generated subtitle file.
    """
    results: list[dict[str, float | str]] = []

    for segment in transcription.segments:
        # pysubs2 expects milliseconds for whisper dictionaries
        results.append(
            {
                "start": segment.start * 1000,
                "end": segment.end * 1000,
                "text": segment.text.strip(),
            }
        )

    subs = pysubs2.load_from_whisper(results)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    subs.save(str(output_path), format_=fmt)

    log.info(
        "subtitles_generated",
        path=str(output_path),
        format=fmt,
        segments_count=len(results),
    )
    return output_path
