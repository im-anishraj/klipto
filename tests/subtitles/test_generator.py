"""Tests for klipto.subtitles.generator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from klipto.subtitles.generator import generate_subtitles
from klipto.transcription.models import Segment, TranscriptionResult, Word

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def sample_transcription() -> TranscriptionResult:
    """Return a mock TranscriptionResult."""
    return TranscriptionResult(
        text="Hello world.",
        language="en",
        language_probability=1.0,
        duration=3.0,
        segments=[
            Segment(
                id=1,
                start=0.0,
                end=1.5,
                text="Hello",
                words=[
                    Word(
                        start=0.0,
                        end=1.5,
                        word="Hello",
                        probability=1.0,
                    )
                ],
            ),
            Segment(
                id=2,
                start=1.5,
                end=3.0,
                text="world.",
                words=[
                    Word(
                        start=1.5,
                        end=3.0,
                        word="world.",
                        probability=1.0,
                    )
                ],
            ),
        ],
    )


def test_generate_subtitles_srt(
    sample_transcription: TranscriptionResult,
    tmp_path: Path,
) -> None:
    """Should correctly generate an SRT file."""
    output_file = tmp_path / "test.srt"

    result_path = generate_subtitles(
        transcription=sample_transcription,
        output_path=output_file,
        fmt="srt",
    )

    assert result_path == output_file
    assert result_path.exists()

    content = result_path.read_text()
    assert "00:00:00,000" in content
    assert "Hello" in content
    assert "world." in content


def test_generate_subtitles_vtt(
    sample_transcription: TranscriptionResult,
    tmp_path: Path,
) -> None:
    """Should correctly generate a VTT file."""
    output_file = tmp_path / "test.vtt"

    result_path = generate_subtitles(
        transcription=sample_transcription,
        output_path=output_file,
        fmt="vtt",
    )

    assert result_path.exists()
    content = result_path.read_text()
    assert "WEBVTT" in content
    assert "00:00:00.000" in content
