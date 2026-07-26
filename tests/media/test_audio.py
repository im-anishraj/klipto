"""Tests for klipto.media.audio."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.conftest import requires_ffmpeg

from klipto.exceptions import InvalidMediaError
from klipto.media.audio import extract_audio
from klipto.types import AudioFormat


@requires_ffmpeg
class TestExtractAudio:
    """Tests for extract_audio."""

    def test_extract_wav_from_wav(self, sample_wav: Path, tmp_dir: Path) -> None:
        """Should extract audio from a WAV file to a new WAV."""
        output = tmp_dir / "output.wav"
        result = extract_audio(sample_wav, output)

        assert result == output
        assert output.exists()
        assert output.stat().st_size > 0

    def test_extract_to_mp3(self, sample_wav: Path, tmp_dir: Path) -> None:
        """Should extract and convert audio to MP3."""
        output = tmp_dir / "output.mp3"
        result = extract_audio(sample_wav, output, audio_format=AudioFormat.MP3)

        assert result == output
        assert output.exists()
        assert output.stat().st_size > 0

    def test_extract_creates_parent_dirs(self, sample_wav: Path, tmp_dir: Path) -> None:
        """Should create parent directories if they don't exist."""
        output = tmp_dir / "nested" / "dirs" / "output.wav"
        result = extract_audio(sample_wav, output)

        assert result == output
        assert output.exists()

    def test_raises_for_missing_input(self, tmp_dir: Path) -> None:
        """Should raise InvalidMediaError for a non-existent input file."""
        with pytest.raises(InvalidMediaError):
            extract_audio(
                Path("/nonexistent/video.mp4"),
                tmp_dir / "output.wav",
            )
