"""Tests for klipto.media.probe."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.conftest import requires_ffmpeg

from klipto.exceptions import FFmpegNotFoundError, InvalidMediaError
from klipto.media.probe import MediaInfo, probe, validate_ffmpeg


class TestValidateFFmpeg:
    """Tests for validate_ffmpeg."""

    def test_raises_when_not_found(self) -> None:
        """Should raise FFmpegNotFoundError for a non-existent binary."""
        with pytest.raises(FFmpegNotFoundError, match="not found on PATH"):
            validate_ffmpeg("nonexistent_ffmpeg_binary_xyz")

    @requires_ffmpeg
    def test_passes_when_available(self) -> None:
        """Should not raise when ffmpeg is on PATH."""
        validate_ffmpeg("ffmpeg")


class TestProbe:
    """Tests for probe."""

    def test_raises_for_missing_file(self) -> None:
        """Should raise InvalidMediaError for a non-existent file."""
        with pytest.raises(InvalidMediaError, match="File not found"):
            probe(Path("/nonexistent/file.mp4"))

    @requires_ffmpeg
    def test_probe_wav_file(self, sample_wav: Path) -> None:
        """Should return valid MediaInfo for a WAV file."""
        info = probe(sample_wav)

        assert isinstance(info, MediaInfo)
        assert info.has_audio is True
        assert info.has_video is False
        assert info.audio_codec is not None
        assert info.duration > 0
        assert info.sample_rate == 16000
        assert info.channels == 1
