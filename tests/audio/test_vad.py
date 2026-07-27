"""Tests for klipto.audio.vad."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from klipto.audio.vad import detect_speech, remove_silence
from klipto.exceptions import InvalidMediaError

if TYPE_CHECKING:
    from pathlib import Path


class TestVAD:
    """Tests for Voice Activity Detection."""

    def test_detect_speech_raises_for_missing_audio(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            detect_speech(tmp_path / "nope.wav")

    @patch("klipto.audio.vad.probe")
    def test_detect_speech_raises_for_invalid_media(
        self, mock_probe: MagicMock, tmp_path: Path
    ) -> None:
        vid = tmp_path / "test.mp4"
        vid.touch()

        mock_info = MagicMock()
        mock_info.has_audio = False
        mock_probe.return_value = mock_info

        with pytest.raises(InvalidMediaError):
            detect_speech(vid)

    @patch("klipto.audio.vad.get_speech_timestamps", create=True)
    @patch("klipto.audio.vad.read_audio", create=True)
    @patch("klipto.audio.vad.load_silero_vad", create=True)
    @patch("klipto.audio.vad.probe", create=True)
    def test_detect_speech_success(
        self,
        mock_probe: MagicMock,
        mock_load_vad: MagicMock,
        mock_read: MagicMock,
        mock_get_timestamps: MagicMock,
        tmp_path: Path,
    ) -> None:
        aud = tmp_path / "test.wav"
        aud.touch()

        mock_info = MagicMock()
        mock_info.has_audio = True
        mock_probe.return_value = mock_info

        mock_get_timestamps.return_value = [{"start": 1.0, "end": 2.0}]

        res = detect_speech(aud)

        assert res == [{"start": 1.0, "end": 2.0}]
        mock_load_vad.assert_called_once()

    @patch("klipto.audio.vad.ffmpeg")
    @patch("klipto.audio.vad.detect_speech")
    @patch("klipto.audio.vad.probe")
    def test_remove_silence_success(
        self,
        mock_probe: MagicMock,
        mock_detect: MagicMock,
        mock_ffmpeg: MagicMock,
        tmp_path: Path,
    ) -> None:
        aud = tmp_path / "test.wav"
        out = tmp_path / "out.wav"
        aud.touch()

        mock_detect.return_value = [{"start": 1.0, "end": 2.0}]

        mock_info = MagicMock()
        mock_info.has_audio = True
        mock_info.has_video = False
        mock_probe.return_value = mock_info

        mock_output = MagicMock()
        mock_ffmpeg.output.return_value = mock_output

        res = remove_silence(aud, out)

        assert res == out
        mock_ffmpeg.output.assert_called_once()
        mock_output.run.assert_called_once()

    @patch("klipto.audio.vad.detect_speech")
    def test_remove_silence_raises_if_no_speech(
        self,
        mock_detect: MagicMock,
        tmp_path: Path,
    ) -> None:
        aud = tmp_path / "test.wav"
        out = tmp_path / "out.wav"
        aud.touch()

        mock_detect.return_value = []

        with pytest.raises(RuntimeError, match="No speech detected"):
            remove_silence(aud, out)
