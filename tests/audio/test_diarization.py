"""Tests for klipto.audio.diarization."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from klipto.audio.diarization import diarize_audio

if TYPE_CHECKING:
    from pathlib import Path


class TestDiarizeAudio:
    """Tests for WhisperX diarization."""

    @patch("klipto.audio.diarization.whisperx", None)
    def test_diarize_raises_if_whisperx_missing(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="whisperx is not installed"):
            diarize_audio(tmp_path / "test.wav")

    @patch("klipto.audio.diarization.whisperx")
    def test_diarize_raises_for_missing_file(self, mock_wx: MagicMock, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            diarize_audio(tmp_path / "nope.wav", hf_token="test")

    @patch("klipto.audio.diarization.os.environ.get")
    @patch("klipto.audio.diarization.whisperx")
    def test_diarize_raises_if_token_missing(
        self, mock_wx: MagicMock, mock_getenv: MagicMock, tmp_path: Path
    ) -> None:
        aud = tmp_path / "test.wav"
        aud.touch()

        mock_getenv.return_value = None

        with pytest.raises(ValueError, match="HuggingFace token is required"):
            diarize_audio(aud)

    @patch("klipto.audio.diarization.whisperx")
    def test_diarize_success(self, mock_wx: MagicMock, tmp_path: Path) -> None:
        aud = tmp_path / "test.wav"
        aud.touch()

        mock_audio = MagicMock()
        mock_wx.load_audio.return_value = mock_audio

        mock_model = MagicMock()
        mock_result = {"language": "en", "segments": []}
        mock_model.transcribe.return_value = mock_result
        mock_wx.load_model.return_value = mock_model

        mock_align = MagicMock()
        mock_wx.load_align_model.return_value = (mock_align, MagicMock())
        mock_wx.align.return_value = mock_result

        mock_pipeline = MagicMock()
        mock_diarize_segments = MagicMock()
        mock_pipeline.return_value = mock_diarize_segments
        mock_wx.DiarizationPipeline.return_value = mock_pipeline

        mock_final = {"segments": [{"speaker": "SPEAKER_00", "text": "hello"}]}
        mock_wx.assign_word_speakers.return_value = mock_final

        res = diarize_audio(aud, hf_token="fake_token")

        assert len(res) == 1
        assert res[0]["speaker"] == "SPEAKER_00"

        mock_wx.load_model.assert_called_once()
        mock_wx.load_align_model.assert_called_once()
        mock_wx.DiarizationPipeline.assert_called_once_with(
            use_auth_token="fake_token", device="cpu"
        )
        mock_wx.assign_word_speakers.assert_called_once()
