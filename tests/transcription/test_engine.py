"""Tests for klipto.transcription.engine."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from klipto.transcription.engine import TranscriptionEngine
from klipto.transcription.models import TranscriptionResult
from klipto.types import ComputeType, DeviceType, WhisperModelSize

if TYPE_CHECKING:
    from pathlib import Path


class TestTranscriptionEngine:
    """Tests for TranscriptionEngine."""

    def test_initial_state(self) -> None:
        """Engine should not be loaded initially."""
        engine = TranscriptionEngine()
        assert engine.is_loaded is False

    def test_raises_for_missing_audio(self, tmp_dir: Path) -> None:
        """Should raise FileNotFoundError for non-existent audio."""
        engine = TranscriptionEngine()
        with pytest.raises(FileNotFoundError, match="Audio file not found"):
            engine.transcribe(tmp_dir / "nonexistent.wav")

    @patch("faster_whisper.WhisperModel", autospec=False)
    def test_transcribe_returns_result(
        self, mock_whisper_cls: MagicMock, sample_wav: Path
    ) -> None:
        """Should return a TranscriptionResult from mocked Whisper."""
        # Setup mock model
        mock_model = MagicMock()
        mock_whisper_cls.return_value = mock_model

        # Setup mock transcription output
        mock_word = MagicMock()
        mock_word.word = " hello"
        mock_word.start = 0.0
        mock_word.end = 0.5
        mock_word.probability = 0.95

        mock_segment = MagicMock()
        mock_segment.text = " hello"
        mock_segment.start = 0.0
        mock_segment.end = 0.5
        mock_segment.words = [mock_word]

        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.language_probability = 0.98
        mock_info.duration = 1.0

        mock_model.transcribe.return_value = (iter([mock_segment]), mock_info)

        # Run transcription
        engine = TranscriptionEngine(
            model_size=WhisperModelSize.TINY,
            device=DeviceType.CPU,
            compute_type=ComputeType.FLOAT32,
        )
        result = engine.transcribe(sample_wav)

        # Verify
        assert isinstance(result, TranscriptionResult)
        assert result.text == "hello"
        assert result.language == "en"
        assert result.language_probability == 0.98
        assert result.segment_count == 1
        assert result.word_count == 1
        assert result.segments[0].words[0].word == "hello"

    @patch("faster_whisper.WhisperModel", autospec=False)
    def test_lazy_loading(self, mock_whisper_cls: MagicMock, sample_wav: Path) -> None:
        """Model should load lazily on first transcribe call."""
        mock_model = MagicMock()
        mock_whisper_cls.return_value = mock_model

        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.language_probability = 0.99
        mock_info.duration = 1.0
        mock_model.transcribe.return_value = (iter([]), mock_info)

        engine = TranscriptionEngine()
        assert engine.is_loaded is False

        engine.transcribe(sample_wav)
        assert engine.is_loaded is True
        mock_whisper_cls.assert_called_once()
