"""Tests for klipto.audio.enhance."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from klipto.audio.enhance import enhance_audio

if TYPE_CHECKING:
    from pathlib import Path


class TestEnhanceAudio:
    """Tests for resemble-enhance integration."""

    def test_enhance_audio_raises_for_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            enhance_audio(tmp_path / "nope.wav", tmp_path / "out.wav")

    @patch("klipto.audio.enhance.torchaudio", create=True)
    @patch("klipto.audio.enhance.torch", create=True)
    @patch("klipto.audio.enhance.denoise", create=True)
    @patch("klipto.audio.enhance.enhance", create=True)
    def test_enhance_audio_success(
        self,
        mock_enhance: MagicMock,
        mock_denoise: MagicMock,
        mock_torch: MagicMock,
        mock_torchaudio: MagicMock,
        tmp_path: Path,
    ) -> None:
        aud = tmp_path / "test.wav"
        out = tmp_path / "out.wav"
        aud.touch()

        mock_wav = MagicMock()
        mock_wav.shape = (1, 1000)

        mock_sq = MagicMock()
        mock_wav.squeeze.return_value = mock_sq

        mock_torchaudio.load.return_value = (mock_wav, 44100)
        mock_torch.cuda.is_available.return_value = False

        mock_out_wav = MagicMock()
        mock_out_wav_unsq = MagicMock()
        mock_out_wav.unsqueeze.return_value = mock_out_wav_unsq

        mock_enhance.return_value = (mock_out_wav, 44100)
        mock_denoise.return_value = (mock_out_wav, 44100)

        # Test full enhance
        res = enhance_audio(aud, out, denoise_only=False)
        assert res == out
        mock_enhance.assert_called_once()
        mock_denoise.assert_not_called()
        mock_torchaudio.save.assert_called_once()

        # Test denoise only
        mock_enhance.reset_mock()
        mock_torchaudio.save.reset_mock()

        res = enhance_audio(aud, out, denoise_only=True)
        assert res == out
        mock_denoise.assert_called_once()
        mock_torchaudio.save.assert_called_once()
