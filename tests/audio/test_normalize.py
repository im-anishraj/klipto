"""Tests for klipto.audio.normalize."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from klipto.audio.normalize import normalize_lufs

if TYPE_CHECKING:
    from pathlib import Path


class TestNormalizeAudio:
    """Tests for pyloudnorm integration."""

    def test_normalize_raises_for_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            normalize_lufs(tmp_path / "nope.wav", tmp_path / "out.wav")

    @patch("klipto.audio.normalize.sf", create=True)
    @patch("klipto.audio.normalize.pyln", create=True)
    def test_normalize_success(
        self,
        mock_pyln: MagicMock,
        mock_sf: MagicMock,
        tmp_path: Path,
    ) -> None:
        aud = tmp_path / "test.wav"
        out = tmp_path / "out.wav"
        aud.touch()

        mock_sf.read.return_value = (MagicMock(), 44100)

        mock_meter = MagicMock()
        mock_meter.integrated_loudness.return_value = -20.0
        mock_pyln.Meter.return_value = mock_meter

        mock_pyln.normalize.loudness.return_value = MagicMock()

        res = normalize_lufs(aud, out, target_lufs=-14.0)

        assert res == out
        mock_sf.read.assert_called_once()
        mock_pyln.Meter.assert_called_once()
        mock_meter.integrated_loudness.assert_called_once()
        mock_pyln.normalize.loudness.assert_called_once()
        mock_sf.write.assert_called_once()
