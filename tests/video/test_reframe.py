"""Tests for klipto.video.reframe."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from klipto.video.reframe import auto_reframe

if TYPE_CHECKING:
    from pathlib import Path


class TestAutoReframe:
    """Tests for auto-reframing logic."""

    def test_raises_for_missing_video(self, tmp_path: Path) -> None:
        """Should raise FileNotFoundError if video is missing."""
        with pytest.raises(FileNotFoundError):
            auto_reframe(tmp_path / "nope.mp4", tmp_path / "out.mp4")

    @patch("klipto.video.reframe.probe")
    def test_raises_for_invalid_media(self, mock_probe: MagicMock, tmp_path: Path) -> None:
        """Should raise ValueError if video has no dimensions."""
        vid = tmp_path / "test.mp4"
        vid.touch()

        mock_info = MagicMock()
        mock_info.has_video = True
        mock_info.width = 0
        mock_probe.return_value = mock_info

        with pytest.raises(ValueError, match="Invalid video file for reframing"):
            auto_reframe(vid, tmp_path / "out.mp4")

    @patch("klipto.video.reframe.ffmpeg")
    @patch("klipto.video.reframe.track_faces_in_scene")
    @patch("klipto.video.reframe.detect_scenes")
    @patch("klipto.video.reframe.probe")
    def test_auto_reframe_success(
        self,
        mock_probe: MagicMock,
        mock_detect_scenes: MagicMock,
        mock_track_faces: MagicMock,
        mock_ffmpeg: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Should successfully build ffmpeg graph and run it."""
        vid = tmp_path / "test.mp4"
        out = tmp_path / "out.mp4"
        vid.touch()

        mock_info = MagicMock()
        mock_info.has_video = True
        mock_info.width = 1920
        mock_info.height = 1080
        mock_info.duration_seconds = 10.0
        mock_probe.return_value = mock_info

        mock_detect_scenes.return_value = [(0.0, 5.0), (5.0, 10.0)]
        mock_track_faces.return_value = None  # fallback to center

        mock_output = MagicMock()
        mock_ffmpeg.output.return_value = mock_output

        result = auto_reframe(vid, out)

        assert result == out
        mock_detect_scenes.assert_called_once()
        assert mock_track_faces.call_count == 2
        mock_ffmpeg.output.assert_called_once()
        mock_output.run.assert_called_once()
