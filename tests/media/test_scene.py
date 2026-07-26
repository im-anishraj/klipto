"""Tests for klipto.media.scene."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from klipto.exceptions import InvalidMediaError
from klipto.media.scene import detect_scenes

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


class TestDetectScenes:
    """Tests for detect_scenes."""

    def test_raises_for_missing_video(self, tmp_path: Path) -> None:
        """Should raise FileNotFoundError for non-existent video."""
        with pytest.raises(FileNotFoundError, match="Video file not found"):
            detect_scenes(tmp_path / "nonexistent.mp4")

    @patch("klipto.media.scene.probe")
    def test_raises_for_invalid_media(self, mock_probe: MagicMock, tmp_path: Path) -> None:
        """Should raise InvalidMediaError if no video stream is present."""
        audio_file = tmp_path / "test.mp3"
        audio_file.touch()

        mock_info = MagicMock()
        mock_info.has_video = False
        mock_probe.return_value = mock_info

        with pytest.raises(InvalidMediaError, match="does not contain a video stream"):
            detect_scenes(audio_file)

    @patch("klipto.media.scene.probe")
    @patch("klipto.media.scene.detect")
    def test_detects_scenes(
        self,
        mock_detect: MagicMock,
        mock_probe: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Should correctly detect scenes and return list of tuples."""
        video_file = tmp_path / "test.mp4"
        video_file.touch()

        mock_info = MagicMock()
        mock_info.has_video = True
        mock_probe.return_value = mock_info

        # Mock timecodes returned by scenedetect
        tc1_start = MagicMock()
        tc1_start.get_seconds.return_value = 0.0
        tc1_end = MagicMock()
        tc1_end.get_seconds.return_value = 5.0

        tc2_start = MagicMock()
        tc2_start.get_seconds.return_value = 5.0
        tc2_end = MagicMock()
        tc2_end.get_seconds.return_value = 10.0

        mock_detect.return_value = [
            (tc1_start, tc1_end),
            (tc2_start, tc2_end),
        ]

        scenes = detect_scenes(video_file, min_scene_len=15)

        assert len(scenes) == 2
        assert scenes[0] == (0.0, 5.0)
        assert scenes[1] == (5.0, 10.0)
        mock_detect.assert_called_once()
