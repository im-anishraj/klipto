"""Tests for klipto.vision.face."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from klipto.exceptions import InvalidMediaError
from klipto.vision.face import get_model_path, track_faces_in_scene

if TYPE_CHECKING:
    from pathlib import Path


class TestVisionFace:
    """Tests for face tracking logic."""

    @patch("klipto.vision.face.urllib.request.urlretrieve")
    def test_get_model_path_downloads_if_missing(
        self, mock_retrieve: MagicMock, tmp_path: Path
    ) -> None:
        """Should download the model if it does not exist."""
        with patch("klipto.vision.face.user_cache_dir", return_value=str(tmp_path)):
            path = get_model_path()
            assert path.exists() is False  # mocked, so file wasn't actually created
            mock_retrieve.assert_called_once()

    @patch("klipto.vision.face.urllib.request.urlretrieve")
    def test_get_model_path_skips_if_exists(
        self, mock_retrieve: MagicMock, tmp_path: Path
    ) -> None:
        """Should not download the model if it already exists."""
        with patch("klipto.vision.face.user_cache_dir", return_value=str(tmp_path)):
            model_dir = tmp_path / "models"
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / "blaze_face_short_range.task"
            model_path.touch()

            path = get_model_path()
            assert path == model_path
            mock_retrieve.assert_not_called()

    def test_track_faces_raises_for_missing_video(self, tmp_path: Path) -> None:
        """Should raise FileNotFoundError if video is missing."""
        with pytest.raises(FileNotFoundError):
            track_faces_in_scene(tmp_path / "nope.mp4", 0.0, 5.0)

    @patch("klipto.vision.face.get_model_path")
    @patch("klipto.vision.face.cv2.VideoCapture")
    def test_track_faces_raises_for_invalid_media(
        self, mock_cv2: MagicMock, mock_get_model: MagicMock, tmp_path: Path
    ) -> None:
        """Should raise InvalidMediaError if cv2 cannot open the file."""
        vid = tmp_path / "test.mp4"
        vid.touch()

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_cv2.return_value = mock_cap

        mock_get_model.return_value = tmp_path / "fake.task"

        with pytest.raises(InvalidMediaError):
            track_faces_in_scene(vid, 0.0, 5.0)
