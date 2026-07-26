"""Scene detection from media files."""

from __future__ import annotations

from typing import TYPE_CHECKING

from scenedetect import AdaptiveDetector, detect  # type: ignore[import-untyped]

from klipto.exceptions import InvalidMediaError
from klipto.logging import get_logger
from klipto.media.probe import probe

if TYPE_CHECKING:
    from pathlib import Path

log = get_logger(__name__)


def detect_scenes(
    video_path: Path,
    min_scene_len: int = 15,
) -> list[tuple[float, float]]:
    """Detect scenes in a video file.

    Args:
        video_path: Path to the video file.
        min_scene_len: Minimum length of any given scene in frames.

    Returns:
        A list of tuples containing (start_time_seconds, end_time_seconds) for each scene.

    Raises:
        FileNotFoundError: If the video file does not exist.
        InvalidMediaError: If the file is not a valid video file.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: '{video_path}'")

    info = probe(video_path)
    if not info.has_video:
        raise InvalidMediaError(f"File '{video_path}' does not contain a video stream.")

    log.info(
        "detecting_scenes",
        path=str(video_path),
        min_scene_len=min_scene_len,
    )

    try:
        scene_list = detect(
            str(video_path),
            AdaptiveDetector(min_scene_len=min_scene_len),
        )
    except Exception as e:
        log.error("scene_detection_failed", path=str(video_path), error=str(e))
        raise RuntimeError(f"Scene detection failed for '{video_path}': {e}") from e

    scenes = []
    for scene in scene_list:
        # scene is a tuple of (start_timecode, end_timecode) FrameTimecode objects
        start_sec = scene[0].get_seconds()
        end_sec = scene[1].get_seconds()
        scenes.append((start_sec, end_sec))

    log.info(
        "scenes_detected",
        path=str(video_path),
        scene_count=len(scenes),
    )

    return scenes
