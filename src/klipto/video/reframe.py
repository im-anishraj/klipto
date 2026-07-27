"""Auto-reframing video logic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import ffmpeg  # type: ignore[import-untyped]

from klipto.logging import get_logger
from klipto.media.probe import probe
from klipto.media.scene import detect_scenes
from klipto.vision.face import track_faces_in_scene

if TYPE_CHECKING:
    from pathlib import Path

    pass

log = get_logger(__name__)


def auto_reframe(
    video_path: Path,
    output_path: Path,
    target_ratio: str = "9:16",
    min_scene_len: int = 15,
) -> Path:
    """Auto-reframe a video to a target aspect ratio by tracking the speaker's face.

    Args:
        video_path: Input video path.
        output_path: Output video path.
        target_ratio: Target aspect ratio (e.g., '9:16').
        min_scene_len: Minimum frames for scene detection.

    Returns:
        The output path.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    info = probe(video_path)
    if not info.has_video or not info.width or not info.height:
        raise ValueError(f"Invalid video file for reframing: {video_path}")

    # Parse target aspect ratio
    w_ratio, h_ratio = map(int, target_ratio.split(":"))
    target_aspect = w_ratio / h_ratio

    orig_w = int(info.width)
    orig_h = int(info.height)

    # Calculate crop dimensions (maximizing height or width depending on ratio)
    if (orig_w / orig_h) > target_aspect:
        # Source is wider than target (e.g. 16:9 to 9:16) -> crop width
        crop_h = orig_h
        crop_w = int(orig_h * target_aspect)
        # Ensure even numbers
        crop_w = crop_w - (crop_w % 2)
    else:
        # Source is taller or equal -> crop height
        crop_w = orig_w
        crop_h = int(orig_w / target_aspect)
        # Ensure even numbers
        crop_h = crop_h - (crop_h % 2)

    log.info("detecting_scenes_for_reframe", path=str(video_path))
    scenes = detect_scenes(video_path, min_scene_len=min_scene_len)

    if not scenes:
        # Fallback to single scene if detection fails or finds no cuts
        scenes = [(0.0, float(info.duration))]

    log.info("tracking_faces_across_scenes", num_scenes=len(scenes))

    # We will build an ffmpeg complex filter graph.
    # To do this per scene, we'll slice the input video, crop it, and then concat.
    in_video = ffmpeg.input(str(video_path))

    scene_streams = []

    for _i, (start_time, end_time) in enumerate(scenes):
        face = track_faces_in_scene(video_path, start_time, end_time)

        # Determine center
        if face:
            cx = float(face.box.center_x * orig_w)
            cy = float(face.box.center_y * orig_h)
        else:
            # Default to center of screen if no face found
            cx = float(orig_w / 2.0)
            cy = float(orig_h / 2.0)

        crop_x = int(cx - (crop_w / 2.0))
        crop_y = int(cy - (crop_h / 2.0))

        # Clamp coordinates to frame boundaries
        crop_x = int(max(0, min(orig_w - crop_w, crop_x)))
        crop_y = int(max(0, min(orig_h - crop_h, crop_y)))

        # Slice video, apply crop
        # Note: trim uses seconds (or PTS)
        v_seg = (
            in_video.video.filter("trim", start=start_time, end=end_time)
            .filter("setpts", "PTS-STARTPTS")
            .filter("crop", w=crop_w, h=crop_h, x=crop_x, y=crop_y)
        )

        # Slice audio identically
        a_seg = in_video.audio.filter("atrim", start=start_time, end=end_time).filter(
            "asetpts", "PTS-STARTPTS"
        )

        scene_streams.extend([v_seg, a_seg])

    # Concat all scenes back together
    joined = ffmpeg.concat(*scene_streams, v=1, a=1)

    # Ensure parent dir exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("rendering_reframed_video", output=str(output_path))
    try:
        # Overwrite output if exists (-y)
        (
            ffmpeg.output(joined, str(output_path), vcodec="libx264", acodec="aac", y=None).run(
                capture_stdout=True, capture_stderr=True
            )
        )
    except ffmpeg.Error as e:
        log.error("ffmpeg_reframe_failed", error=e.stderr.decode("utf8", errors="ignore"))
        raise RuntimeError("FFmpeg auto-reframe failed.") from e

    log.info("auto_reframe_complete", path=str(output_path))
    return output_path
