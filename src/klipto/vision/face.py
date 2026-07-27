"""Face tracking and detection using MediaPipe."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import mediapipe as mp  # type: ignore[import-untyped]
from mediapipe.tasks import python  # type: ignore[import-untyped]
from mediapipe.tasks.python import vision  # type: ignore[import-untyped]
from platformdirs import user_cache_dir

from klipto.exceptions import InvalidMediaError
from klipto.logging import get_logger
from klipto.vision.models import BoundingBox, FaceDetection

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision.face_detector import (  # type: ignore
        FaceDetectorResult,  # type: ignore[import-untyped]
    )

log = get_logger(__name__)

# Official MediaPipe Face Detector model
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.task"
MODEL_FILENAME = "blaze_face_short_range.task"


def get_model_path() -> Path:
    """Download the MediaPipe model asset if missing and return its path."""
    cache_dir = Path(user_cache_dir("klipto")) / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)

    model_path = cache_dir / MODEL_FILENAME
    if not model_path.exists():
        log.info("downloading_model", url=MODEL_URL, destination=str(model_path))
        try:
            urllib.request.urlretrieve(MODEL_URL, model_path)
        except Exception as e:
            log.error("model_download_failed", error=str(e))
            raise RuntimeError(f"Failed to download Face Detector model: {e}") from e

    return model_path


def track_faces_in_scene(
    video_path: Path,
    start_time: float,
    end_time: float,
) -> FaceDetection | None:
    """Track faces in a specific segment of a video.

    Returns the average bounding box of the most prominent face found in the scene,
    or None if no face is detected.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    model_path = get_model_path()

    # Initialize detector in video mode
    base_options = python.BaseOptions(model_asset_path=str(model_path))
    options = vision.FaceDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise InvalidMediaError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  # Fallback

    # Seek to start
    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    detections: list[FaceDetection] = []

    # Process up to 5 frames per second to save computation time
    # (No need to process all 30/60fps to get a general bounding box)
    frame_step = max(1, int(fps / 5))

    with vision.FaceDetector.create_from_options(options) as detector:
        current_frame = start_frame
        while cap.isOpened() and current_frame <= end_frame:
            success, frame = cap.read()
            if not success:
                break

            # Convert to MediaPipe image
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Timestamp in milliseconds
            timestamp_ms = int((current_frame / fps) * 1000)

            # Detect
            result: FaceDetectorResult = detector.detect_for_video(mp_image, timestamp_ms)

            # Find the most prominent face (highest score/largest box) in this frame
            if result.detections:
                best_det = max(result.detections, key=lambda d: d.categories[0].score)
                box = best_det.bounding_box
                # Bounding box from MediaPipe is in absolute pixels for FaceDetector!
                # Wait, we need it relative, so we convert it:
                h, w, _ = frame.shape
                detections.append(
                    FaceDetection(
                        box=BoundingBox(
                            xmin=box.origin_x / w,
                            ymin=box.origin_y / h,
                            width=box.width / w,
                            height=box.height / h,
                        ),
                        score=best_det.categories[0].score,
                    )
                )

            # Skip frames to speed up analysis
            current_frame += frame_step
            if frame_step > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)

    cap.release()

    if not detections:
        return None

    # Calculate average bounding box
    avg_xmin = sum(d.box.xmin for d in detections) / len(detections)
    avg_ymin = sum(d.box.ymin for d in detections) / len(detections)
    avg_w = sum(d.box.width for d in detections) / len(detections)
    avg_h = sum(d.box.height for d in detections) / len(detections)
    avg_score = sum(d.score for d in detections) / len(detections)

    return FaceDetection(
        box=BoundingBox(
            xmin=avg_xmin,
            ymin=avg_ymin,
            width=avg_w,
            height=avg_h,
        ),
        score=avg_score,
    )
