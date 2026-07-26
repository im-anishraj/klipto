"""Computer vision package for Klipto."""

from klipto.vision.face import track_faces_in_scene
from klipto.vision.models import BoundingBox, FaceDetection

__all__ = ["BoundingBox", "FaceDetection", "track_faces_in_scene"]
