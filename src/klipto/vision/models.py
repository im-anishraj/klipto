"""Data models for vision analysis."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """A relative bounding box (coordinates are 0.0 to 1.0)."""

    xmin: float
    ymin: float
    width: float
    height: float

    @property
    def xmax(self) -> float:
        """Get the maximum X coordinate."""
        return self.xmin + self.width

    @property
    def ymax(self) -> float:
        """Get the maximum Y coordinate."""
        return self.ymin + self.height

    @property
    def center_x(self) -> float:
        """Get the center X coordinate."""
        return self.xmin + (self.width / 2.0)

    @property
    def center_y(self) -> float:
        """Get the center Y coordinate."""
        return self.ymin + (self.height / 2.0)

    def to_absolute(self, image_width: int, image_height: int) -> tuple[int, int, int, int]:
        """Convert relative coordinates to absolute pixel coordinates.

        Returns:
            A tuple of (x, y, width, height) in pixels.
        """
        return (
            int(self.xmin * image_width),
            int(self.ymin * image_height),
            int(self.width * image_width),
            int(self.height * image_height),
        )


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """A detected face in a frame."""

    box: BoundingBox
    score: float
