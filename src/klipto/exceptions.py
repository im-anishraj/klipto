"""Klipto exception hierarchy.

All Klipto exceptions inherit from KliptoError, enabling
callers to catch broad or narrow as needed.
"""


class KliptoError(Exception):
    """Base exception for all Klipto errors."""


# --- Infrastructure ---


class ConfigurationError(KliptoError):
    """Invalid or missing configuration."""


class FFmpegNotFoundError(KliptoError):
    """FFmpeg or ffprobe binary not found on PATH."""


# --- Media ---


class MediaError(KliptoError):
    """Base exception for media processing errors."""


class InvalidMediaError(MediaError):
    """Input file is not a valid or supported media file."""


class AudioExtractionError(MediaError):
    """Failed to extract audio from media file."""


# --- Transcription ---


class TranscriptionError(KliptoError):
    """Base exception for transcription errors."""


class ModelLoadError(TranscriptionError):
    """Failed to load the Whisper model."""


class TranscribeError(TranscriptionError):
    """Transcription of audio failed."""
