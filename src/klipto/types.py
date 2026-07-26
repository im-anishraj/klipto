"""Shared type definitions and enums for Klipto."""

from enum import StrEnum


class AudioFormat(StrEnum):
    """Supported audio output formats."""

    WAV = "wav"
    MP3 = "mp3"
    FLAC = "flac"
    AAC = "aac"


class WhisperModelSize(StrEnum):
    """Available Whisper model sizes for faster-whisper."""

    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE_V3 = "large-v3"
    TURBO = "turbo"


class ComputeType(StrEnum):
    """Compute precision types for inference."""

    INT8 = "int8"
    FLOAT16 = "float16"
    FLOAT32 = "float32"
    AUTO = "auto"


class DeviceType(StrEnum):
    """Device types for model inference."""

    CPU = "cpu"
    CUDA = "cuda"
    AUTO = "auto"
