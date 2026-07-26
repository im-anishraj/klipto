"""Klipto configuration management.

Loads settings from environment variables (prefixed KLIPTO_) and .env files.
Nested settings use double-underscore separator (e.g. KLIPTO_WHISPER__MODEL_SIZE).
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from klipto.types import ComputeType, DeviceType, WhisperModelSize


class WhisperSettings(BaseModel):
    """Whisper model configuration."""

    model_size: WhisperModelSize = Field(
        default=WhisperModelSize.BASE,
        description="Whisper model size to use for transcription",
    )
    device: DeviceType = Field(
        default=DeviceType.AUTO,
        description="Device to run inference on",
    )
    compute_type: ComputeType = Field(
        default=ComputeType.AUTO,
        description="Compute precision for inference",
    )


class KliptoSettings(BaseSettings):
    """Root configuration for the Klipto engine."""

    model_config = SettingsConfigDict(
        env_prefix="KLIPTO_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # Logging
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(
        default="console",
        description="Log output format: 'console' (human-readable) or 'json'",
    )

    # Whisper
    whisper: WhisperSettings = Field(default_factory=WhisperSettings)

    # Paths
    temp_dir: Path = Field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "klipto",
        description="Directory for temporary files",
    )
    ffmpeg_path: str = Field(
        default="ffmpeg",
        description="Path to ffmpeg binary",
    )


@lru_cache(maxsize=1)
def get_settings() -> KliptoSettings:
    """Return the cached singleton settings instance."""
    return KliptoSettings()
