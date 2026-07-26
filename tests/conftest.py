"""Shared test fixtures for Klipto."""

from __future__ import annotations

import math
import shutil
import struct
import wave
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


def _ffmpeg_available() -> bool:
    """Check if ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


requires_ffmpeg = pytest.mark.skipif(
    not _ffmpeg_available(),
    reason="FFmpeg not found on PATH",
)


@pytest.fixture
def tmp_dir(tmp_path: Path) -> Path:
    """Provide a temporary directory for test outputs."""
    return tmp_path


@pytest.fixture
def sample_wav(tmp_path: Path) -> Path:
    """Generate a short sine-wave WAV file for testing.

    Creates a 1-second, 16kHz, mono, 16-bit WAV with a 440Hz tone.
    """
    filepath = tmp_path / "test_audio.wav"
    sample_rate = 16000
    duration = 1.0
    frequency = 440.0
    num_samples = int(sample_rate * duration)
    amplitude = 16000

    samples = [
        int(amplitude * math.sin(2.0 * math.pi * frequency * t / sample_rate))
        for t in range(num_samples)
    ]

    with wave.open(str(filepath), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{num_samples}h", *samples))

    return filepath
