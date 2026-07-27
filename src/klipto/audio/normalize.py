"""Audio normalization using pyloudnorm."""

from __future__ import annotations

try:
    import pyloudnorm as pyln  # type: ignore[import-untyped, import-not-found]
    import soundfile as sf  # type: ignore[import-untyped, import-not-found]
except ImportError:
    pass

from typing import TYPE_CHECKING

from klipto.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

log = get_logger(__name__)


def normalize_lufs(audio_path: Path, output_path: Path, target_lufs: float = -14.0) -> Path:
    """Normalize audio loudness to a target LUFS.

    Args:
        audio_path: Input audio path.
        output_path: Output audio path.
        target_lufs: Target LUFS level (default -14.0).

    Returns:
        Path to the normalized output audio.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    log.info("normalizing_audio", path=str(audio_path), target_lufs=target_lufs)

    # Load audio
    data, rate = sf.read(str(audio_path))

    # Measure loudness
    meter = pyln.Meter(rate)
    loudness = meter.integrated_loudness(data)

    log.info("measured_loudness", initial_lufs=loudness)

    # Normalize to target
    normalized_data = pyln.normalize.loudness(data, loudness, target_lufs)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save audio
    log.info("saving_normalized_audio", output=str(output_path))
    sf.write(str(output_path), normalized_data, rate)

    return output_path
