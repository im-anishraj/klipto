"""Audio enhancement and denoising using resemble-enhance."""

from __future__ import annotations

import typing

try:
    import torch  # type: ignore
    import torchaudio  # type: ignore
    from resemble_enhance.enhancer.inference import denoise, enhance  # type: ignore
except ImportError:
    pass

from klipto.logging import get_logger

if typing.TYPE_CHECKING:
    from pathlib import Path

    pass

log = get_logger(__name__)


def enhance_audio(audio_path: Path, output_path: Path, denoise_only: bool = False) -> Path:
    """Enhance or denoise an audio file.

    Args:
        audio_path: Input audio path.
        output_path: Output audio path.
        denoise_only: If True, only perform denoising, skip enhancement (bandwidth extension).

    Returns:
        Path to the enhanced output audio.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    log.info("enhancing_audio", path=str(audio_path), denoise_only=denoise_only)

    # Load audio
    wav, sr = torchaudio.load(str(audio_path))

    # Resemble Enhance expects 1D tensor for mono (or multi-channel handling)
    # Convert to mono by averaging channels if needed
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    wav = wav.squeeze(0)  # Shape: (T,)

    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Process audio
    if denoise_only:
        out_wav, new_sr = denoise(wav, sr, device)
    else:
        out_wav, new_sr = enhance(wav, sr, device)

    # Reshape back to (1, T) for saving
    out_wav = out_wav.unsqueeze(0).cpu()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    log.info("saving_enhanced_audio", output=str(output_path))
    torchaudio.save(str(output_path), out_wav, new_sr)

    return output_path
