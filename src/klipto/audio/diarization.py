"""Speaker diarization using WhisperX."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import typing
    from pathlib import Path

from klipto.logging import get_logger

# We wrap imports so the module can still be imported even if WhisperX fails to load
try:
    import whisperx  # type: ignore
except ImportError:
    whisperx = None

log = get_logger(__name__)


def diarize_audio(
    audio_path: Path, hf_token: str | None = None, device: str = "cpu"
) -> list[dict[str, typing.Any]]:
    """Perform speaker diarization on an audio file using WhisperX.

    Args:
        audio_path: Path to the input audio file.
        hf_token: HuggingFace access token for pyannote.audio models. If None,
                  it will look for HF_TOKEN in the environment.
        device: Device to run inference on ('cpu' or 'cuda').

    Returns:
        A list of dictionaries representing speaker segments.
    """
    if whisperx is None:
        raise RuntimeError(
            "whisperx is not installed or failed to import. "
            "Please ensure it is installed correctly."
        )

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    token = hf_token or os.environ.get("HF_TOKEN")
    if not token:
        log.error("hf_token_missing")
        raise ValueError("A HuggingFace token is required for diarization.")

    log.info("diarizing_audio", path=str(audio_path), device=device)

    # 1. Load Audio
    audio = whisperx.load_audio(str(audio_path))

    # 2. Transcribe (Required before alignment and diarization)
    log.info("transcribing_for_diarization")
    model = whisperx.load_model(
        "small", device, compute_type="float32" if device == "cpu" else "float16"
    )
    result = model.transcribe(audio)

    # 3. Align (Required for precise word-level timestamps)
    log.info("aligning_transcription")
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(
        result["segments"], model_a, metadata, audio, device, return_char_align=False
    )

    # 4. Diarize
    log.info("running_speaker_diarization")
    diarize_pipeline = whisperx.DiarizationPipeline(use_auth_token=token, device=device)
    diarize_segments = diarize_pipeline(audio)

    # 5. Assign speakers to words
    log.info("assigning_speakers")
    final_result = whisperx.assign_word_speakers(diarize_segments, result)

    return typing.cast(list[dict[str, typing.Any]], final_result["segments"])
