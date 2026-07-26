"""Transcription engine wrapping faster-whisper."""

from __future__ import annotations

from typing import TYPE_CHECKING

from klipto.exceptions import ModelLoadError, TranscribeError
from klipto.logging import get_logger
from klipto.transcription.models import Segment, TranscriptionResult, Word
from klipto.types import ComputeType, DeviceType, WhisperModelSize

if TYPE_CHECKING:
    from pathlib import Path

    from faster_whisper import WhisperModel

log = get_logger(__name__)


class TranscriptionEngine:
    """Transcription engine backed by faster-whisper.

    The model is loaded lazily on the first call to ``transcribe()``,
    or eagerly via ``load_model()``.
    """

    def __init__(
        self,
        model_size: WhisperModelSize = WhisperModelSize.BASE,
        device: DeviceType = DeviceType.AUTO,
        compute_type: ComputeType = ComputeType.AUTO,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model: WhisperModel | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether the model is currently loaded."""
        return self._model is not None

    def load_model(self) -> None:
        """Eagerly load the Whisper model.

        Raises:
            ModelLoadError: If the model cannot be loaded.
        """
        if self._model is not None:
            return

        log.info(
            "loading_whisper_model",
            model_size=self._model_size.value,
            device=self._device.value,
            compute_type=self._compute_type.value,
        )

        try:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self._model_size.value,
                device=self._device.value,
                compute_type=self._compute_type.value,
            )
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load Whisper model '{self._model_size.value}': {exc}"
            ) from exc

        log.info("whisper_model_loaded", model_size=self._model_size.value)

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        task: str = "transcribe",
        vad_filter: bool = True,
        word_timestamps: bool = True,
    ) -> TranscriptionResult:
        """Transcribe an audio file.

        Args:
            audio_path: Path to the audio file.
            language: Language code (e.g. 'en'). None for auto-detection.
            task: 'transcribe' or 'translate' (to English).
            vad_filter: Enable voice activity detection to skip silence.
            word_timestamps: Enable word-level timestamps.

        Returns:
            TranscriptionResult with segments and word-level timing.

        Raises:
            TranscribeError: If transcription fails.
            FileNotFoundError: If the audio file does not exist.
        """
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Lazy load
        if self._model is None:
            self.load_model()

        assert self._model is not None  # for type narrowing

        log.info(
            "transcribing",
            audio_path=str(audio_path),
            language=language or "auto",
            task=task,
            vad_filter=vad_filter,
        )

        try:
            raw_segments, info = self._model.transcribe(
                str(audio_path),
                language=language,
                task=task,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
            )

            segments: list[Segment] = []
            full_text_parts: list[str] = []

            for idx, seg in enumerate(raw_segments):
                words: list[Word] = []
                if seg.words:
                    words = [
                        Word(
                            word=w.word.strip(),
                            start=w.start,
                            end=w.end,
                            probability=w.probability,
                        )
                        for w in seg.words
                    ]

                segment = Segment(
                    id=idx,
                    text=seg.text.strip(),
                    start=seg.start,
                    end=seg.end,
                    words=words,
                )
                segments.append(segment)
                full_text_parts.append(seg.text.strip())

        except Exception as exc:
            if isinstance(exc, (ModelLoadError, FileNotFoundError)):
                raise
            raise TranscribeError(f"Transcription failed for '{audio_path}': {exc}") from exc

        result = TranscriptionResult(
            text=" ".join(full_text_parts),
            segments=segments,
            language=info.language,
            language_probability=info.language_probability,
            duration=info.duration,
        )

        log.info(
            "transcription_complete",
            language=result.language,
            language_probability=round(result.language_probability, 3),
            segments=result.segment_count,
            words=result.word_count,
            duration=round(result.duration, 2),
        )

        return result
