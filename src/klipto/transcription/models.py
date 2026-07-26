"""Transcription result data models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Word:
    """A single word with timing and confidence."""

    word: str
    start: float
    end: float
    probability: float


@dataclass(frozen=True, slots=True)
class Segment:
    """A transcription segment (typically a sentence or phrase)."""

    id: int
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Complete transcription output."""

    text: str
    segments: list[Segment]
    language: str
    language_probability: float
    duration: float

    @property
    def word_count(self) -> int:
        """Total number of words across all segments."""
        return sum(len(seg.words) for seg in self.segments)

    @property
    def segment_count(self) -> int:
        """Total number of segments."""
        return len(self.segments)
