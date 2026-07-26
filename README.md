# Klipto

AI-powered media processing engine.

## Requirements

- Python 3.12+
- [FFmpeg](https://ffmpeg.org/download.html) installed and on PATH
- [uv](https://docs.astral.sh/uv/) package manager

## Setup

```bash
# Clone and enter directory
cd klipto

# Install dependencies
uv sync --extra dev

# Copy and configure environment
cp .env.example .env
```

## Usage

```python
from pathlib import Path
from klipto.media import extract_audio, probe
from klipto.transcription import TranscriptionEngine

# Probe a media file
info = probe(Path("video.mp4"))
print(f"Duration: {info.duration}s, Has audio: {info.has_audio}")

# Extract audio (16kHz mono WAV — optimal for Whisper)
audio_path = extract_audio(Path("video.mp4"), Path("audio.wav"))

# Transcribe
engine = TranscriptionEngine()
result = engine.transcribe(audio_path)

print(f"Language: {result.language}")
print(f"Text: {result.text}")

for segment in result.segments:
    print(f"[{segment.start:.2f} - {segment.end:.2f}] {segment.text}")
```

## Development

```bash
# Run tests
uv run pytest --cov=klipto

# Lint
uv run ruff check src/ tests/

# Format
uv run ruff format src/ tests/

# Type check
uv run mypy src/
```

## Configuration

All settings are configurable via environment variables (prefix `KLIPTO_`) or `.env` file.
See [.env.example](.env.example) for available options.

## License

MIT
