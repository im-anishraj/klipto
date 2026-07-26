"""Tests for klipto.config."""

from __future__ import annotations

from klipto.config import KliptoSettings, get_settings
from klipto.types import ComputeType, DeviceType, WhisperModelSize


class TestKliptoSettings:
    """Tests for KliptoSettings."""

    def test_defaults(self) -> None:
        """Settings should have sensible defaults without any env vars."""
        settings = KliptoSettings(
            _env_file=None,  # type: ignore[call-arg]
        )
        assert settings.log_level == "INFO"
        assert settings.log_format == "console"
        assert settings.whisper.model_size == WhisperModelSize.BASE
        assert settings.whisper.device == DeviceType.AUTO
        assert settings.whisper.compute_type == ComputeType.AUTO
        assert settings.ffmpeg_path == "ffmpeg"

    def test_env_override(self, monkeypatch: object) -> None:
        """Settings should be overridable via environment variables."""
        import os

        os.environ["KLIPTO_LOG_LEVEL"] = "DEBUG"
        os.environ["KLIPTO_WHISPER__MODEL_SIZE"] = "large-v3"
        try:
            settings = KliptoSettings(
                _env_file=None,  # type: ignore[call-arg]
            )
            assert settings.log_level == "DEBUG"
            assert settings.whisper.model_size == WhisperModelSize.LARGE_V3
        finally:
            del os.environ["KLIPTO_LOG_LEVEL"]
            del os.environ["KLIPTO_WHISPER__MODEL_SIZE"]

    def test_get_settings_returns_instance(self) -> None:
        """get_settings() should return a KliptoSettings instance."""
        get_settings.cache_clear()
        settings = get_settings()
        assert isinstance(settings, KliptoSettings)
