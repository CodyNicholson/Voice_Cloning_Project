"""Lightweight zero-dependency fallback ASR adapter for offline/test mode."""

from __future__ import annotations

from pathlib import Path

import soundfile as sf

from voice_clone.domain.models import TranscriptResult


class FallbackASREngine:
    """Offline fallback ASR used when Whisper weights/packages are not installed."""

    @property
    def engine_name(self) -> str:
        return "fallback-asr"

    def transcribe(self, audio_path: Path, language: str | None = None) -> TranscriptResult:
        info = sf.info(audio_path)
        duration = float(info.duration)
        return TranscriptResult(
            text=(
                f"[Unverified transcript placeholder for {duration:.1f}s reference audio; "
                "install faster-whisper or mlx-whisper for automatic ASR]"
            ),
            language=language or "en",
            confidence=0.0,
            engine_name=self.engine_name,
        )
