"""Apple Silicon Metal ASR adapter backed by mlx-whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from voice_clone.domain.errors import EngineError
from voice_clone.domain.models import TranscriptResult


class MLXWhisperASREngine:
    """Local speech transcription accelerated via Apple MLX."""

    def __init__(self, model_repo: str = "mlx-community/whisper-base-mlx") -> None:
        self.model_repo = model_repo

    @property
    def engine_name(self) -> str:
        return "mlx-whisper"

    def transcribe(self, audio_path: Path, language: str | None = None) -> TranscriptResult:
        try:
            import mlx_whisper
        except ImportError as exc:
            raise EngineError(
                "mlx-whisper is not installed. Install with: uv sync --extra mlx"
            ) from exc

        kwargs: dict[str, Any] = {"path_or_hf_repo": self.model_repo}
        if language:
            kwargs["language"] = language

        result = mlx_whisper.transcribe(str(audio_path), **kwargs)
        text = str(result.get("text", "")).strip()
        detected_lang = str(result.get("language") or language or "en")
        return TranscriptResult(
            text=text,
            language=detected_lang,
            confidence=None,
            engine_name=self.engine_name,
        )
