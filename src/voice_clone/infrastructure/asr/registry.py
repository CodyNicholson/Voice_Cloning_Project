"""Factory for selecting the configured local ASR engine."""

from __future__ import annotations

import importlib.util

from voice_clone.domain.errors import EngineError
from voice_clone.domain.ports import ASREnginePort
from voice_clone.infrastructure.asr.fallback_asr_adapter import FallbackASREngine
from voice_clone.infrastructure.asr.faster_whisper_adapter import FasterWhisperASREngine
from voice_clone.infrastructure.asr.mlx_whisper_adapter import MLXWhisperASREngine
from voice_clone.infrastructure.config import Settings, detect_hardware


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def create_asr_engine(settings: Settings) -> ASREnginePort:
    """Instantiate the requested or auto-detected local ASR adapter."""
    choice = settings.asr_engine.lower().strip()
    hw = detect_hardware()

    if choice == "auto":
        if hw["apple_silicon"] and _has_module("mlx_whisper"):
            return MLXWhisperASREngine()
        if _has_module("faster_whisper"):
            device = "cuda" if hw["cuda_available"] else "cpu"
            return FasterWhisperASREngine(model_size=settings.asr_model_size, device=device)
        return FallbackASREngine()

    if choice == "mlx_whisper":
        return MLXWhisperASREngine()
    if choice == "faster_whisper":
        device = "cuda" if hw["cuda_available"] else "cpu"
        return FasterWhisperASREngine(model_size=settings.asr_model_size, device=device)
    if choice == "fallback":
        return FallbackASREngine()

    raise EngineError(f"Unknown ASR engine: {settings.asr_engine!r}")
