"""Factory and capability listing for swappable TTS engine adapters."""

from __future__ import annotations

import importlib.util
from typing import Any

from voice_clone.domain.errors import EngineError
from voice_clone.domain.ports import TTSEnginePort
from voice_clone.infrastructure.config import Settings
from voice_clone.infrastructure.tts.chatterbox_adapter import ChatterboxTTSEngine
from voice_clone.infrastructure.tts.pocket_tts_adapter import PocketTTSEngine
from voice_clone.infrastructure.tts.qwen3_mlx_adapter import Qwen3MLXTTSEngine
from voice_clone.infrastructure.tts.qwen3_pytorch_adapter import Qwen3PyTorchTTSEngine
from voice_clone.infrastructure.tts.synthetic_adapter import SyntheticTTSEngine


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def create_tts_engine(settings: Settings) -> TTSEnginePort:
    """Instantiate the configured TTS engine adapter."""
    choice = settings.tts_engine.lower().strip()
    if choice == "synthetic":
        return SyntheticTTSEngine(sample_rate=settings.target_sample_rate)
    if choice == "qwen3_mlx":
        return Qwen3MLXTTSEngine(
            model_id=settings.tts_model_id,
            sample_rate=settings.target_sample_rate,
        )
    if choice == "qwen3_pytorch":
        return Qwen3PyTorchTTSEngine(model_id=settings.tts_model_id)
    if choice == "pocket_tts":
        return PocketTTSEngine(model_id=settings.tts_model_id)
    if choice == "chatterbox":
        return ChatterboxTTSEngine(model_id=settings.tts_model_id)

    raise EngineError(f"Unknown TTS engine: {settings.tts_engine!r}")


def list_available_engines() -> list[dict[str, Any]]:
    """Report all supported TTS adapters, their licenses, and local install status."""
    return [
        {
            "name": "synthetic",
            "installed": True,
            "license": "MIT",
            "hardware": "CPU (zero-download dev/CI baseline)",
            "watermarking": False,
        },
        {
            "name": "qwen3_mlx",
            "installed": _has_module("mlx_audio"),
            "license": "Apache 2.0",
            "hardware": "Apple Silicon (Metal/MLX)",
            "watermarking": False,
        },
        {
            "name": "qwen3_pytorch",
            "installed": _has_module("qwen_tts"),
            "license": "Apache 2.0",
            "hardware": "CUDA GPU / MPS / CPU",
            "watermarking": False,
        },
        {
            "name": "pocket_tts",
            "installed": _has_module("pocket_tts"),
            "license": "MIT / CC BY 4.0",
            "hardware": "CPU-only (~200ms latency)",
            "watermarking": False,
        },
        {
            "name": "chatterbox",
            "installed": _has_module("chatterbox"),
            "license": "MIT",
            "hardware": "CUDA GPU / MPS / CPU",
            "watermarking": True,
        },
    ]
