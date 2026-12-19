"""Health, engine capability discovery, and model unload routes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from voice_clone.api.auth import get_container
from voice_clone.api.schemas import HealthResponse
from voice_clone.application.container import AppContainer
from voice_clone.infrastructure.config import detect_hardware
from voice_clone.infrastructure.tts.registry import list_available_engines

router = APIRouter(prefix="/v1", tags=["system"])


def _build_engine_notice(tts_engine: str) -> str | None:
    if tts_engine == "synthetic":
        return (
            "Running synthetic test engine (outputs tone waveforms, not real speech). "
            "Switch VOICE_CLONE_TTS_ENGINE to pocket_tts, qwen3_mlx, qwen3_pytorch, "
            "or chatterbox."
        )
    if tts_engine == "pocket_tts":
        has_env_token = bool(os.getenv("HF_TOKEN", "").strip())
        has_cached_token = (Path.home() / ".cache" / "huggingface" / "token").exists()
        if not has_env_token and not has_cached_token:
            return (
                "Pocket TTS voice cloning requires accepting free terms at "
                "https://huggingface.co/kyutai/pocket-tts and setting HF_TOKEN in .env, "
                "then restarting with: docker compose up -d api"
            )
    return None


@router.get("/health", response_model=HealthResponse)
async def health_check(
    container: AppContainer = Depends(get_container),
) -> HealthResponse:
    """Report active TTS/ASR adapters, hardware info, and serial queue state."""
    return HealthResponse(
        status="ok",
        tts_engine=container.tts_engine.engine_name,
        tts_model_version=container.tts_engine.model_version,
        tts_loaded=container.tts_engine.is_loaded,
        asr_engine=container.asr_engine.engine_name,
        queue_size=container.worker.queue_size(),
        worker_busy=container.worker.is_busy,
        hardware=detect_hardware(),
        engine_notice=_build_engine_notice(container.tts_engine.engine_name),
    )


@router.get("/engines")
async def get_engines(
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """List supported swappable TTS adapters and local installation status."""
    return {
        "active": container.tts_engine.engine_name,
        "loaded": container.tts_engine.is_loaded,
        "engines": list_available_engines(),
    }


@router.post("/engine/unload")
async def unload_engine(
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    """Explicitly unload the active TTS weights to reclaim VRAM/unified memory."""
    container.tts_engine.unload()
    return {
        "engine": container.tts_engine.engine_name,
        "loaded": container.tts_engine.is_loaded,
    }
