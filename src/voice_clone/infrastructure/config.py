"""Infrastructure configuration and hardware detection."""

from __future__ import annotations

import importlib.util
import platform
import shutil
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings configurable via environment variables (VOICE_CLONE_*)."""

    model_config = SettingsConfigDict(
        env_prefix="VOICE_CLONE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(default="sqlite:///./data/voice_clone.db")
    storage_dir: Path = Field(default=Path("./data/storage"))

    tts_engine: str = Field(default="synthetic")
    tts_model_id: str | None = Field(default=None)
    asr_engine: str = Field(default="auto")
    asr_model_size: str = Field(default="base")

    target_sample_rate: int = Field(default=24000, ge=8000, le=48000)
    min_reference_sec: float = Field(default=3.0, ge=0.5, le=30.0)
    max_reference_sec: float = Field(default=120.0, ge=5.0, le=600.0)
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)

    idle_unload_seconds: int = Field(default=300, ge=0)
    stale_job_timeout_seconds: int = Field(default=600, ge=1)

    default_owner_id: str = Field(default="local-user")
    require_auth_header: bool = Field(default=False)
    api_key: str | None = Field(default=None)

    valkey_url: str = Field(default="redis://localhost:6379/0")
    ffmpeg_binary: str = Field(default="ffmpeg")


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def detect_hardware() -> dict[str, Any]:
    """Detect local OS, CPU architecture, FFmpeg, and accelerator availability."""
    system = platform.system()
    machine = platform.machine().lower()
    is_apple_silicon = system == "Darwin" and machine in {"arm64", "aarch64"}

    cuda_available = False
    mps_available = False
    if _module_available("torch"):
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            mps_available = bool(
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            )
        except Exception:  # pragma: no cover - defensive runtime check
            cuda_available = False
            mps_available = False

    return {
        "os": system,
        "arch": machine,
        "apple_silicon": is_apple_silicon,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "mlx_available": is_apple_silicon and _module_available("mlx"),
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
    }
