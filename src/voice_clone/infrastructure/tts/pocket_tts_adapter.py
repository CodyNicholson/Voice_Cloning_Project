"""CPU-friendly Pocket TTS adapter exporting reusable .safetensors speaker states."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from voice_clone.domain.errors import EngineError
from voice_clone.domain.models import (
    EmbeddingArtifact,
    SynthesisChunkResult,
    SynthesisOptions,
)
from voice_clone.infrastructure.tts.base import BaseTTSEngine

logger = logging.getLogger(__name__)

_HF_GATED_MSG = (
    "Pocket TTS voice cloning weights are gated on Hugging Face (kyutai/pocket-tts). "
    "Accept the free license at https://huggingface.co/kyutai/pocket-tts, set "
    "HF_TOKEN=hf_... in .env, and restart with: docker compose up -d api"
)


class PocketTTSEngine(BaseTTSEngine):
    """Kyutai Pocket TTS CPU-optimized zero-shot cloner."""

    def __init__(self, model_id: str | None = None) -> None:
        super().__init__()
        self._model_id = model_id or "kyutai/pocket-tts"
        self._model: Any = None

    @property
    def engine_name(self) -> str:
        return "pocket_tts"

    @property
    def model_version(self) -> str:
        return self._model_id

    def _load_model(self) -> None:
        try:
            from pocket_tts import TTSModel
        except ImportError as exc:
            raise EngineError(
                "pocket-tts is not installed. Install with: uv sync --extra pocket"
            ) from exc

        try:
            self._model = TTSModel.load_model()  # type: ignore[attr-defined]
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("gated", "401", "403", "token", "authorized", "access")):
                raise EngineError(f"{_HF_GATED_MSG} (detail: {exc})") from exc
            raise EngineError(f"Failed to load Pocket TTS model: {exc}") from exc

    def _unload_model(self) -> None:
        self._model = None

    def _assert_voice_cloning_ready(self) -> None:
        if not getattr(self._model, "has_voice_cloning", True):
            raise EngineError(_HF_GATED_MSG)

    def _export_state(self, voice_state: Any, output_embedding_path: Path) -> None:
        try:
            from pocket_tts import export_model_state
        except ImportError as exc:
            raise EngineError(
                "pocket-tts export_model_state is unavailable; update pocket-tts"
            ) from exc

        output_embedding_path.parent.mkdir(parents=True, exist_ok=True)
        export_model_state(voice_state, str(output_embedding_path))  # type: ignore[attr-defined]

    def extract_speaker_state(
        self,
        reference_wav: Path,
        transcript: str,
        output_embedding_path: Path,
        language: str = "en",
    ) -> EmbeddingArtifact:
        del transcript, language
        self.load()
        self._assert_voice_cloning_ready()

        try:
            voice_state = self._model.get_state_for_audio_prompt(str(reference_wav))
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("gated", "401", "403", "token", "cloning")):
                raise EngineError(f"{_HF_GATED_MSG} (detail: {exc})") from exc
            raise EngineError(f"Pocket TTS failed to extract speaker state: {exc}") from exc

        self._export_state(voice_state, output_embedding_path)
        return EmbeddingArtifact(
            path=output_embedding_path,
            engine_name=self.engine_name,
            model_version=self.model_version,
            metadata={"format": "pocket_tts_safetensors"},
        )

    def synthesize_chunk(
        self,
        text: str,
        embedding_path: Path,
        reference_wav: Path,
        reference_transcript: str,
        language: str,
        options: SynthesisOptions,
    ) -> SynthesisChunkResult:
        del reference_transcript, language, options
        t0 = time.perf_counter()
        self.load()
        self._assert_voice_cloning_ready()

        voice_state: Any = None
        if embedding_path.exists():
            try:
                voice_state = self._model.get_state_for_audio_prompt(str(embedding_path))
            except Exception as exc:
                logger.warning(
                    "Cached embedding %s incompatible with Pocket TTS (%s); "
                    "re-extracting from reference WAV %s",
                    embedding_path,
                    exc,
                    reference_wav,
                )

        if voice_state is None:
            voice_state = self._model.get_state_for_audio_prompt(str(reference_wav))
            self._export_state(voice_state, embedding_path)

        audio = self._model.generate_audio(voice_state, text)
        audio_np = (
            audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        )
        return SynthesisChunkResult(
            audio=np.asarray(audio_np, dtype=np.float32).reshape(-1),
            sample_rate=int(getattr(self._model, "sample_rate", 24000)),
            watermarked=False,
            inference_sec=max(time.perf_counter() - t0, 1e-4),
        )
