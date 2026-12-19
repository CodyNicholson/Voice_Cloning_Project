"""Resemble AI Chatterbox TTS adapter with built-in audio watermarking."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from safetensors.numpy import save_file

from voice_clone.domain.errors import EngineError
from voice_clone.domain.models import (
    EmbeddingArtifact,
    SynthesisChunkResult,
    SynthesisOptions,
)
from voice_clone.infrastructure.tts.base import BaseTTSEngine


class ChatterboxTTSEngine(BaseTTSEngine):
    """MIT-licensed multilingual Chatterbox adapter with built-in PerTh watermark."""

    def __init__(self, model_id: str | None = None) -> None:
        super().__init__()
        self._model_id = model_id or "ResembleAI/chatterbox"
        self._model: Any = None

    @property
    def engine_name(self) -> str:
        return "chatterbox"

    @property
    def model_version(self) -> str:
        return self._model_id

    @property
    def supports_watermarking(self) -> bool:
        return True

    def _load_model(self) -> None:
        try:
            import torch
            from chatterbox.tts import ChatterboxTTS
        except ImportError as exc:
            raise EngineError(
                "chatterbox-tts is not installed. Install with: uv sync --extra chatterbox"
            ) from exc

        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        self._model = ChatterboxTTS.from_pretrained(device=device)

    def _unload_model(self) -> None:
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:  # pragma: no cover
            logging.getLogger(__name__).debug("Optional CUDA cache cleanup skipped: %s", exc)

    def extract_speaker_state(
        self,
        reference_wav: Path,
        transcript: str,
        output_embedding_path: Path,
        language: str = "en",
    ) -> EmbeddingArtifact:
        audio, sr = sf.read(reference_wav, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=16)

        output_embedding_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {"mfcc_mean": np.mean(mfcc, axis=1).astype(np.float32)},
            str(output_embedding_path),
            metadata={
                "engine": self.engine_name,
                "model_version": self.model_version,
                "language": language,
                "transcript_chars": str(len(transcript)),
            },
        )
        return EmbeddingArtifact(
            path=output_embedding_path,
            engine_name=self.engine_name,
            model_version=self.model_version,
            metadata={"watermarked": True},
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
        del embedding_path, reference_transcript, language
        t0 = time.perf_counter()
        self.load()

        exaggeration = float(np.clip(0.5 + (options.temperature - 0.7) * 0.5, 0.1, 1.5))
        wav = self._model.generate(
            text,
            audio_prompt_path=str(reference_wav),
            exaggeration=exaggeration,
        )
        audio_np = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
        return SynthesisChunkResult(
            audio=np.asarray(audio_np, dtype=np.float32).reshape(-1),
            sample_rate=int(getattr(self._model, "sr", 24000)),
            watermarked=True,
            inference_sec=max(time.perf_counter() - t0, 1e-4),
        )
