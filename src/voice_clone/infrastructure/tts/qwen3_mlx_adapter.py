"""Apple Silicon Qwen3-TTS adapter powered by mlx-audio."""

from __future__ import annotations

import logging
import tempfile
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

DEFAULT_QWEN3_MLX_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"


class Qwen3MLXTTSEngine(BaseTTSEngine):
    """Qwen3-TTS zero-shot voice cloning on Apple Silicon Metal via mlx-audio."""

    def __init__(self, model_id: str | None = None, sample_rate: int = 24000) -> None:
        super().__init__()
        self._model_id = model_id or DEFAULT_QWEN3_MLX_MODEL
        self._sample_rate = sample_rate
        self._model: Any = None

    @property
    def engine_name(self) -> str:
        return "qwen3_mlx"

    @property
    def model_version(self) -> str:
        return self._model_id

    def _load_model(self) -> None:
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError as exc:
            raise EngineError(
                "mlx-audio is not installed. Install with: uv sync --extra mlx"
            ) from exc
        self._model = load_model(self._model_id)

    def _unload_model(self) -> None:
        self._model = None
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception as exc:  # pragma: no cover - optional Metal cleanup
            logging.getLogger(__name__).debug("Optional MLX cache cleanup skipped: %s", exc)

    def extract_speaker_state(
        self,
        reference_wav: Path,
        transcript: str,
        output_embedding_path: Path,
        language: str = "en",
    ) -> EmbeddingArtifact:
        # Qwen3-TTS Base MLX uses ref_audio + ref_text directly for ICL; store acoustic
        # fingerprint + prompt metadata in .safetensors for inspection & consistency.
        audio, sr = sf.read(reference_wav, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=16)
        mfcc_mean = np.mean(mfcc, axis=1).astype(np.float32)

        output_embedding_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {"mfcc_mean": mfcc_mean},
            str(output_embedding_path),
            metadata={
                "engine": self.engine_name,
                "model_version": self.model_version,
                "language": language,
                "reference_wav": str(reference_wav),
                "ref_text_len": str(len(transcript)),
            },
        )
        return EmbeddingArtifact(
            path=output_embedding_path,
            engine_name=self.engine_name,
            model_version=self.model_version,
            metadata={"language": language},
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
        del embedding_path, language
        t0 = time.perf_counter()
        self.load()

        try:
            from mlx_audio.tts.generate import generate_audio
        except ImportError as exc:
            raise EngineError(
                "mlx-audio is not installed. Install with: uv sync --extra mlx"
            ) from exc

        with tempfile.TemporaryDirectory(prefix="vc_qwen_mlx_") as tmp_dir:
            prefix = str(Path(tmp_dir) / "chunk")
            # Never pass a preset speaker alongside ref_audio/ref_text on Base models
            generate_audio(
                model=self._model,
                text=text,
                ref_audio=str(reference_wav),
                ref_text=reference_transcript,
                speed=options.speed,
                temperature=options.temperature,
                file_prefix=prefix,
            )
            wav_files = sorted(Path(tmp_dir).glob("*.wav"))
            if not wav_files:
                raise EngineError("mlx-audio did not produce an output WAV file")
            audio, sr = sf.read(wav_files[0], dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1, dtype=np.float32)

        return SynthesisChunkResult(
            audio=np.asarray(audio, dtype=np.float32),
            sample_rate=int(sr),
            watermarked=False,
            inference_sec=max(time.perf_counter() - t0, 1e-4),
        )
