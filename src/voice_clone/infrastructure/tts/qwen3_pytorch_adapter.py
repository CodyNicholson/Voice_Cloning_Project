"""PyTorch Qwen3-TTS adapter supporting cached voice clone prompts."""

from __future__ import annotations

import inspect
import logging
import pickle  # nosec B403 - local trusted prompt tensor cache
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from voice_clone.domain.errors import EngineError
from voice_clone.domain.models import (
    EmbeddingArtifact,
    SynthesisChunkResult,
    SynthesisOptions,
)
from voice_clone.infrastructure.tts.base import BaseTTSEngine

logger = logging.getLogger(__name__)

DEFAULT_QWEN3_TORCH_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

_LANGUAGE_MAP: dict[str, str] = {
    "en": "English",
    "english": "English",
    "zh": "Chinese",
    "chinese": "Chinese",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "de": "German",
    "german": "German",
    "fr": "French",
    "french": "French",
    "ru": "Russian",
    "russian": "Russian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "es": "Spanish",
    "spanish": "Spanish",
    "it": "Italian",
    "italian": "Italian",
    "auto": "Auto",
}


def _normalize_language(language: str | None) -> str:
    if not language:
        return "Auto"
    return _LANGUAGE_MAP.get(language.strip().lower(), "Auto")


class Qwen3PyTorchTTSEngine(BaseTTSEngine):
    """Qwen3-TTS zero-shot adapter via qwen-tts on CUDA, MPS, or CPU."""

    def __init__(self, model_id: str | None = None) -> None:
        super().__init__()
        self._model_id = model_id or DEFAULT_QWEN3_TORCH_MODEL
        self._model: Any = None

    @property
    def engine_name(self) -> str:
        return "qwen3_pytorch"

    @property
    def model_version(self) -> str:
        return self._model_id

    def _load_model(self) -> None:
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise EngineError(
                "qwen-tts/torch not installed. Install with: uv sync --extra qwen"
            ) from exc

        if torch.cuda.is_available():
            device_map = "cuda:0"
            dtype = torch.bfloat16
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device_map = "mps"
            dtype = torch.float16
        else:
            device_map = "cpu"
            dtype = torch.float32

        try:
            self._model = Qwen3TTSModel.from_pretrained(
                self._model_id,
                device_map=device_map,
                dtype=dtype,
            )
        except Exception as exc:
            raise EngineError(f"Failed to load Qwen3-TTS model {self._model_id}: {exc}") from exc

    def _unload_model(self) -> None:
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception as exc:  # pragma: no cover
            logger.debug("Optional PyTorch cache cleanup skipped: %s", exc)

    def _prompt_sidecar(self, embedding_path: Path) -> Path:
        return embedding_path.with_suffix(".prompt.pkl")

    def _create_prompt(self, reference_wav: Path, transcript: str) -> Any:
        cleaned = transcript.strip()
        use_x_vector_only = not cleaned or cleaned.startswith("[Unverified transcript placeholder")
        try:
            if use_x_vector_only:
                return self._model.create_voice_clone_prompt(
                    ref_audio=str(reference_wav),
                    x_vector_only_mode=True,
                )
            return self._model.create_voice_clone_prompt(
                ref_audio=str(reference_wav),
                ref_text=cleaned,
            )
        except Exception as exc:
            raise EngineError(f"Qwen3-TTS failed to encode reference voice: {exc}") from exc

    def _save_prompt_cache(
        self,
        prompt: Any,
        output_embedding_path: Path,
        language: str,
    ) -> Path:
        output_embedding_path.parent.mkdir(parents=True, exist_ok=True)
        sidecar = self._prompt_sidecar(output_embedding_path)
        with sidecar.open("wb") as fh:
            pickle.dump(prompt, fh)

        save_file(
            {"prompt_marker": np.array([1.0], dtype=np.float32)},
            str(output_embedding_path),
            metadata={
                "engine": self.engine_name,
                "model_version": self.model_version,
                "language": language,
                "sidecar": sidecar.name,
            },
        )
        return sidecar

    def extract_speaker_state(
        self,
        reference_wav: Path,
        transcript: str,
        output_embedding_path: Path,
        language: str = "en",
    ) -> EmbeddingArtifact:
        self.load()
        prompt = self._create_prompt(reference_wav, transcript)
        sidecar = self._save_prompt_cache(prompt, output_embedding_path, language)
        return EmbeddingArtifact(
            path=output_embedding_path,
            engine_name=self.engine_name,
            model_version=self.model_version,
            metadata={"sidecar": str(sidecar)},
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
        t0 = time.perf_counter()
        self.load()

        sidecar = self._prompt_sidecar(embedding_path)
        prompt: Any = None
        if sidecar.exists():
            try:
                with sidecar.open("rb") as fh:
                    prompt = pickle.load(fh)  # noqa: S301  # nosec B301 - internal prompt cache
            except Exception as exc:
                logger.warning(
                    "Cached prompt sidecar %s unreadable (%s); re-extracting from %s",
                    sidecar,
                    exc,
                    reference_wav,
                )

        if prompt is None:
            prompt = self._create_prompt(reference_wav, reference_transcript)
            self._save_prompt_cache(prompt, embedding_path, language)

        kwargs: dict[str, Any] = {
            "text": text,
            "language": _normalize_language(language),
            "voice_clone_prompt": prompt,
        }
        if options.style_prompt:
            sig = inspect.signature(self._model.generate_voice_clone)
            if "instruction" in sig.parameters:
                kwargs["instruction"] = options.style_prompt

        try:
            wavs, sr = self._model.generate_voice_clone(**kwargs)
        except Exception as exc:
            raise EngineError(f"Qwen3-TTS synthesis failed: {exc}") from exc

        audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        audio_np = np.asarray(audio, dtype=np.float32).reshape(-1)
        return SynthesisChunkResult(
            audio=audio_np,
            sample_rate=int(sr),
            watermarked=False,
            inference_sec=max(time.perf_counter() - t0, 1e-4),
        )
