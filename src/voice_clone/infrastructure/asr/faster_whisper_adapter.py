"""Local ASR adapter backed by faster-whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from voice_clone.domain.errors import EngineError
from voice_clone.domain.models import TranscriptResult

_WHISPER_SAMPLE_RATE = 16000


class FasterWhisperASREngine:
    """Lazy-loading local speech transcription via faster-whisper."""

    def __init__(self, model_size: str = "base", device: str = "auto") -> None:
        self.model_size = model_size
        self.device = device
        self._model: Any = None

    @property
    def engine_name(self) -> str:
        return f"faster-whisper-{self.model_size}"

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise EngineError(
                    "faster-whisper is not installed. Install with: uv sync --extra asr"
                ) from exc
            compute_type = "float16" if self.device == "cuda" else "int8"
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=compute_type,
            )
        return self._model

    def _load_audio_16k(self, audio_path: Path) -> np.ndarray:
        """Load mono float32 waveform resampled to 16 kHz without PyAV."""
        audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        if int(sr) != _WHISPER_SAMPLE_RATE:
            audio = librosa.resample(
                audio,
                orig_sr=int(sr),
                target_sr=_WHISPER_SAMPLE_RATE,
            )
        return np.asarray(audio, dtype=np.float32)

    def transcribe(self, audio_path: Path, language: str | None = None) -> TranscriptResult:
        model = self._get_model()
        audio_16k = self._load_audio_16k(audio_path)
        segments, info = model.transcribe(
            audio_16k,
            language=language or None,
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        detected_lang = getattr(info, "language", None) or language or "en"
        lang_prob = getattr(info, "language_probability", None)
        return TranscriptResult(
            text=text,
            language=str(detected_lang),
            confidence=float(lang_prob) if lang_prob is not None else None,
            engine_name=self.engine_name,
        )
