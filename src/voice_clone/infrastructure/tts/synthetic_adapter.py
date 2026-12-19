"""Zero-download deterministic spectral-cloning TTS adapter for offline dev & CI."""

from __future__ import annotations

import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from safetensors.numpy import load_file, save_file

from voice_clone.domain.models import (
    EmbeddingArtifact,
    SynthesisChunkResult,
    SynthesisOptions,
)
from voice_clone.infrastructure.tts.base import BaseTTSEngine


class SyntheticTTSEngine(BaseTTSEngine):
    """Offline spectral-profile voice cloner saving real acoustic stats in .safetensors."""

    def __init__(self, sample_rate: int = 24000) -> None:
        super().__init__()
        self._sample_rate = sample_rate

    @property
    def engine_name(self) -> str:
        return "synthetic"

    @property
    def model_version(self) -> str:
        return "synthetic-formant-v1"

    def extract_speaker_state(
        self,
        reference_wav: Path,
        transcript: str,
        output_embedding_path: Path,
        language: str = "en",
    ) -> EmbeddingArtifact:
        self.load()
        audio, sr = sf.read(reference_wav, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)

        f0 = librosa.yin(audio, fmin=70.0, fmax=360.0, sr=sr)
        valid_f0 = f0[(f0 > 75.0) & (f0 < 350.0)]
        f0_mean = float(np.median(valid_f0)) if valid_f0.size > 0 else 155.0
        f0_std = float(np.std(valid_f0)) if valid_f0.size > 0 else 18.0

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=16)
        mfcc_mean = np.mean(mfcc, axis=1).astype(np.float32)
        rms_target = float(np.sqrt(np.mean(np.square(audio)) + 1e-9))

        output_embedding_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "f0_stats": np.array([f0_mean, f0_std, rms_target], dtype=np.float32),
                "mfcc_mean": mfcc_mean,
            },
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
            metadata={"f0_hz": round(f0_mean, 2), "sample_rate": int(sr)},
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
        del reference_wav, reference_transcript, language
        t0 = time.perf_counter()
        self.load()

        tensors = load_file(str(embedding_path))
        f0_stats = tensors["f0_stats"]
        mfcc_mean = tensors["mfcc_mean"]

        base_f0 = float(np.clip(f0_stats[0], 80.0, 320.0))
        f0_spread = float(np.clip(f0_stats[1], 5.0, 40.0))
        rms_target = float(np.clip(f0_stats[2], 0.05, 0.25))

        seed_val = options.seed if options.seed is not None else abs(hash(text)) % (2**31)
        rng = np.random.default_rng(seed_val)

        words = max(1, len(text.split()))
        duration_sec = float(np.clip((words * 0.28) / max(options.speed, 0.5), 0.35, 18.0))
        n_samples = int(duration_sec * self._sample_rate)
        t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)

        # Prosodic pitch contour modulated by speaker F0 and temperature
        pitch_mod = (
            1.0
            + (0.04 + 0.03 * options.temperature) * np.sin(2.0 * np.pi * 1.4 * t)
            + (f0_spread / 1000.0) * np.cos(2.0 * np.pi * 0.7 * t)
        )
        inst_freq = base_f0 * pitch_mod
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(self._sample_rate)

        # Harmonic stack weighted gently by MFCC fingerprint
        harmonic_weights = np.array([1.0, 0.55, 0.32, 0.18, 0.10], dtype=np.float32)
        mfcc_tilt = float(np.tanh(float(mfcc_mean[1]) / 50.0)) if mfcc_mean.size > 1 else 0.0
        wave = np.zeros(n_samples, dtype=np.float32)
        for idx, weight in enumerate(harmonic_weights, start=1):
            w = weight * (1.0 + 0.15 * mfcc_tilt * (idx - 1))
            wave += float(w) * np.sin(idx * phase)

        # Syllable-like amplitude envelope (3-5 Hz speech rhythm) + light breath noise
        syllable_rate = 3.8 * options.speed
        envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * syllable_rate * t) ** 2
        fade_n = min(int(0.015 * self._sample_rate), n_samples // 4)
        if fade_n > 0:
            envelope[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            envelope[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

        breath = rng.normal(0.0, 0.008 * max(0.2, options.temperature), n_samples).astype(
            np.float32
        )
        signal = (wave * envelope + breath).astype(np.float32)

        cur_rms = float(np.sqrt(np.mean(np.square(signal)) + 1e-9))
        signal = (signal * (rms_target / cur_rms)).astype(np.float32)
        peak = float(np.max(np.abs(signal))) if signal.size else 0.0
        if peak > 0.95:
            signal = (signal * (0.95 / peak)).astype(np.float32)

        inference_sec = max(time.perf_counter() - t0, 1e-4)
        return SynthesisChunkResult(
            audio=signal,
            sample_rate=self._sample_rate,
            watermarked=False,
            inference_sec=inference_sec,
        )
