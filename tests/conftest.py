"""Shared test fixtures: synthetic speech audio generator and isolated test FastAPI app."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from voice_clone.api.app import create_app
from voice_clone.domain.models import TranscriptResult
from voice_clone.infrastructure.config import Settings


class DeterministicTestASR:
    """Fast deterministic ASR test double returning predictable transcripts."""

    def __init__(self, text: str = "Hello world this is a voice cloning test.") -> None:
        self._text = text

    @property
    def engine_name(self) -> str:
        return "test-asr"

    def transcribe(self, audio_path: Path, language: str | None = None) -> TranscriptResult:
        del audio_path
        return TranscriptResult(
            text=self._text,
            language=language or "en",
            confidence=0.99,
            engine_name=self.engine_name,
        )


def make_speech_like_wav(path: Path, duration_sec: float = 4.5, sample_rate: int = 24000) -> Path:
    """Create a realistic voiced harmonic WAV clip (non-silent) for FFmpeg + librosa tests."""
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)

    # Leading & trailing 0.25s silence to verify silence trimming works
    envelope = np.ones(n_samples, dtype=np.float32)
    sil = int(0.25 * sample_rate)
    if n_samples > 2 * sil:
        envelope[:sil] = 0.0
        envelope[-sil:] = 0.0
        # Syllabic modulation across the active speech region
        envelope[sil:-sil] = 0.4 + 0.6 * (np.sin(2.0 * np.pi * 3.5 * t[sil:-sil]) ** 2)

    f0 = 148.0 + 12.0 * np.sin(2.0 * np.pi * 1.1 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sample_rate)
    signal = (
        0.25 * np.sin(phase)
        + 0.12 * np.sin(2.0 * phase)
        + 0.06 * np.sin(3.0 * phase)
    ) * envelope

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, signal.astype(np.float32), sample_rate, subtype="PCM_16")
    return path


def convert_wav_to_mp3(wav_path: Path, mp3_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "ffmpeg must be available on PATH"
    res = subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "128k",
            str(mp3_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    return mp3_path


@pytest.fixture()
def sample_wav(tmp_path: Path) -> Path:
    return make_speech_like_wav(tmp_path / "sample.wav", duration_sec=4.5)


@pytest.fixture()
def short_wav(tmp_path: Path) -> Path:
    return make_speech_like_wav(tmp_path / "too_short.wav", duration_sec=1.0)


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        storage_dir=tmp_path / "storage",
        tts_engine="synthetic",
        asr_engine="fallback",
        idle_unload_seconds=0,
    )


@pytest.fixture()
def client(test_settings: Settings) -> Iterator[TestClient]:
    app = create_app(
        settings=test_settings,
        asr_engine=DeterministicTestASR(),
    )
    with TestClient(app) as test_client:
        yield test_client
