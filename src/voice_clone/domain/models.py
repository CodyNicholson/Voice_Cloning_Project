"""Core domain entities and value objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


class JobStatus(StrEnum):
    """Lifecycle states of an asynchronous speech synthesis job."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AudioFormat(StrEnum):
    """Supported encoded output audio formats."""

    WAV = "wav"
    MP3 = "mp3"


@dataclass(slots=True)
class AudioMetrics:
    """Objective quality and signal metrics for preprocessed audio."""

    duration_sec: float
    sample_rate: int
    channels: int
    rms_dbfs: float
    peak_dbfs: float
    snr_db: float
    clipped_samples: int


@dataclass(slots=True)
class ConsentRecord:
    """Explicit speaker consent attestation recorded at enrollment."""

    granted: bool
    recorded_at: datetime
    note: str | None = None


@dataclass(slots=True)
class VoiceProfile:
    """Enrolled reusable speaker profile and cached embedding metadata."""

    id: str
    owner_id: str
    name: str
    language: str
    transcript: str
    reference_audio_path: Path
    embedding_path: Path
    engine_name: str
    model_version: str
    profile_version: int
    audio_metrics: AudioMetrics
    consent: ConsentRecord
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(slots=True)
class SynthesisOptions:
    """User-configurable parameters controlling speech synthesis."""

    output_format: AudioFormat = AudioFormat.WAV
    speed: float = 1.0
    temperature: float = 0.7
    style_prompt: str | None = None
    seed: int | None = None
    crossfade_ms: int = 50
    max_chunk_chars: int = 400


@dataclass(slots=True)
class SynthesisJob:
    """Asynchronous synthesis job tracking progress across chunks."""

    id: str
    owner_id: str
    speaker_id: str
    status: JobStatus
    input_text: str
    normalized_text: str
    options: SynthesisOptions
    total_chunks: int
    completed_chunks: int = 0
    progress: float = 0.0
    error_message: str | None = None
    generation_id: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    completed_at: datetime | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(slots=True)
class GenerationRecord:
    """Immutable lineage record for a synthesized audio output."""

    id: str
    job_id: str
    owner_id: str
    speaker_id: str
    version: int
    input_text: str
    normalized_text: str
    chunks_count: int
    seed: int | None
    temperature: float
    speed: float
    style_prompt: str | None
    engine_name: str
    model_version: str
    profile_version: int
    rtf: float
    duration_sec: float
    sample_rate: int
    watermarked: bool
    output_format: AudioFormat
    output_path: Path
    wer_score: float | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(slots=True)
class TranscriptResult:
    """Result returned by a local ASR transcription adapter."""

    text: str
    language: str
    confidence: float | None
    engine_name: str


@dataclass(slots=True)
class EmbeddingArtifact:
    """Persisted speaker embedding or voice state artifact."""

    path: Path
    engine_name: str
    model_version: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SynthesisChunkResult:
    """Raw mono float32 waveform generated for a single text chunk."""

    audio: npt.NDArray[np.float32]
    sample_rate: int
    watermarked: bool
    inference_sec: float
