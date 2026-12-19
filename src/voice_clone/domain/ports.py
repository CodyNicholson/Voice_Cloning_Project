"""Hexagonal port interfaces (Protocols) decoupling domain from adapters."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from voice_clone.domain.models import (
    AudioFormat,
    AudioMetrics,
    EmbeddingArtifact,
    GenerationRecord,
    SynthesisChunkResult,
    SynthesisJob,
    SynthesisOptions,
    TranscriptResult,
    VoiceProfile,
)


class TTSEnginePort(Protocol):
    """Port for swappable zero-shot voice cloning engines."""

    @property
    def engine_name(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    @property
    def is_loaded(self) -> bool: ...

    @property
    def supports_watermarking(self) -> bool: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def extract_speaker_state(
        self,
        reference_wav: Path,
        transcript: str,
        output_embedding_path: Path,
        language: str = "en",
    ) -> EmbeddingArtifact: ...

    def synthesize_chunk(
        self,
        text: str,
        embedding_path: Path,
        reference_wav: Path,
        reference_transcript: str,
        language: str,
        options: SynthesisOptions,
    ) -> SynthesisChunkResult: ...


class ASREnginePort(Protocol):
    """Port for local speech-to-text transcription."""

    @property
    def engine_name(self) -> str: ...

    def transcribe(self, audio_path: Path, language: str | None = None) -> TranscriptResult: ...


class AudioProcessorPort(Protocol):
    """Port for audio validation, normalization, silence trimming, and encoding."""

    def preprocess_reference(
        self,
        raw_path: Path,
        output_wav_path: Path,
    ) -> AudioMetrics: ...

    def encode_output(
        self,
        waveform: npt.NDArray[np.float32],
        sample_rate: int,
        output_path: Path,
        output_format: AudioFormat,
    ) -> Path: ...


class SpeakerRepositoryPort(Protocol):
    """Persistence port for speaker voice profiles."""

    def save(self, profile: VoiceProfile) -> VoiceProfile: ...

    def get(self, owner_id: str, speaker_id: str) -> VoiceProfile | None: ...

    def list_by_owner(self, owner_id: str) -> list[VoiceProfile]: ...

    def delete(self, owner_id: str, speaker_id: str) -> bool: ...


class JobRepositoryPort(Protocol):
    """Persistence port for synthesis jobs and generation lineage records."""

    def create_job(self, job: SynthesisJob) -> SynthesisJob: ...

    def update_job(self, job: SynthesisJob) -> SynthesisJob: ...

    def get_job(self, owner_id: str, job_id: str) -> SynthesisJob | None: ...

    def get_job_by_id(self, job_id: str) -> SynthesisJob | None: ...

    def recover_stale_jobs(self, max_age_seconds: int) -> int: ...

    def next_generation_version(self, owner_id: str, speaker_id: str) -> int: ...

    def save_generation(self, record: GenerationRecord) -> GenerationRecord: ...

    def get_generation_by_job(self, owner_id: str, job_id: str) -> GenerationRecord | None: ...

    def list_generations_by_speaker(
        self, owner_id: str, speaker_id: str
    ) -> list[GenerationRecord]: ...

    def update_generation_wer(self, generation_id: str, wer_score: float) -> None: ...


class ArtifactStoragePort(Protocol):
    """Port for isolated per-user speaker and generation file storage."""

    def speaker_dir(self, owner_id: str, speaker_id: str) -> Path: ...

    def reference_wav_path(self, owner_id: str, speaker_id: str) -> Path: ...

    def embedding_path(self, owner_id: str, speaker_id: str) -> Path: ...

    def transcript_path(self, owner_id: str, speaker_id: str) -> Path: ...

    def profile_metadata_path(self, owner_id: str, speaker_id: str) -> Path: ...

    def generation_output_path(
        self, owner_id: str, generation_id: str, output_format: AudioFormat
    ) -> Path: ...

    def write_text(self, path: Path, content: str) -> Path: ...

    def write_json(self, path: Path, payload: dict[str, Any]) -> Path: ...

    def delete_speaker_artifacts(self, owner_id: str, speaker_id: str) -> None: ...


class JobQueuePort(Protocol):
    """Port for serial synthesis job scheduling."""

    def enqueue(self, job_id: str) -> None: ...

    def queue_size(self) -> int: ...

    def set_progress_hook(self, callback: Callable[[dict[str, Any]], None]) -> None: ...
