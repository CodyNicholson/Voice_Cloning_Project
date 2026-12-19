"""Pydantic v2 request and response schemas for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from voice_clone.domain.models import (
    AudioFormat,
    GenerationRecord,
    JobStatus,
    SynthesisJob,
    VoiceProfile,
)


class AudioMetricsResponse(BaseModel):
    duration_sec: float
    sample_rate: int
    channels: int
    rms_dbfs: float
    peak_dbfs: float
    snr_db: float
    clipped_samples: int


class ConsentResponse(BaseModel):
    granted: bool
    recorded_at: datetime
    note: str | None = None


class SpeakerProfileResponse(BaseModel):
    id: str
    owner_id: str
    name: str
    language: str
    transcript: str
    engine_name: str
    model_version: str
    profile_version: int
    audio_metrics: AudioMetricsResponse
    consent: ConsentResponse
    metadata: dict[str, Any]
    reference_audio_url: str
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_domain(cls, profile: VoiceProfile) -> SpeakerProfileResponse:
        return cls(
            id=profile.id,
            owner_id=profile.owner_id,
            name=profile.name,
            language=profile.language,
            transcript=profile.transcript,
            engine_name=profile.engine_name,
            model_version=profile.model_version,
            profile_version=profile.profile_version,
            audio_metrics=AudioMetricsResponse(
                duration_sec=profile.audio_metrics.duration_sec,
                sample_rate=profile.audio_metrics.sample_rate,
                channels=profile.audio_metrics.channels,
                rms_dbfs=profile.audio_metrics.rms_dbfs,
                peak_dbfs=profile.audio_metrics.peak_dbfs,
                snr_db=profile.audio_metrics.snr_db,
                clipped_samples=profile.audio_metrics.clipped_samples,
            ),
            consent=ConsentResponse(
                granted=profile.consent.granted,
                recorded_at=profile.consent.recorded_at,
                note=profile.consent.note,
            ),
            metadata=profile.metadata,
            reference_audio_url=f"/v1/speakers/{profile.id}/reference",
            created_at=profile.created_at,
            updated_at=profile.updated_at,
        )


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=100000)
    output_format: AudioFormat = AudioFormat.WAV
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    style_prompt: str | None = Field(default=None, max_length=500)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    crossfade_ms: int = Field(default=50, ge=0, le=200)
    max_chunk_chars: int = Field(default=400, ge=100, le=5000)


class SynthesisJobResponse(BaseModel):
    id: str
    speaker_id: str
    status: JobStatus
    total_chunks: int
    completed_chunks: int
    progress: float
    error_message: str | None = None
    generation_id: str | None = None
    status_url: str
    events_url: str
    audio_url: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @classmethod
    def from_domain(cls, job: SynthesisJob) -> SynthesisJobResponse:
        return cls(
            id=job.id,
            speaker_id=job.speaker_id,
            status=job.status,
            total_chunks=job.total_chunks,
            completed_chunks=job.completed_chunks,
            progress=round(job.progress, 4),
            error_message=job.error_message,
            generation_id=job.generation_id,
            status_url=f"/v1/jobs/{job.id}",
            events_url=f"/v1/jobs/{job.id}/events",
            audio_url=f"/v1/jobs/{job.id}/audio" if job.generation_id else None,
            created_at=job.created_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
        )


class GenerationResponse(BaseModel):
    id: str
    job_id: str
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
    audio_url: str
    wer_score: float | None = None
    created_at: datetime

    @classmethod
    def from_domain(cls, record: GenerationRecord) -> GenerationResponse:
        return cls(
            id=record.id,
            job_id=record.job_id,
            speaker_id=record.speaker_id,
            version=record.version,
            input_text=record.input_text,
            normalized_text=record.normalized_text,
            chunks_count=record.chunks_count,
            seed=record.seed,
            temperature=record.temperature,
            speed=record.speed,
            style_prompt=record.style_prompt,
            engine_name=record.engine_name,
            model_version=record.model_version,
            profile_version=record.profile_version,
            rtf=record.rtf,
            duration_sec=record.duration_sec,
            sample_rate=record.sample_rate,
            watermarked=record.watermarked,
            output_format=record.output_format,
            audio_url=f"/v1/jobs/{record.job_id}/audio",
            wer_score=record.wer_score,
            created_at=record.created_at,
        )


class WEREvaluationResponse(BaseModel):
    job_id: str
    generation_id: str
    wer: float
    reference_text: str
    hypothesis_text: str
    asr_engine: str


class HealthResponse(BaseModel):
    status: str
    tts_engine: str
    tts_model_version: str
    tts_loaded: bool
    asr_engine: str
    queue_size: int
    worker_busy: bool
    hardware: dict[str, Any]
    engine_notice: str | None = None
