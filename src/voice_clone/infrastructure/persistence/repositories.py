"""SQLAlchemy repository adapters for speakers, jobs, and generation lineage."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from voice_clone.domain.models import (
    AudioFormat,
    AudioMetrics,
    ConsentRecord,
    GenerationRecord,
    JobStatus,
    SynthesisJob,
    SynthesisOptions,
    VoiceProfile,
)
from voice_clone.infrastructure.persistence.database import (
    GenerationORM,
    SpeakerORM,
    SynthesisJobORM,
)


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _speaker_to_domain(row: SpeakerORM) -> VoiceProfile:
    metrics_data = dict(row.audio_metrics_json)
    return VoiceProfile(
        id=row.id,
        owner_id=row.owner_id,
        name=row.name,
        language=row.language,
        transcript=row.transcript,
        reference_audio_path=Path(row.reference_audio_path),
        embedding_path=Path(row.embedding_path),
        engine_name=row.engine_name,
        model_version=row.model_version,
        profile_version=row.profile_version,
        audio_metrics=AudioMetrics(**metrics_data),
        consent=ConsentRecord(
            granted=row.consent_granted,
            recorded_at=_ensure_utc(row.consent_recorded_at) or datetime.now(UTC),
            note=row.consent_note,
        ),
        metadata=dict(row.metadata_json or {}),
        created_at=_ensure_utc(row.created_at) or datetime.now(UTC),
        updated_at=_ensure_utc(row.updated_at) or datetime.now(UTC),
    )


def _job_to_domain(row: SynthesisJobORM) -> SynthesisJob:
    opts_raw: dict[str, Any] = dict(row.options_json)
    options = SynthesisOptions(
        output_format=AudioFormat(opts_raw.get("output_format", "wav")),
        speed=float(opts_raw.get("speed", 1.0)),
        temperature=float(opts_raw.get("temperature", 0.7)),
        style_prompt=opts_raw.get("style_prompt"),
        seed=opts_raw.get("seed"),
        crossfade_ms=int(opts_raw.get("crossfade_ms", 50)),
        max_chunk_chars=int(opts_raw.get("max_chunk_chars", 400)),
    )
    return SynthesisJob(
        id=row.id,
        owner_id=row.owner_id,
        speaker_id=row.speaker_id,
        status=JobStatus(row.status),
        input_text=row.input_text,
        normalized_text=row.normalized_text,
        options=options,
        total_chunks=row.total_chunks,
        completed_chunks=row.completed_chunks,
        progress=row.progress,
        error_message=row.error_message,
        generation_id=row.generation_id,
        created_at=_ensure_utc(row.created_at) or datetime.now(UTC),
        started_at=_ensure_utc(row.started_at),
        completed_at=_ensure_utc(row.completed_at),
        updated_at=_ensure_utc(row.updated_at) or datetime.now(UTC),
    )


def _generation_to_domain(row: GenerationORM) -> GenerationRecord:
    return GenerationRecord(
        id=row.id,
        job_id=row.job_id,
        owner_id=row.owner_id,
        speaker_id=row.speaker_id,
        version=row.version,
        input_text=row.input_text,
        normalized_text=row.normalized_text,
        chunks_count=row.chunks_count,
        seed=row.seed,
        temperature=row.temperature,
        speed=row.speed,
        style_prompt=row.style_prompt,
        engine_name=row.engine_name,
        model_version=row.model_version,
        profile_version=row.profile_version,
        rtf=row.rtf,
        duration_sec=row.duration_sec,
        sample_rate=row.sample_rate,
        watermarked=row.watermarked,
        output_format=AudioFormat(row.output_format),
        output_path=Path(row.output_path),
        wer_score=row.wer_score,
        created_at=_ensure_utc(row.created_at) or datetime.now(UTC),
    )


class SQLAlchemySpeakerRepository:
    """Owner-isolated SQLAlchemy repository for speaker profiles."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def save(self, profile: VoiceProfile) -> VoiceProfile:
        with self._session_factory() as session:
            row = SpeakerORM(
                id=profile.id,
                owner_id=profile.owner_id,
                name=profile.name,
                language=profile.language,
                transcript=profile.transcript,
                reference_audio_path=str(profile.reference_audio_path),
                embedding_path=str(profile.embedding_path),
                engine_name=profile.engine_name,
                model_version=profile.model_version,
                profile_version=profile.profile_version,
                audio_metrics_json=asdict(profile.audio_metrics),
                consent_granted=profile.consent.granted,
                consent_recorded_at=profile.consent.recorded_at,
                consent_note=profile.consent.note,
                metadata_json=dict(profile.metadata),
                created_at=profile.created_at,
                updated_at=profile.updated_at,
            )
            session.merge(row)
            session.commit()
        return profile

    def get(self, owner_id: str, speaker_id: str) -> VoiceProfile | None:
        with self._session_factory() as session:
            stmt = select(SpeakerORM).where(
                SpeakerORM.id == speaker_id,
                SpeakerORM.owner_id == owner_id,
            )
            row = session.scalar(stmt)
            return _speaker_to_domain(row) if row is not None else None

    def list_by_owner(self, owner_id: str) -> list[VoiceProfile]:
        with self._session_factory() as session:
            stmt = (
                select(SpeakerORM)
                .where(SpeakerORM.owner_id == owner_id)
                .order_by(SpeakerORM.created_at.desc())
            )
            return [_speaker_to_domain(row) for row in session.scalars(stmt)]

    def delete(self, owner_id: str, speaker_id: str) -> bool:
        with self._session_factory() as session:
            stmt = select(SpeakerORM).where(
                SpeakerORM.id == speaker_id,
                SpeakerORM.owner_id == owner_id,
            )
            row = session.scalar(stmt)
            if row is None:
                return False
            session.delete(row)
            session.commit()
            return True


class SQLAlchemyJobRepository:
    """Owner-isolated SQLAlchemy repository for jobs and generation lineage."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create_job(self, job: SynthesisJob) -> SynthesisJob:
        return self.update_job(job)

    def update_job(self, job: SynthesisJob) -> SynthesisJob:
        opts = asdict(job.options)
        opts["output_format"] = job.options.output_format.value
        with self._session_factory() as session:
            row = SynthesisJobORM(
                id=job.id,
                owner_id=job.owner_id,
                speaker_id=job.speaker_id,
                status=job.status.value,
                input_text=job.input_text,
                normalized_text=job.normalized_text,
                options_json=opts,
                total_chunks=job.total_chunks,
                completed_chunks=job.completed_chunks,
                progress=job.progress,
                error_message=job.error_message,
                generation_id=job.generation_id,
                created_at=job.created_at,
                started_at=job.started_at,
                completed_at=job.completed_at,
                updated_at=job.updated_at,
            )
            session.merge(row)
            session.commit()
        return job

    def get_job(self, owner_id: str, job_id: str) -> SynthesisJob | None:
        with self._session_factory() as session:
            stmt = select(SynthesisJobORM).where(
                SynthesisJobORM.id == job_id,
                SynthesisJobORM.owner_id == owner_id,
            )
            row = session.scalar(stmt)
            return _job_to_domain(row) if row is not None else None

    def get_job_by_id(self, job_id: str) -> SynthesisJob | None:
        with self._session_factory() as session:
            row = session.get(SynthesisJobORM, job_id)
            return _job_to_domain(row) if row is not None else None

    def recover_stale_jobs(self, max_age_seconds: int) -> int:
        now = datetime.now(UTC)
        cutoff = now - timedelta(seconds=max_age_seconds)
        recovered = 0
        with self._session_factory() as session:
            stmt = select(SynthesisJobORM).where(
                SynthesisJobORM.status.in_([JobStatus.RUNNING.value, JobStatus.QUEUED.value]),
                SynthesisJobORM.updated_at <= cutoff,
            )
            for row in session.scalars(stmt):
                row.status = JobStatus.FAILED.value
                row.error_message = (
                    "Recovered stale synthesis job after worker restart or timeout"
                )
                row.completed_at = now
                row.updated_at = now
                recovered += 1
            if recovered:
                session.commit()
        return recovered

    def next_generation_version(self, owner_id: str, speaker_id: str) -> int:
        with self._session_factory() as session:
            stmt = select(func.max(GenerationORM.version)).where(
                GenerationORM.owner_id == owner_id,
                GenerationORM.speaker_id == speaker_id,
            )
            current_max = session.scalar(stmt)
            return int(current_max or 0) + 1

    def save_generation(self, record: GenerationRecord) -> GenerationRecord:
        with self._session_factory() as session:
            row = GenerationORM(
                id=record.id,
                job_id=record.job_id,
                owner_id=record.owner_id,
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
                output_format=record.output_format.value,
                output_path=str(record.output_path),
                wer_score=record.wer_score,
                created_at=record.created_at,
            )
            session.merge(row)
            session.commit()
        return record

    def get_generation_by_job(self, owner_id: str, job_id: str) -> GenerationRecord | None:
        with self._session_factory() as session:
            stmt = select(GenerationORM).where(
                GenerationORM.job_id == job_id,
                GenerationORM.owner_id == owner_id,
            )
            row = session.scalar(stmt)
            return _generation_to_domain(row) if row is not None else None

    def list_generations_by_speaker(
        self, owner_id: str, speaker_id: str
    ) -> list[GenerationRecord]:
        with self._session_factory() as session:
            stmt = (
                select(GenerationORM)
                .where(
                    GenerationORM.owner_id == owner_id,
                    GenerationORM.speaker_id == speaker_id,
                )
                .order_by(GenerationORM.version.desc())
            )
            return [_generation_to_domain(row) for row in session.scalars(stmt)]

    def update_generation_wer(self, generation_id: str, wer_score: float) -> None:
        with self._session_factory() as session:
            row = session.get(GenerationORM, generation_id)
            if row is not None:
                row.wer_score = wer_score
                session.commit()
