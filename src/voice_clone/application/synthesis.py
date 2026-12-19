"""Speech synthesis enqueueing and serial execution use cases."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np

from voice_clone.domain.audio_stitching import stitch_chunks
from voice_clone.domain.errors import JobNotFoundError, SpeakerNotFoundError
from voice_clone.domain.models import (
    GenerationRecord,
    JobStatus,
    SynthesisJob,
    SynthesisOptions,
)
from voice_clone.domain.ports import (
    ArtifactStoragePort,
    AudioProcessorPort,
    JobQueuePort,
    JobRepositoryPort,
    SpeakerRepositoryPort,
    TTSEnginePort,
)
from voice_clone.domain.text_processing import chunk_text, normalize_text


class EnqueueSynthesisUseCase:
    """Stage 2 enqueue: normalize/chunk text, create job record, push onto serial queue."""

    def __init__(
        self,
        speaker_repo: SpeakerRepositoryPort,
        job_repo: JobRepositoryPort,
        job_queue: JobQueuePort,
    ) -> None:
        self._speaker_repo = speaker_repo
        self._job_repo = job_repo
        self._job_queue = job_queue

    def execute(
        self,
        owner_id: str,
        speaker_id: str,
        text: str,
        options: SynthesisOptions | None = None,
    ) -> SynthesisJob:
        profile = self._speaker_repo.get(owner_id, speaker_id)
        if profile is None:
            raise SpeakerNotFoundError(f"Speaker {speaker_id!r} not found")

        opts = options or SynthesisOptions()
        normalized = normalize_text(text)
        chunks = chunk_text(normalized, max_chars=opts.max_chunk_chars)
        if not chunks:
            raise ValueError("Synthesis text must contain at least one speakable character")

        now = datetime.now(UTC)
        job = SynthesisJob(
            id=f"job_{uuid.uuid4().hex[:16]}",
            owner_id=owner_id,
            speaker_id=speaker_id,
            status=JobStatus.QUEUED,
            input_text=text,
            normalized_text=normalized,
            options=opts,
            total_chunks=len(chunks),
            completed_chunks=0,
            progress=0.0,
            created_at=now,
            updated_at=now,
        )
        self._job_repo.create_job(job)
        self._job_queue.enqueue(job.id)
        return job


class ExecuteSynthesisJobUseCase:
    """Executes one queued synthesis job serially, stitching and persisting lineage."""

    def __init__(
        self,
        speaker_repo: SpeakerRepositoryPort,
        job_repo: JobRepositoryPort,
        tts_engine: TTSEnginePort,
        audio_processor: AudioProcessorPort,
        storage: ArtifactStoragePort,
    ) -> None:
        self._speaker_repo = speaker_repo
        self._job_repo = job_repo
        self._tts_engine = tts_engine
        self._audio_processor = audio_processor
        self._storage = storage

    def execute_sync(
        self,
        job_id: str,
        emit: Callable[[dict[str, Any]], None] | None = None,
    ) -> GenerationRecord:
        job = self._job_repo.get_job_by_id(job_id)
        if job is None:
            raise JobNotFoundError(f"Synthesis job {job_id!r} not found")

        def notify(current_job: SynthesisJob) -> None:
            if emit is not None:
                emit(
                    {
                        "job_id": current_job.id,
                        "speaker_id": current_job.speaker_id,
                        "status": current_job.status.value,
                        "completed_chunks": current_job.completed_chunks,
                        "total_chunks": current_job.total_chunks,
                        "progress": round(current_job.progress, 4),
                        "generation_id": current_job.generation_id,
                        "error_message": current_job.error_message,
                    }
                )

        try:
            profile = self._speaker_repo.get(job.owner_id, job.speaker_id)
            if profile is None:
                raise SpeakerNotFoundError(f"Speaker {job.speaker_id!r} no longer exists")

            now = datetime.now(UTC)
            job.status = JobStatus.RUNNING
            job.started_at = now
            job.updated_at = now
            self._job_repo.update_job(job)
            notify(job)

            chunks = chunk_text(job.normalized_text, max_chars=job.options.max_chunk_chars)
            waveforms: list[np.ndarray] = []
            total_infer_sec = 0.0
            sample_rate = 24000
            all_watermarked = True

            for idx, chunk in enumerate(chunks, start=1):
                res = self._tts_engine.synthesize_chunk(
                    text=chunk,
                    embedding_path=profile.embedding_path,
                    reference_wav=profile.reference_audio_path,
                    reference_transcript=profile.transcript,
                    language=profile.language,
                    options=job.options,
                )
                waveforms.append(res.audio)
                sample_rate = res.sample_rate
                total_infer_sec += res.inference_sec
                all_watermarked = all_watermarked and res.watermarked

                job.completed_chunks = idx
                job.progress = float(idx) / float(len(chunks))
                job.updated_at = datetime.now(UTC)
                self._job_repo.update_job(job)
                notify(job)

            stitched = stitch_chunks(
                waveforms,
                sample_rate=sample_rate,
                crossfade_ms=job.options.crossfade_ms,
            )
            duration_sec = round(float(stitched.shape[0]) / float(sample_rate), 4)
            rtf = round(total_infer_sec / max(duration_sec, 1e-4), 4)

            generation_id = f"gen_{uuid.uuid4().hex[:16]}"
            out_path = self._storage.generation_output_path(
                owner_id=job.owner_id,
                generation_id=generation_id,
                output_format=job.options.output_format,
            )
            self._audio_processor.encode_output(
                waveform=stitched,
                sample_rate=sample_rate,
                output_path=out_path,
                output_format=job.options.output_format,
            )

            version = self._job_repo.next_generation_version(job.owner_id, job.speaker_id)
            record = GenerationRecord(
                id=generation_id,
                job_id=job.id,
                owner_id=job.owner_id,
                speaker_id=job.speaker_id,
                version=version,
                input_text=job.input_text,
                normalized_text=job.normalized_text,
                chunks_count=len(chunks),
                seed=job.options.seed,
                temperature=job.options.temperature,
                speed=job.options.speed,
                style_prompt=job.options.style_prompt,
                engine_name=self._tts_engine.engine_name,
                model_version=self._tts_engine.model_version,
                profile_version=profile.profile_version,
                rtf=rtf,
                duration_sec=duration_sec,
                sample_rate=sample_rate,
                watermarked=all_watermarked,
                output_format=job.options.output_format,
                output_path=out_path,
            )
            self._job_repo.save_generation(record)

            done_at = datetime.now(UTC)
            job.status = JobStatus.COMPLETED
            job.generation_id = generation_id
            job.progress = 1.0
            job.completed_at = done_at
            job.updated_at = done_at
            self._job_repo.update_job(job)
            notify(job)
            return record
        except Exception as exc:
            failed_at = datetime.now(UTC)
            job.status = JobStatus.FAILED
            job.error_message = str(exc)
            job.completed_at = failed_at
            job.updated_at = failed_at
            self._job_repo.update_job(job)
            notify(job)
            raise

    async def execute_async(
        self,
        job_id: str,
        emit: Callable[[dict[str, Any]], None],
    ) -> None:
        await asyncio.to_thread(self.execute_sync, job_id, emit)
