"""Round-trip intelligibility evaluation via local ASR Word Error Rate (WER)."""

from __future__ import annotations

from dataclasses import dataclass

from voice_clone.domain.audio_stitching import compute_wer
from voice_clone.domain.errors import JobNotFoundError
from voice_clone.domain.ports import ASREnginePort, JobRepositoryPort


@dataclass(slots=True)
class WEREvaluationResult:
    """Round-trip transcription comparison result."""

    job_id: str
    generation_id: str
    wer: float
    reference_text: str
    hypothesis_text: str
    asr_engine: str


class EvaluateWERUseCase:
    """Transcribe a synthesized audio output and score WER against normalized text."""

    def __init__(
        self,
        job_repo: JobRepositoryPort,
        asr_engine: ASREnginePort,
    ) -> None:
        self._job_repo = job_repo
        self._asr_engine = asr_engine

    def execute(self, owner_id: str, job_id: str) -> WEREvaluationResult:
        generation = self._job_repo.get_generation_by_job(owner_id, job_id)
        if generation is None:
            raise JobNotFoundError(f"Completed generation for job {job_id!r} not found")

        transcript = self._asr_engine.transcribe(generation.output_path)
        wer = compute_wer(generation.normalized_text, transcript.text)
        self._job_repo.update_generation_wer(generation.id, wer)
        return WEREvaluationResult(
            job_id=job_id,
            generation_id=generation.id,
            wer=wer,
            reference_text=generation.normalized_text,
            hypothesis_text=transcript.text,
            asr_engine=transcript.engine_name,
        )
