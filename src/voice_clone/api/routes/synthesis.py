"""Speech synthesis enqueueing, SSE progress streaming, audio retrieval, and WER routes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from voice_clone.api.auth import get_container, get_owner_id
from voice_clone.api.schemas import (
    SynthesisJobResponse,
    SynthesizeRequest,
    WEREvaluationResponse,
)
from voice_clone.application.container import AppContainer
from voice_clone.domain.errors import JobNotFoundError
from voice_clone.domain.models import AudioFormat, JobStatus, SynthesisOptions

router = APIRouter(tags=["synthesis"])


@router.post(
    "/v1/speakers/{speaker_id}/synthesize",
    response_model=SynthesisJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def synthesize_speech(
    speaker_id: str,
    payload: SynthesizeRequest,
    sync: bool = Query(
        default=False,
        description="Wait for serial job completion before returning",
    ),
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> JSONResponse:
    """Stage 2: Normalize/chunk text and enqueue speech synthesis on the serial worker."""
    options = SynthesisOptions(
        output_format=payload.output_format,
        speed=payload.speed,
        temperature=payload.temperature,
        style_prompt=payload.style_prompt,
        seed=payload.seed,
        crossfade_ms=payload.crossfade_ms,
        max_chunk_chars=payload.max_chunk_chars,
    )
    job = container.enqueue_synthesis_uc.execute(
        owner_id=owner_id,
        speaker_id=speaker_id,
        text=payload.text,
        options=options,
    )

    if sync:
        deadline = asyncio.get_running_loop().time() + 120.0
        while asyncio.get_running_loop().time() < deadline:
            current = container.job_repo.get_job(owner_id, job.id)
            if current and current.status in {
                JobStatus.COMPLETED,
                JobStatus.FAILED,
                JobStatus.CANCELLED,
            }:
                code = (
                    status.HTTP_200_OK
                    if current.status == JobStatus.COMPLETED
                    else status.HTTP_500_INTERNAL_SERVER_ERROR
                )
                return JSONResponse(
                    status_code=code,
                    content=SynthesisJobResponse.from_domain(current).model_dump(mode="json"),
                )
            await asyncio.sleep(0.05)

    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content=SynthesisJobResponse.from_domain(job).model_dump(mode="json"),
    )


@router.get("/v1/jobs/{job_id}", response_model=SynthesisJobResponse)
async def get_job_status(
    job_id: str,
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> SynthesisJobResponse:
    """Poll current status and progress for an asynchronous synthesis job."""
    job = container.job_repo.get_job(owner_id, job_id)
    if job is None:
        raise JobNotFoundError(f"Synthesis job {job_id!r} not found")
    return SynthesisJobResponse.from_domain(job)


@router.get("/v1/jobs/{job_id}/events")
async def stream_job_events(
    job_id: str,
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    """Stream Server-Sent Events (SSE) progress updates until job completion."""
    job = container.job_repo.get_job(owner_id, job_id)
    if job is None:
        raise JobNotFoundError(f"Synthesis job {job_id!r} not found")

    async def event_stream() -> AsyncIterator[str]:
        initial = {
            "job_id": job.id,
            "speaker_id": job.speaker_id,
            "status": job.status.value,
            "completed_chunks": job.completed_chunks,
            "total_chunks": job.total_chunks,
            "progress": round(job.progress, 4),
            "generation_id": job.generation_id,
            "error_message": job.error_message,
        }
        yield f"event: status\ndata: {json.dumps(initial)}\n\n"
        if job.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
            return

        async for event in container.event_broker.subscribe(job_id):
            yield f"event: status\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/v1/jobs/{job_id}/audio")
async def download_synthesized_audio(
    job_id: str,
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> FileResponse:
    """Download or stream the stitched synthesized audio output for a completed job."""
    generation = container.job_repo.get_generation_by_job(owner_id, job_id)
    if generation is None:
        raise JobNotFoundError(f"Completed audio for job {job_id!r} not found")

    media_type = (
        "audio/mpeg" if generation.output_format == AudioFormat.MP3 else "audio/wav"
    )
    filename = f"{generation.speaker_id}_v{generation.version}.{generation.output_format.value}"
    return FileResponse(
        path=generation.output_path,
        media_type=media_type,
        filename=filename,
    )


@router.post("/v1/jobs/{job_id}/evaluate-wer", response_model=WEREvaluationResponse)
async def evaluate_job_wer(
    job_id: str,
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> WEREvaluationResponse:
    """Run local ASR round-trip intelligibility check (WER) on a synthesized audio file."""
    res = await asyncio.to_thread(container.evaluate_wer_uc.execute, owner_id, job_id)
    return WEREvaluationResponse(
        job_id=res.job_id,
        generation_id=res.generation_id,
        wer=res.wer,
        reference_text=res.reference_text,
        hypothesis_text=res.hypothesis_text,
        asr_engine=res.asr_engine,
    )
