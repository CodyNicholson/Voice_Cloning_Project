"""Speaker enrollment, listing, reference playback, and deletion routes."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status
from fastapi.responses import FileResponse

from voice_clone.api.auth import get_container, get_owner_id
from voice_clone.api.schemas import GenerationResponse, SpeakerProfileResponse
from voice_clone.application.container import AppContainer
from voice_clone.domain.errors import InvalidAudioError

router = APIRouter(prefix="/v1/speakers", tags=["speakers"])


@router.post(
    "",
    response_model=SpeakerProfileResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_speaker(
    audio: UploadFile = File(...),
    name: str = Form(...),
    consent_granted: bool = Form(...),
    language: str = Form(default="en"),
    reference_text: str | None = Form(default=None),
    consent_note: str | None = Form(default=None),
    metadata_json: str | None = Form(default=None),
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> SpeakerProfileResponse:
    """Stage 1: Ingest reference speech, preprocess, transcribe, and persist speaker profile."""
    extra_meta: dict[str, Any] | None = None
    if metadata_json and metadata_json.strip():
        try:
            parsed = json.loads(metadata_json)
            if isinstance(parsed, dict):
                extra_meta = parsed
        except json.JSONDecodeError as exc:
            raise ValueError("metadata_json must be a valid JSON object") from exc

    raw_suffix = Path(audio.filename or "upload.wav").suffix.lower() or ".wav"
    content = await audio.read()
    if not content:
        raise InvalidAudioError("Uploaded audio file is empty")
    if len(content) > container.settings.max_upload_bytes:
        raise InvalidAudioError("Uploaded audio file exceeds maximum upload size")

    with tempfile.TemporaryDirectory(prefix="vc_upload_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"input{raw_suffix}"
        tmp_path.write_bytes(content)
        profile = await asyncio.to_thread(
            container.create_profile_uc.execute,
            owner_id=owner_id,
            raw_audio_path=tmp_path,
            name=name,
            consent_granted=consent_granted,
            language=language,
            reference_text=reference_text,
            consent_note=consent_note,
            metadata=extra_meta,
        )

    return SpeakerProfileResponse.from_domain(profile)


@router.get("", response_model=list[SpeakerProfileResponse])
async def list_speakers(
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> list[SpeakerProfileResponse]:
    """List all enrolled speaker profiles for the current owner."""
    profiles = await asyncio.to_thread(container.list_speakers_uc.execute, owner_id)
    return [SpeakerProfileResponse.from_domain(p) for p in profiles]


@router.get("/{speaker_id}", response_model=SpeakerProfileResponse)
async def get_speaker(
    speaker_id: str,
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> SpeakerProfileResponse:
    """Fetch a single speaker profile."""
    profile = await asyncio.to_thread(container.get_speaker_uc.execute, owner_id, speaker_id)
    return SpeakerProfileResponse.from_domain(profile)


@router.get("/{speaker_id}/reference")
async def download_reference_audio(
    speaker_id: str,
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> FileResponse:
    """Stream the cleaned mono 16-bit reference WAV for playback verification."""
    profile = await asyncio.to_thread(container.get_speaker_uc.execute, owner_id, speaker_id)
    return FileResponse(
        path=profile.reference_audio_path,
        media_type="audio/wav",
        filename=f"{profile.id}_reference.wav",
    )


@router.get("/{speaker_id}/generations", response_model=list[GenerationResponse])
async def list_speaker_generations(
    speaker_id: str,
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> list[GenerationResponse]:
    """List all synthesized generation versions and lineage for a speaker."""
    records = await asyncio.to_thread(
        container.list_generations_uc.execute, owner_id, speaker_id
    )
    return [GenerationResponse.from_domain(r) for r in records]


@router.delete("/{speaker_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_speaker(
    speaker_id: str,
    owner_id: str = Depends(get_owner_id),
    container: AppContainer = Depends(get_container),
) -> Response:
    """Delete a speaker profile and its isolated audio/embedding artifacts."""
    await asyncio.to_thread(container.delete_speaker_uc.execute, owner_id, speaker_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
