"""FastMCP server exposing two-stage voice cloning tools to local AI assistants."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from fastmcp import FastMCP

from voice_clone.application.container import AppContainer
from voice_clone.domain.models import AudioFormat, SynthesisOptions
from voice_clone.infrastructure.config import Settings, detect_hardware
from voice_clone.infrastructure.tts.registry import list_available_engines


def build_mcp_server(
    container: AppContainer | None = None,
    api_base_url: str | None = None,
) -> FastMCP:
    """Create a FastMCP instance backed by local AppContainer or a running REST API."""
    mcp = FastMCP("voice-clone")
    remote_url = (api_base_url or os.getenv("VOICE_CLONE_API_URL") or "").rstrip("/")
    local_container = container if container is not None else (
        None if remote_url else AppContainer(Settings())
    )

    def _require_local() -> AppContainer:
        if local_container is None:
            raise RuntimeError("Local AppContainer is not initialized")
        return local_container

    def _owner(owner_id: str | None) -> str:
        if owner_id:
            return owner_id
        if local_container is not None:
            return local_container.settings.default_owner_id
        return os.getenv("VOICE_CLONE_DEFAULT_OWNER_ID", "local-user")

    @mcp.tool()
    def create_voice_profile(
        audio_path: str,
        name: str,
        consent_granted: bool,
        language: str = "en",
        reference_text: str | None = None,
        consent_note: str | None = None,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        """Enroll a speaker from a local WAV/MP3/M4A file with explicit consent."""
        resolved_owner = _owner(owner_id)
        src_path = Path(audio_path).expanduser().resolve()
        if remote_url:
            with src_path.open("rb") as fh:
                resp = httpx.post(
                    f"{remote_url}/v1/speakers",
                    headers={"X-User-Id": resolved_owner},
                    files={"audio": (src_path.name, fh)},
                    data={
                        "name": name,
                        "consent_granted": str(consent_granted).lower(),
                        "language": language,
                        **({"reference_text": reference_text} if reference_text else {}),
                        **({"consent_note": consent_note} if consent_note else {}),
                    },
                    timeout=120.0,
                )
            resp.raise_for_status()
            return dict(resp.json())

        profile = _require_local().create_profile_uc.execute(
            owner_id=resolved_owner,
            raw_audio_path=src_path,
            name=name,
            consent_granted=consent_granted,
            language=language,
            reference_text=reference_text,
            consent_note=consent_note,
        )
        return {
            "id": profile.id,
            "owner_id": profile.owner_id,
            "name": profile.name,
            "language": profile.language,
            "transcript": profile.transcript,
            "engine_name": profile.engine_name,
            "model_version": profile.model_version,
            "reference_audio_path": str(profile.reference_audio_path),
            "embedding_path": str(profile.embedding_path),
            "audio_metrics": asdict(profile.audio_metrics),
        }

    @mcp.tool()
    def list_voice_profiles(owner_id: str | None = None) -> list[dict[str, Any]]:
        """List enrolled speaker profiles for the current owner."""
        resolved_owner = _owner(owner_id)
        if remote_url:
            resp = httpx.get(
                f"{remote_url}/v1/speakers",
                headers={"X-User-Id": resolved_owner},
                timeout=30.0,
            )
            resp.raise_for_status()
            return list(resp.json())

        profiles = _require_local().list_speakers_uc.execute(resolved_owner)
        return [
            {
                "id": p.id,
                "name": p.name,
                "language": p.language,
                "engine_name": p.engine_name,
                "duration_sec": p.audio_metrics.duration_sec,
                "transcript": p.transcript,
            }
            for p in profiles
        ]

    @mcp.tool()
    def delete_voice_profile(speaker_id: str, owner_id: str | None = None) -> dict[str, Any]:
        """Delete a speaker profile and its isolated audio/embedding artifacts."""
        resolved_owner = _owner(owner_id)
        if remote_url:
            resp = httpx.delete(
                f"{remote_url}/v1/speakers/{speaker_id}",
                headers={"X-User-Id": resolved_owner},
                timeout=30.0,
            )
            resp.raise_for_status()
            return {"deleted": True, "speaker_id": speaker_id}

        _require_local().delete_speaker_uc.execute(resolved_owner, speaker_id)
        return {"deleted": True, "speaker_id": speaker_id}

    @mcp.tool()
    def generate_speech(
        speaker_id: str,
        text: str,
        output_format: str = "wav",
        speed: float = 1.0,
        temperature: float = 0.7,
        crossfade_ms: int = 50,
        style_prompt: str | None = None,
        seed: int | None = None,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        """Synthesize arbitrary text using an enrolled speaker's cached voice profile."""
        resolved_owner = _owner(owner_id)
        if remote_url:
            resp = httpx.post(
                f"{remote_url}/v1/speakers/{speaker_id}/synthesize?sync=true",
                headers={"X-User-Id": resolved_owner},
                json={
                    "text": text,
                    "output_format": output_format,
                    "speed": speed,
                    "temperature": temperature,
                    "crossfade_ms": crossfade_ms,
                    "style_prompt": style_prompt,
                    "seed": seed,
                },
                timeout=300.0,
            )
            resp.raise_for_status()
            return dict(resp.json())

        active = _require_local()
        opts = SynthesisOptions(
            output_format=AudioFormat(output_format),
            speed=speed,
            temperature=temperature,
            style_prompt=style_prompt,
            seed=seed,
            crossfade_ms=crossfade_ms,
        )
        job = active.enqueue_synthesis_uc.execute(
            owner_id=resolved_owner,
            speaker_id=speaker_id,
            text=text,
            options=opts,
        )
        record = active.execute_job_uc.execute_sync(job.id)
        return {
            "job_id": job.id,
            "generation_id": record.id,
            "speaker_id": record.speaker_id,
            "version": record.version,
            "duration_sec": record.duration_sec,
            "rtf": record.rtf,
            "watermarked": record.watermarked,
            "output_format": record.output_format.value,
            "output_path": str(record.output_path),
        }

    @mcp.tool()
    def get_synthesis_job(job_id: str, owner_id: str | None = None) -> dict[str, Any]:
        """Inspect status and progress of a synthesis job."""
        resolved_owner = _owner(owner_id)
        if remote_url:
            resp = httpx.get(
                f"{remote_url}/v1/jobs/{job_id}",
                headers={"X-User-Id": resolved_owner},
                timeout=30.0,
            )
            resp.raise_for_status()
            return dict(resp.json())

        job = _require_local().job_repo.get_job(resolved_owner, job_id)
        if job is None:
            raise ValueError(f"Synthesis job {job_id!r} not found")
        return {
            "job_id": job.id,
            "speaker_id": job.speaker_id,
            "status": job.status.value,
            "progress": job.progress,
            "completed_chunks": job.completed_chunks,
            "total_chunks": job.total_chunks,
            "generation_id": job.generation_id,
            "error_message": job.error_message,
        }

    @mcp.tool()
    def list_speaker_generations(
        speaker_id: str, owner_id: str | None = None
    ) -> list[dict[str, Any]]:
        """List generation versions and lineage for a speaker."""
        resolved_owner = _owner(owner_id)
        if remote_url:
            resp = httpx.get(
                f"{remote_url}/v1/speakers/{speaker_id}/generations",
                headers={"X-User-Id": resolved_owner},
                timeout=30.0,
            )
            resp.raise_for_status()
            return list(resp.json())

        records = _require_local().list_generations_uc.execute(resolved_owner, speaker_id)
        return [
            {
                "id": r.id,
                "job_id": r.job_id,
                "version": r.version,
                "duration_sec": r.duration_sec,
                "rtf": r.rtf,
                "wer_score": r.wer_score,
                "output_path": str(r.output_path),
            }
            for r in records
        ]

    @mcp.tool()
    def evaluate_generation_wer(job_id: str, owner_id: str | None = None) -> dict[str, Any]:
        """Score round-trip Word Error Rate (WER) for a completed synthesis job."""
        resolved_owner = _owner(owner_id)
        if remote_url:
            resp = httpx.post(
                f"{remote_url}/v1/jobs/{job_id}/evaluate-wer",
                headers={"X-User-Id": resolved_owner},
                timeout=120.0,
            )
            resp.raise_for_status()
            return dict(resp.json())

        res = _require_local().evaluate_wer_uc.execute(resolved_owner, job_id)
        return asdict(res)

    @mcp.tool()
    def get_engine_status() -> dict[str, Any]:
        """Inspect active TTS/ASR engine, available adapters, and hardware."""
        if remote_url:
            resp = httpx.get(f"{remote_url}/v1/health", timeout=15.0)
            resp.raise_for_status()
            return dict(resp.json())

        active = _require_local()
        return {
            "tts_engine": active.tts_engine.engine_name,
            "tts_model_version": active.tts_engine.model_version,
            "tts_loaded": active.tts_engine.is_loaded,
            "asr_engine": active.asr_engine.engine_name,
            "hardware": detect_hardware(),
            "available_engines": list_available_engines(),
        }

    return mcp


def run_mcp_server() -> None:
    """Run FastMCP stdio server."""
    server = build_mcp_server()
    server.run()
