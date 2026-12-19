"""End-to-end API tests: two-stage enrollment -> async queue -> SSE -> audio -> WER -> recovery."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from voice_clone.domain.models import JobStatus, SynthesisJob, SynthesisOptions


def test_two_stage_voice_cloning_flow_wav_and_mp3(
    client: TestClient, sample_wav: Path
) -> None:
    # Health & engines discovery
    health = client.get("/v1/health")
    assert health.status_code == 200
    assert health.json()["tts_engine"] == "synthetic"

    engines = client.get("/v1/engines")
    assert engines.status_code == 200
    assert any(e["name"] == "qwen3_mlx" for e in engines.json()["engines"])

    # Stage 1: Enroll speaker
    with sample_wav.open("rb") as fh:
        enroll_resp = client.post(
            "/v1/speakers",
            files={"audio": ("sample.wav", fh, "audio/wav")},
            data={
                "name": "Studio Voice",
                "consent_granted": "true",
                "language": "en",
                "consent_note": "Unit test self-consent",
            },
        )
    assert enroll_resp.status_code == 201
    speaker = enroll_resp.json()
    speaker_id = speaker["id"]
    assert speaker["transcript"] == "Hello world this is a voice cloning test."
    assert speaker["consent"]["granted"] is True

    # Reference WAV download works
    ref_resp = client.get(f"/v1/speakers/{speaker_id}/reference")
    assert ref_resp.status_code == 200
    assert ref_resp.headers["content-type"].startswith("audio/wav")

    # Stage 2a: Async synthesis (WAV, multi-sentence chunking)
    synth_resp = client.post(
        f"/v1/speakers/{speaker_id}/synthesize",
        json={
            "text": (
                "Dr. Ada Lovelace wrote the first algorithm. " * 6
                + "This tests multi-chunk crossfading cleanly."
            ),
            "output_format": "wav",
            "speed": 1.1,
            "temperature": 0.65,
            "crossfade_ms": 40,
            "max_chunk_chars": 150,
            "seed": 42,
        },
    )
    assert synth_resp.status_code == 202
    job_data = synth_resp.json()
    job_id = job_data["id"]
    assert job_data["total_chunks"] >= 2

    # Stream SSE until terminal event
    seen_statuses: list[str] = []
    with client.stream("GET", f"/v1/jobs/{job_id}/events") as sse:
        assert sse.status_code == 200
        for line in sse.iter_lines():
            if line.startswith("data: "):
                payload = json.loads(line.removeprefix("data: "))
                seen_statuses.append(payload["status"])
                if payload["status"] in {"completed", "failed"}:
                    break
    assert "completed" in seen_statuses

    # Fetch completed audio
    audio_resp = client.get(f"/v1/jobs/{job_id}/audio")
    assert audio_resp.status_code == 200
    assert audio_resp.headers["content-type"].startswith("audio/wav")
    assert len(audio_resp.content) > 44

    # Evaluate round-trip WER
    wer_resp = client.post(f"/v1/jobs/{job_id}/evaluate-wer")
    assert wer_resp.status_code == 200
    assert "wer" in wer_resp.json()

    # Stage 2b: Synchronous synthesis (MP3, second version lineage)
    mp3_resp = client.post(
        f"/v1/speakers/{speaker_id}/synthesize?sync=true",
        json={
            "text": "Second take encoded as MP3.",
            "output_format": "mp3",
            "seed": 7,
        },
    )
    assert mp3_resp.status_code == 200
    job2 = mp3_resp.json()
    assert job2["status"] == "completed"

    mp3_audio = client.get(f"/v1/jobs/{job2['id']}/audio")
    assert mp3_audio.status_code == 200
    assert mp3_audio.headers["content-type"].startswith("audio/mpeg")

    # Verify generation lineage & version incrementing
    gens = client.get(f"/v1/speakers/{speaker_id}/generations").json()
    assert len(gens) == 2
    assert gens[0]["version"] == 2
    assert gens[1]["version"] == 1
    assert gens[1]["wer_score"] is not None

    # Unload weights endpoint
    unload = client.post("/v1/engine/unload")
    assert unload.status_code == 200
    assert unload.json()["loaded"] is False

    # Delete speaker & confirm cleanup
    del_resp = client.delete(f"/v1/speakers/{speaker_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/v1/speakers/{speaker_id}").status_code == 404


def test_stale_job_crash_recovery(client: TestClient) -> None:
    container = client.app.state.container  # type: ignore[attr-defined]
    stale_time = datetime.now(UTC) - timedelta(seconds=3600)
    stale_job = SynthesisJob(
        id="job_stale_crash",
        owner_id="local-user",
        speaker_id="spk_missing",
        status=JobStatus.RUNNING,
        input_text="Interrupted job",
        normalized_text="Interrupted job",
        options=SynthesisOptions(),
        total_chunks=1,
        created_at=stale_time,
        started_at=stale_time,
        updated_at=stale_time,
    )
    container.job_repo.create_job(stale_job)

    recovered = container.job_repo.recover_stale_jobs(max_age_seconds=60)
    assert recovered == 1

    updated = container.job_repo.get_job("local-user", "job_stale_crash")
    assert updated is not None
    assert updated.status == JobStatus.FAILED
    assert "stale" in (updated.error_message or "").lower()
