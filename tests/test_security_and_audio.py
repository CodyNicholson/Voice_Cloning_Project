"""Tests for FFmpeg preprocessing, consent enforcement, path traversal, and user isolation."""

from __future__ import annotations

from pathlib import Path

import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from tests.conftest import convert_wav_to_mp3

from voice_clone.domain.errors import InvalidAudioError, PathTraversalError, UnauthorizedError
from voice_clone.infrastructure.audio.ffmpeg_processor import FFmpegAudioProcessor
from voice_clone.infrastructure.storage.local_storage import (
    LocalArtifactStorage,
    validate_safe_identifier,
)


def test_ffmpeg_preprocess_wav_and_mp3(tmp_path: Path, sample_wav: Path) -> None:
    processor = FFmpegAudioProcessor(target_sample_rate=24000, min_reference_sec=3.0)

    clean_wav = tmp_path / "clean_from_wav.wav"
    metrics = processor.preprocess_reference(sample_wav, clean_wav)
    assert clean_wav.exists()
    info = sf.info(clean_wav)
    assert info.samplerate == 24000
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert 3.5 <= metrics.duration_sec <= 4.6

    mp3_src = convert_wav_to_mp3(sample_wav, tmp_path / "sample.mp3")
    clean_from_mp3 = tmp_path / "clean_from_mp3.wav"
    mp3_metrics = processor.preprocess_reference(mp3_src, clean_from_mp3)
    assert clean_from_mp3.exists()
    assert mp3_metrics.channels == 1
    assert mp3_metrics.duration_sec >= 3.0


def test_ffmpeg_rejects_too_short_and_bad_extension(tmp_path: Path, short_wav: Path) -> None:
    processor = FFmpegAudioProcessor(target_sample_rate=24000, min_reference_sec=3.0)
    with pytest.raises(InvalidAudioError, match="too short"):
        processor.preprocess_reference(short_wav, tmp_path / "out.wav")

    bad_file = tmp_path / "evil.txt"
    bad_file.write_text("not audio", encoding="utf-8")
    with pytest.raises(InvalidAudioError, match="Unsupported audio format"):
        processor.preprocess_reference(bad_file, tmp_path / "out2.wav")


def test_storage_prevents_path_traversal(tmp_path: Path) -> None:
    storage = LocalArtifactStorage(tmp_path / "storage")
    with pytest.raises(UnauthorizedError):
        validate_safe_identifier("../escape", "owner_id")
    with pytest.raises(PathTraversalError):
        storage.speaker_dir("valid-user", "../../etc")
    with pytest.raises(PathTraversalError):
        storage.write_text(tmp_path / "outside.txt", "nope")


def test_api_enforces_consent_and_owner_isolation(
    client: TestClient, sample_wav: Path
) -> None:
    with sample_wav.open("rb") as fh:
        no_consent = client.post(
            "/v1/speakers",
            headers={"X-User-Id": "alice"},
            files={"audio": ("sample.wav", fh, "audio/wav")},
            data={"name": "Alice", "consent_granted": "false"},
        )
    assert no_consent.status_code == 403

    with sample_wav.open("rb") as fh:
        created = client.post(
            "/v1/speakers",
            headers={"X-User-Id": "alice"},
            files={"audio": ("sample.wav", fh, "audio/wav")},
            data={"name": "Alice", "consent_granted": "true"},
        )
    assert created.status_code == 201
    speaker_id = created.json()["id"]

    # Bob cannot see, synthesize against, or delete Alice's speaker profile
    assert client.get(f"/v1/speakers/{speaker_id}", headers={"X-User-Id": "bob"}).status_code == 404
    assert client.get("/v1/speakers", headers={"X-User-Id": "bob"}).json() == []
    assert (
        client.post(
            f"/v1/speakers/{speaker_id}/synthesize",
            headers={"X-User-Id": "bob"},
            json={"text": "Unauthorized access attempt."},
        ).status_code
        == 404
    )
    assert (
        client.delete(f"/v1/speakers/{speaker_id}", headers={"X-User-Id": "bob"}).status_code
        == 404
    )
