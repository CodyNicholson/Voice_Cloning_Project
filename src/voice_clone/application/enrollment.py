"""Speaker enrollment use case: validate consent, preprocess, transcribe, extract state."""

from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from voice_clone.domain.errors import ConsentRequiredError
from voice_clone.domain.models import ConsentRecord, VoiceProfile
from voice_clone.domain.ports import (
    ArtifactStoragePort,
    ASREnginePort,
    AudioProcessorPort,
    SpeakerRepositoryPort,
    TTSEnginePort,
)


class CreateProfileUseCase:
    """Two-stage Stage 1: build and persist a reusable speaker voice profile."""

    def __init__(
        self,
        audio_processor: AudioProcessorPort,
        asr_engine: ASREnginePort,
        tts_engine: TTSEnginePort,
        speaker_repo: SpeakerRepositoryPort,
        storage: ArtifactStoragePort,
    ) -> None:
        self._audio_processor = audio_processor
        self._asr_engine = asr_engine
        self._tts_engine = tts_engine
        self._speaker_repo = speaker_repo
        self._storage = storage

    def execute(
        self,
        owner_id: str,
        raw_audio_path: Path,
        name: str,
        consent_granted: bool,
        language: str = "en",
        reference_text: str | None = None,
        consent_note: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> VoiceProfile:
        if not consent_granted:
            raise ConsentRequiredError(
                "Explicit speaker consent (consent_granted=true) is required before enrollment"
            )

        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Speaker name must not be empty")

        speaker_id = f"spk_{uuid.uuid4().hex[:16]}"
        ref_wav_path = self._storage.reference_wav_path(owner_id, speaker_id)
        emb_path = self._storage.embedding_path(owner_id, speaker_id)
        txt_path = self._storage.transcript_path(owner_id, speaker_id)
        json_path = self._storage.profile_metadata_path(owner_id, speaker_id)

        try:
            metrics = self._audio_processor.preprocess_reference(raw_audio_path, ref_wav_path)

            if reference_text and reference_text.strip():
                transcript = reference_text.strip()
                resolved_lang = language.strip() or "en"
                asr_source = "caller-provided"
            else:
                asr_res = self._asr_engine.transcribe(ref_wav_path, language=language or None)
                transcript = asr_res.text
                resolved_lang = language.strip() or asr_res.language or "en"
                asr_source = asr_res.engine_name

            self._storage.write_text(txt_path, transcript)

            embedding = self._tts_engine.extract_speaker_state(
                reference_wav=ref_wav_path,
                transcript=transcript,
                output_embedding_path=emb_path,
                language=resolved_lang,
            )

            now = datetime.now(UTC)
            combined_meta = {
                **(metadata or {}),
                "asr_source": asr_source,
                "embedding_meta": embedding.metadata,
            }
            profile = VoiceProfile(
                id=speaker_id,
                owner_id=owner_id,
                name=clean_name,
                language=resolved_lang,
                transcript=transcript,
                reference_audio_path=ref_wav_path,
                embedding_path=embedding.path,
                engine_name=embedding.engine_name,
                model_version=embedding.model_version,
                profile_version=1,
                audio_metrics=metrics,
                consent=ConsentRecord(
                    granted=True,
                    recorded_at=now,
                    note=consent_note,
                ),
                metadata=combined_meta,
                created_at=now,
                updated_at=now,
            )

            self._storage.write_json(
                json_path,
                {
                    "id": profile.id,
                    "owner_id": profile.owner_id,
                    "name": profile.name,
                    "language": profile.language,
                    "transcript": profile.transcript,
                    "engine_name": profile.engine_name,
                    "model_version": profile.model_version,
                    "profile_version": profile.profile_version,
                    "audio_metrics": asdict(profile.audio_metrics),
                    "consent": asdict(profile.consent),
                    "metadata": profile.metadata,
                    "created_at": profile.created_at.isoformat(),
                },
            )
            return self._speaker_repo.save(profile)
        except Exception:
            self._storage.delete_speaker_artifacts(owner_id, speaker_id)
            raise
