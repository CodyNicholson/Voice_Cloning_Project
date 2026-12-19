"""Speaker profile query and deletion use cases."""

from __future__ import annotations

from voice_clone.domain.errors import SpeakerNotFoundError
from voice_clone.domain.models import GenerationRecord, VoiceProfile
from voice_clone.domain.ports import (
    ArtifactStoragePort,
    JobRepositoryPort,
    SpeakerRepositoryPort,
)


class ListSpeakersUseCase:
    """List all voice profiles belonging to an owner."""

    def __init__(self, speaker_repo: SpeakerRepositoryPort) -> None:
        self._speaker_repo = speaker_repo

    def execute(self, owner_id: str) -> list[VoiceProfile]:
        return self._speaker_repo.list_by_owner(owner_id)


class GetSpeakerUseCase:
    """Fetch a single owner-scoped voice profile."""

    def __init__(self, speaker_repo: SpeakerRepositoryPort) -> None:
        self._speaker_repo = speaker_repo

    def execute(self, owner_id: str, speaker_id: str) -> VoiceProfile:
        profile = self._speaker_repo.get(owner_id, speaker_id)
        if profile is None:
            raise SpeakerNotFoundError(f"Speaker {speaker_id!r} not found")
        return profile


class ListSpeakerGenerationsUseCase:
    """List generation history and lineage for an owner-scoped speaker."""

    def __init__(
        self,
        speaker_repo: SpeakerRepositoryPort,
        job_repo: JobRepositoryPort,
    ) -> None:
        self._speaker_repo = speaker_repo
        self._job_repo = job_repo

    def execute(self, owner_id: str, speaker_id: str) -> list[GenerationRecord]:
        if self._speaker_repo.get(owner_id, speaker_id) is None:
            raise SpeakerNotFoundError(f"Speaker {speaker_id!r} not found")
        return self._job_repo.list_generations_by_speaker(owner_id, speaker_id)


class DeleteSpeakerUseCase:
    """Delete speaker profile metadata and stored audio/embedding artifacts."""

    def __init__(
        self,
        speaker_repo: SpeakerRepositoryPort,
        storage: ArtifactStoragePort,
    ) -> None:
        self._speaker_repo = speaker_repo
        self._storage = storage

    def execute(self, owner_id: str, speaker_id: str) -> None:
        deleted = self._speaker_repo.delete(owner_id, speaker_id)
        if not deleted:
            raise SpeakerNotFoundError(f"Speaker {speaker_id!r} not found")
        self._storage.delete_speaker_artifacts(owner_id, speaker_id)
