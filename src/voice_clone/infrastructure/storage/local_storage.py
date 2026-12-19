"""Local filesystem artifact storage with strict per-user isolation."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from voice_clone.domain.errors import PathTraversalError, UnauthorizedError
from voice_clone.domain.models import AudioFormat

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def validate_safe_identifier(value: str, label: str = "identifier") -> str:
    """Validate that an ID or owner segment contains no path traversal characters."""
    if not value or not _SAFE_ID_RE.fullmatch(value):
        if label == "owner_id":
            raise UnauthorizedError(f"Invalid {label}: {value!r}")
        raise PathTraversalError(f"Unsafe {label}: {value!r}")
    return value


class LocalArtifactStorage:
    """Per-user isolated artifact storage on local disk or Docker bind mount."""

    def __init__(self, root_dir: Path) -> None:
        self.root = root_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe_join(self, *parts: str) -> Path:
        candidate = self.root.joinpath(*parts).resolve()
        if not candidate.is_relative_to(self.root):
            raise PathTraversalError("Resolved path escapes storage root")
        return candidate

    def speaker_dir(self, owner_id: str, speaker_id: str) -> Path:
        safe_owner = validate_safe_identifier(owner_id, "owner_id")
        safe_speaker = validate_safe_identifier(speaker_id, "speaker_id")
        path = self._safe_join("users", safe_owner, "speakers", safe_speaker)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def reference_wav_path(self, owner_id: str, speaker_id: str) -> Path:
        return self.speaker_dir(owner_id, speaker_id) / "reference.wav"

    def embedding_path(self, owner_id: str, speaker_id: str) -> Path:
        return self.speaker_dir(owner_id, speaker_id) / "embedding.safetensors"

    def transcript_path(self, owner_id: str, speaker_id: str) -> Path:
        return self.speaker_dir(owner_id, speaker_id) / "transcript.txt"

    def profile_metadata_path(self, owner_id: str, speaker_id: str) -> Path:
        return self.speaker_dir(owner_id, speaker_id) / "profile.json"

    def generation_output_path(
        self, owner_id: str, generation_id: str, output_format: AudioFormat
    ) -> Path:
        safe_owner = validate_safe_identifier(owner_id, "owner_id")
        safe_gen = validate_safe_identifier(generation_id, "generation_id")
        ext = output_format.value
        gen_dir = self._safe_join("users", safe_owner, "generations")
        gen_dir.mkdir(parents=True, exist_ok=True)
        return self._safe_join("users", safe_owner, "generations", f"{safe_gen}.{ext}")

    def write_text(self, path: Path, content: str) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise PathTraversalError("Cannot write outside storage root")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding="utf-8")
        return resolved

    def write_json(self, path: Path, payload: dict[str, Any]) -> Path:
        return self.write_text(path, json.dumps(payload, indent=2, sort_keys=True, default=str))

    def delete_speaker_artifacts(self, owner_id: str, speaker_id: str) -> None:
        safe_owner = validate_safe_identifier(owner_id, "owner_id")
        safe_speaker = validate_safe_identifier(speaker_id, "speaker_id")
        target = self._safe_join("users", safe_owner, "speakers", safe_speaker)
        if target.exists():
            shutil.rmtree(target)
