"""Domain layer exports."""

from voice_clone.domain.audio_stitching import compute_wer, stitch_chunks
from voice_clone.domain.errors import (
    ConsentRequiredError,
    EngineError,
    InvalidAudioError,
    JobNotFoundError,
    PathTraversalError,
    SpeakerNotFoundError,
    UnauthorizedError,
    VoiceCloneError,
)
from voice_clone.domain.models import (
    AudioFormat,
    AudioMetrics,
    ConsentRecord,
    EmbeddingArtifact,
    GenerationRecord,
    JobStatus,
    SynthesisChunkResult,
    SynthesisJob,
    SynthesisOptions,
    TranscriptResult,
    VoiceProfile,
)
from voice_clone.domain.text_processing import chunk_text, normalize_text

__all__ = [
    "AudioFormat",
    "AudioMetrics",
    "ConsentRecord",
    "ConsentRequiredError",
    "EmbeddingArtifact",
    "EngineError",
    "GenerationRecord",
    "InvalidAudioError",
    "JobNotFoundError",
    "JobStatus",
    "PathTraversalError",
    "SpeakerNotFoundError",
    "SynthesisChunkResult",
    "SynthesisJob",
    "SynthesisOptions",
    "TranscriptResult",
    "UnauthorizedError",
    "VoiceCloneError",
    "VoiceProfile",
    "chunk_text",
    "compute_wer",
    "normalize_text",
    "stitch_chunks",
]
