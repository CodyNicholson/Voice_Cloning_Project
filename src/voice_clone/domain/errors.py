"""Domain exceptions for voice cloning operations."""


class VoiceCloneError(Exception):
    """Base exception for all voice cloning domain errors."""


class ConsentRequiredError(VoiceCloneError):
    """Raised when speaker enrollment lacks explicit speaker consent."""


class InvalidAudioError(VoiceCloneError):
    """Raised when uploaded or processed audio fails validation."""


class SpeakerNotFoundError(VoiceCloneError):
    """Raised when a speaker profile does not exist for the owner."""


class JobNotFoundError(VoiceCloneError):
    """Raised when a synthesis job does not exist for the owner."""


class EngineError(VoiceCloneError):
    """Raised when a TTS or ASR engine fails to initialize or execute."""


class UnauthorizedError(VoiceCloneError):
    """Raised when caller identity or API key validation fails."""


class PathTraversalError(VoiceCloneError):
    """Raised when a storage path escapes its permitted directory."""
