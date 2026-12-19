"""Shared base helper for swappable TTS engine adapters."""

from __future__ import annotations

import threading


class BaseTTSEngine:
    """Thread-safe model lifecycle management shared across TTS adapters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def supports_watermarking(self) -> bool:
        return False

    def load(self) -> None:
        with self._lock:
            if not self._loaded:
                self._load_model()
                self._loaded = True

    def unload(self) -> None:
        with self._lock:
            if self._loaded:
                self._unload_model()
                self._loaded = False

    def _load_model(self) -> None:
        return None

    def _unload_model(self) -> None:
        return None
