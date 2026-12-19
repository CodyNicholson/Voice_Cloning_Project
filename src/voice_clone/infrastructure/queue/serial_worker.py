"""Single-concurrency serial worker queue with idle model unloading."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from voice_clone.domain.ports import TTSEnginePort
from voice_clone.infrastructure.queue.event_broker import EventBroker

logger = logging.getLogger(__name__)


class SerialSynthesisWorker:
    """Executes synthesis jobs strictly one at a time to prevent GPU/RAM contention."""

    def __init__(
        self,
        job_runner: Callable[[str, Callable[[dict[str, Any]], None]], Awaitable[None]],
        tts_engine: TTSEnginePort,
        event_broker: EventBroker,
        idle_unload_seconds: int = 300,
    ) -> None:
        self._job_runner = job_runner
        self._tts_engine = tts_engine
        self._event_broker = event_broker
        self._idle_unload_seconds = idle_unload_seconds

        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._inference_lock = asyncio.Lock()
        self._progress_hook: Callable[[dict[str, Any]], None] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._reaper_task: asyncio.Task[None] | None = None
        self._last_active_ts: float = time.monotonic()
        self._stopping = False

    def set_progress_hook(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._progress_hook = callback

    def enqueue(self, job_id: str) -> None:
        self._queue.put_nowait(job_id)

    def queue_size(self) -> int:
        return self._queue.qsize()

    @property
    def is_busy(self) -> bool:
        return self._inference_lock.locked()

    async def start(self) -> None:
        self._stopping = False
        self._event_broker.bind_loop(asyncio.get_running_loop())
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._consume_loop(), name="serial-tts-worker")
        if self._idle_unload_seconds > 0 and (
            self._reaper_task is None or self._reaper_task.done()
        ):
            self._reaper_task = asyncio.create_task(
                self._idle_unload_loop(), name="tts-idle-unloader"
            )

    async def stop(self) -> None:
        self._stopping = True
        for task in (self._worker_task, self._reaper_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._worker_task = None
        self._reaper_task = None

    def _emit(self, payload: dict[str, Any]) -> None:
        job_id = str(payload.get("job_id", ""))
        if job_id:
            self._event_broker.publish(job_id, payload)
        if self._progress_hook is not None:
            self._progress_hook(payload)

    async def _consume_loop(self) -> None:
        while not self._stopping:
            job_id = await self._queue.get()
            try:
                async with self._inference_lock:
                    self._last_active_ts = time.monotonic()
                    await self._job_runner(job_id, self._emit)
                    self._last_active_ts = time.monotonic()
            except Exception:  # pragma: no cover - job runner handles domain failures
                logger.exception("Unhandled error while running synthesis job %s", job_id)
            finally:
                self._queue.task_done()

    async def _idle_unload_loop(self) -> None:
        poll_interval = min(15.0, max(1.0, self._idle_unload_seconds / 4.0))
        while not self._stopping:
            await asyncio.sleep(poll_interval)
            if (
                self._tts_engine.is_loaded
                and not self._inference_lock.locked()
                and self._queue.empty()
                and (time.monotonic() - self._last_active_ts) >= self._idle_unload_seconds
            ):
                logger.info("Unloading idle TTS model after %ss", self._idle_unload_seconds)
                self._tts_engine.unload()
