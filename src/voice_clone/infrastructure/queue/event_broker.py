"""In-memory per-job Server-Sent Events pub/sub broker."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Any


class EventBroker:
    """Thread/task-safe pub/sub broker delivering job progress events to SSE clients."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def publish(self, job_id: str, payload: dict[str, Any]) -> None:
        if self._loop is not None and self._loop.is_running():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is self._loop:
                self._dispatch(job_id, payload)
            else:
                self._loop.call_soon_threadsafe(self._dispatch, job_id, payload)
        else:
            self._dispatch(job_id, payload)

    def _dispatch(self, job_id: str, payload: dict[str, Any]) -> None:
        for queue in list(self._subscribers.get(job_id, [])):
            queue.put_nowait(payload)

    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers[job_id].append(queue)
        try:
            while True:
                event = await queue.get()
                yield event
                if event.get("status") in {"completed", "failed", "cancelled"}:
                    break
        finally:
            subs = self._subscribers.get(job_id, [])
            if queue in subs:
                subs.remove(queue)
            if not subs and job_id in self._subscribers:
                del self._subscribers[job_id]
