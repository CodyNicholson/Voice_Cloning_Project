"""Optional Valkey/Redis + Taskiq broker for multi-container server deployments."""

from __future__ import annotations

from typing import Any


def create_taskiq_broker(valkey_url: str) -> Any:
    """Create a Taskiq ListQueueBroker backed by Valkey/Redis when server extra is installed."""
    try:
        from taskiq_redis import ListQueueBroker
    except ImportError as exc:
        raise RuntimeError(
            "taskiq-redis is not installed. Install with: uv sync --extra server"
        ) from exc

    return ListQueueBroker(url=valkey_url)
