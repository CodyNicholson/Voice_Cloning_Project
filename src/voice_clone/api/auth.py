"""Owner isolation and optional API key authentication dependencies."""

from __future__ import annotations

import hmac

from fastapi import Depends, Header, Request

from voice_clone.application.container import AppContainer
from voice_clone.domain.errors import UnauthorizedError
from voice_clone.infrastructure.storage.local_storage import validate_safe_identifier


def get_container(request: Request) -> AppContainer:
    """Retrieve the AppContainer bound to FastAPI app state."""
    return request.app.state.container


def get_owner_id(
    container: AppContainer = Depends(get_container),
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    """Resolve authenticated owner_id for strict per-user artifact & DB isolation."""
    settings = container.settings
    if settings.api_key and (
        not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key)
    ):
        raise UnauthorizedError("Invalid or missing X-API-Key")

    if x_user_id is None or not x_user_id.strip():
        if settings.require_auth_header:
            raise UnauthorizedError("X-User-Id header is required")
        return validate_safe_identifier(settings.default_owner_id, "owner_id")

    return validate_safe_identifier(x_user_id.strip(), "owner_id")
