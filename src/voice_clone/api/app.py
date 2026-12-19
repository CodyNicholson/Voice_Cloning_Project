"""FastAPI application factory, lifespan management, and domain error mapping."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from voice_clone.api.routes import speakers, synthesis, system
from voice_clone.application.container import AppContainer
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
from voice_clone.domain.ports import ASREnginePort, TTSEnginePort
from voice_clone.infrastructure.config import Settings


def create_app(
    settings: Settings | None = None,
    tts_engine: TTSEnginePort | None = None,
    asr_engine: ASREnginePort | None = None,
) -> FastAPI:
    """Construct the FastAPI app wired to the hexagonal application container."""
    container = AppContainer(
        settings=settings,
        tts_engine=tts_engine,
        asr_engine=asr_engine,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container.job_repo.recover_stale_jobs(
            app.state.container.settings.stale_job_timeout_seconds
        )
        await app.state.container.worker.start()
        try:
            yield
        finally:
            await app.state.container.worker.stop()

    app = FastAPI(
        title="Zero-Shot Voice Cloning API",
        version="0.1.0",
        description=(
            "Two-stage asynchronous zero-shot voice cloning service behind a swappable "
            "hexagonal TTS engine port."
        ),
        lifespan=lifespan,
    )
    app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3001",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ConsentRequiredError)
    async def _consent_error(_req: Request, exc: ConsentRequiredError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": str(exc), "error_code": "consent_required"},
        )

    @app.exception_handler(UnauthorizedError)
    async def _auth_error(_req: Request, exc: UnauthorizedError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": str(exc), "error_code": "unauthorized"},
        )

    @app.exception_handler(SpeakerNotFoundError)
    @app.exception_handler(JobNotFoundError)
    async def _not_found_error(_req: Request, exc: VoiceCloneError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc), "error_code": "not_found"},
        )

    @app.exception_handler(InvalidAudioError)
    @app.exception_handler(PathTraversalError)
    @app.exception_handler(ValueError)
    async def _bad_request_error(_req: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc), "error_code": "bad_request"},
        )

    @app.exception_handler(EngineError)
    async def _engine_error(_req: Request, exc: EngineError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc), "error_code": "engine_unavailable"},
        )

    app.include_router(system.router)
    app.include_router(speakers.router)
    app.include_router(synthesis.router)
    return app


app = create_app()
