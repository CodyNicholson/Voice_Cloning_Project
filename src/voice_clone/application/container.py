"""Application dependency container wiring ports, adapters, and use cases."""

from __future__ import annotations

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from voice_clone.application.enrollment import CreateProfileUseCase
from voice_clone.application.evaluation import EvaluateWERUseCase
from voice_clone.application.speakers import (
    DeleteSpeakerUseCase,
    GetSpeakerUseCase,
    ListSpeakerGenerationsUseCase,
    ListSpeakersUseCase,
)
from voice_clone.application.synthesis import (
    EnqueueSynthesisUseCase,
    ExecuteSynthesisJobUseCase,
)
from voice_clone.domain.ports import ASREnginePort, TTSEnginePort
from voice_clone.infrastructure.asr.registry import create_asr_engine
from voice_clone.infrastructure.audio.ffmpeg_processor import FFmpegAudioProcessor
from voice_clone.infrastructure.config import Settings
from voice_clone.infrastructure.persistence.database import init_db
from voice_clone.infrastructure.persistence.repositories import (
    SQLAlchemyJobRepository,
    SQLAlchemySpeakerRepository,
)
from voice_clone.infrastructure.queue.event_broker import EventBroker
from voice_clone.infrastructure.queue.serial_worker import SerialSynthesisWorker
from voice_clone.infrastructure.storage.local_storage import LocalArtifactStorage
from voice_clone.infrastructure.tts.registry import create_tts_engine


class AppContainer:
    """Composition root holding initialized adapters, repositories, and use cases."""

    def __init__(
        self,
        settings: Settings | None = None,
        tts_engine: TTSEnginePort | None = None,
        asr_engine: ASREnginePort | None = None,
    ) -> None:
        self.settings = settings or Settings()
        db_engine, session_factory = init_db(self.settings.database_url)
        self.engine: Engine = db_engine
        self.session_factory: sessionmaker[Session] = session_factory

        self.storage = LocalArtifactStorage(self.settings.storage_dir)
        self.audio_processor = FFmpegAudioProcessor(
            target_sample_rate=self.settings.target_sample_rate,
            min_reference_sec=self.settings.min_reference_sec,
            max_reference_sec=self.settings.max_reference_sec,
            max_upload_bytes=self.settings.max_upload_bytes,
            ffmpeg_binary=self.settings.ffmpeg_binary,
        )
        self.tts_engine: TTSEnginePort = tts_engine or create_tts_engine(self.settings)
        self.asr_engine: ASREnginePort = asr_engine or create_asr_engine(self.settings)

        self.speaker_repo = SQLAlchemySpeakerRepository(self.session_factory)
        self.job_repo = SQLAlchemyJobRepository(self.session_factory)
        self.event_broker = EventBroker()

        self.execute_job_uc = ExecuteSynthesisJobUseCase(
            speaker_repo=self.speaker_repo,
            job_repo=self.job_repo,
            tts_engine=self.tts_engine,
            audio_processor=self.audio_processor,
            storage=self.storage,
        )
        self.worker = SerialSynthesisWorker(
            job_runner=self.execute_job_uc.execute_async,
            tts_engine=self.tts_engine,
            event_broker=self.event_broker,
            idle_unload_seconds=self.settings.idle_unload_seconds,
        )

        self.create_profile_uc = CreateProfileUseCase(
            audio_processor=self.audio_processor,
            asr_engine=self.asr_engine,
            tts_engine=self.tts_engine,
            speaker_repo=self.speaker_repo,
            storage=self.storage,
        )
        self.list_speakers_uc = ListSpeakersUseCase(self.speaker_repo)
        self.get_speaker_uc = GetSpeakerUseCase(self.speaker_repo)
        self.list_generations_uc = ListSpeakerGenerationsUseCase(
            self.speaker_repo, self.job_repo
        )
        self.delete_speaker_uc = DeleteSpeakerUseCase(self.speaker_repo, self.storage)
        self.enqueue_synthesis_uc = EnqueueSynthesisUseCase(
            speaker_repo=self.speaker_repo,
            job_repo=self.job_repo,
            job_queue=self.worker,
        )
        self.evaluate_wer_uc = EvaluateWERUseCase(
            job_repo=self.job_repo,
            asr_engine=self.asr_engine,
        )
