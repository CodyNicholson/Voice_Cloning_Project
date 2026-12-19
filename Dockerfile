FROM python:3.12-slim

ARG TTS_EXTRAS=server,qwen,asr

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    sox \
    libsox-fmt-all \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN uv pip install --system --no-cache ".[${TTS_EXTRAS}]"

RUN mkdir -p /data/storage /tmp/numba_cache

ENV VOICE_CLONE_STORAGE_DIR=/data/storage \
    VOICE_CLONE_DATABASE_URL=sqlite:////data/voice_clone.db

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=3)"

CMD ["uvicorn", "voice_clone.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
