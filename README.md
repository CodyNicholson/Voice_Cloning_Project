# Two-Stage Zero-Shot Voice Cloning System ($0 Local Stack)

A **two-stage asynchronous zero-shot voice cloning backend, CLI, FastMCP server, and React studio UI** built with a clean **hexagonal (ports-and-adapters)** Python architecture.

## Highlights

- **Two-stage separation:**
  1. **Speaker Enrollment (`POST /v1/speakers`):** Validates explicit consent (`consent_granted=true`), preprocesses reference audio via FFmpeg + `librosa` (mono 16-bit PCM WAV, bandpass + `afftdn` + `loudnorm`, silence trim, SNR/RMS metrics), transcribes with local ASR (`mlx-whisper` / `faster-whisper` / offline fallback), and saves a reusable `.safetensors` speaker state.
  2. **Speech Synthesis (`POST /v1/speakers/{id}/synthesize`):** Expands abbreviations, splits long inputs at sentence boundaries (`100–5000` chars), executes jobs strictly serially (`SerialSynthesisWorker` with `asyncio.Lock`) to prevent GPU/unified-memory contention, streams progress over Server-Sent Events (`/v1/jobs/{id}/events`), crossfades chunk boundaries (`0–200 ms`), encodes WAV/MP3, and records full generation version lineage.
- **Swappable TTS Engine Port (`TTSEnginePort`):**
  - `synthetic` — Zero-download deterministic formant/MFCC spectral-cloning engine using `safetensors.numpy` (great for offline dev & CI).
  - `qwen3_mlx` — Apple Silicon Metal acceleration via `mlx-audio` (`Qwen3-TTS`).
  - `qwen3_pytorch` — CUDA / MPS / CPU via `qwen-tts` (`create_voice_clone_prompt` + `generate_voice_clone`).
  - `pocket_tts` — CPU-only `pocket-tts` exporting `.safetensors` speaker states.
  - `chatterbox` — MIT-licensed `chatterbox-tts` with built-in audio watermarking.
- **Zero-Cost Default Stack:** SQLite (WAL mode) + local disk isolation + `asyncio.Queue` by default, with optional `docker-compose.yml` for PostgreSQL + Valkey + Taskiq.

## Quickstart

### 1. Install Dependencies

```bash
uv sync --extra dev
```

Optional model extras (choose based on hardware):

```bash
# Apple Silicon (Qwen3-TTS + Whisper via MLX)
uv sync --extra mlx

# CUDA / CPU PyTorch engines
uv sync --extra qwen --extra asr
# or: uv sync --extra pocket --extra asr
# or: uv sync --extra chatterbox --extra asr
```

### 2. CLI Prototype (Phase 1)

```bash
# Enroll a speaker from a WAV/MP3/M4A clip
uv run voice-clone enroll path/to/sample.wav --name "Narrator" --consent

# Synthesize speech & optionally run round-trip WER evaluation
uv run voice-clone synthesize spk_... --text "Dr. Smith tested 100% of the pipeline." --out out.wav --eval-wer
```

### 3. Run the REST API & React Studio UI

```bash
# Terminal 1: FastAPI backend (port 8000)
uv run voice-clone serve --host 127.0.0.1 --port 8000

# Terminal 2: React + Vite frontend (port 5173)
cd frontend && npm install && npm run dev
```

Switch engines via `VOICE_CLONE_TTS_ENGINE`:

```bash
VOICE_CLONE_TTS_ENGINE=qwen3_mlx uv run voice-clone serve
```

### 4. FastMCP Server (Local AI Assistants)

```bash
uv run voice-clone mcp
```

Exposes `create_voice_profile`, `list_voice_profiles`, `delete_voice_profile`, `generate_speech`, `get_synthesis_job`, `list_speaker_generations`, `evaluate_generation_wer`, and `get_engine_status`.

### 5. Docker Compose (Full Stack: Studio UI + API + PostgreSQL + Valkey)

```bash
docker compose up -d --build
```

- **Studio UI:** `http://localhost:3001` (Nginx serves the React build and proxies `/v1/*` including SSE streams to `api:8000`)
- **OpenAPI / REST API:** `http://localhost:8000/docs`
- **Default Docker TTS + ASR:** `qwen3_pytorch` (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, Apache 2.0, ungated — **no Hugging Face account or token required**) + `faster-whisper` (`server,qwen,asr`)
- **Configurable host ports:** `FRONTEND_PORT` (default `3001`), `API_PORT` (default `8000`), `POSTGRES_PORT` (default `5436`), `VALKEY_PORT` (default `6379`)
- **Override TTS extras at build time** (e.g., MIT-licensed Chatterbox with built-in watermarking):
  ```bash
  TTS_EXTRAS=server,chatterbox,asr VOICE_CLONE_TTS_ENGINE=chatterbox docker compose up -d --build
  ```
- **Stop stack:**
  ```bash
  docker compose down
  ```

On **Apple Silicon**, keep Postgres and Valkey in Docker (`docker compose up -d postgres valkey`) and run `voice-clone serve` natively on macOS so `mlx-audio` can access Apple Metal GPU.

## Verification

```bash
uv run pytest -v
uv run ruff check src tests
uv run bandit -r src
uv run pyright src
```
