---
name: voice-pipeline
description: Zero-shot two-stage voice cloning pipeline rules, FFmpeg preprocessing flags, TTSEnginePort contract, WER testing commands, and FastMCP setup.
---

# Voice Cloning Pipeline Skill

## Architecture Overview
This repository implements a **hexagonal (ports-and-adapters)** two-stage asynchronous voice cloning backend:
- **Stage 1 (`POST /v1/speakers`)**: Consent check -> FFmpeg + librosa clean mono 16-bit WAV -> local Whisper ASR transcript -> `.safetensors` speaker state extraction -> DB + isolated per-user disk storage.
- **Stage 2 (`POST /v1/speakers/{id}/synthesize`)**: Abbreviation expansion + sentence-boundary chunking (`100-5000` chars) -> single-concurrency serial worker queue (`SerialSynthesisWorker`) -> `TTSEnginePort` chunk synthesis -> equal-power crossfade stitching (`0-200 ms`) -> WAV/MP3 encoding -> lineage record & SSE progress stream.

## FFmpeg Audio Rules (CWE-88 Safe)
- **Never** use `shell=True` or string interpolation when invoking `ffmpeg`. Always pass explicit argument arrays to `subprocess.run`.
- Reference preprocessing chain (`FFmpegAudioProcessor.preprocess_reference`):
  ```text
  -vn -af "highpass=f=70,lowpass=f=11000,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11" -ac 1 -ar 24000 -c:a pcm_s16le
  ```
- Silence trimming uses `librosa.effects.trim(audio, top_db=30)` and enforces `min_reference_sec` (default 3.0s).

## `TTSEnginePort` Adapter Contract
All adapters under `src/voice_clone/infrastructure/tts/` implement `TTSEnginePort`:
- `extract_speaker_state(reference_wav, transcript, output_embedding_path, language)` -> writes `.safetensors` and returns `EmbeddingArtifact`.
- `synthesize_chunk(text, embedding_path, reference_wav, reference_transcript, language, options)` -> returns `SynthesisChunkResult` with mono `float32` waveform, `sample_rate`, `watermarked`, and `inference_sec`.
- Available engine values for `VOICE_CLONE_TTS_ENGINE`: `synthetic`, `qwen3_mlx`, `qwen3_pytorch`, `pocket_tts`, `chatterbox`.

## Quality & Security Verification
```bash
uv run pytest -v
uv run ruff check src tests
uv run bandit -r src
uv run pyright src
```

## Round-Trip Intelligibility (WER) Check
```bash
uv run voice-clone enroll sample.wav --name "Speaker" --consent
uv run voice-clone synthesize spk_... --text "Testing voice intelligibility." --out out.wav --eval-wer
```

## Local FastMCP Server
```bash
uv run voice-clone mcp
```
