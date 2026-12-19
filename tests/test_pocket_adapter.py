"""Unit tests for PocketTTSEngine .safetensors export, fallback, and gated-repo checks."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from voice_clone.domain.errors import EngineError
from voice_clone.domain.models import SynthesisOptions
from voice_clone.infrastructure.tts.pocket_tts_adapter import PocketTTSEngine


class _FakePocketModel:
    sample_rate = 24000

    def __init__(self, has_voice_cloning: bool = True) -> None:
        self.has_voice_cloning = has_voice_cloning
        self.prompt_calls: list[str] = []

    def get_state_for_audio_prompt(self, path: str) -> dict[str, Any]:
        self.prompt_calls.append(path)
        if path.endswith("bad.safetensors"):
            raise ValueError("incompatible safetensors")
        return {"kv": np.ones(4, dtype=np.float32)}

    def generate_audio(self, state: dict[str, Any], text: str) -> np.ndarray:
        del state, text
        return np.linspace(-0.2, 0.2, 2400, dtype=np.float32)


def _install_fake_pocket_module(
    monkeypatch: pytest.MonkeyPatch,
    model: _FakePocketModel,
    exported: list[tuple[Any, str]],
) -> None:
    fake_mod = ModuleType("pocket_tts")

    class _TTSModel:
        @staticmethod
        def load_model() -> _FakePocketModel:
            return model

    def _export_model_state(state: Any, out_path: str) -> None:
        exported.append((state, out_path))
        Path(out_path).write_bytes(b"fake-safetensors")

    fake_mod.TTSModel = _TTSModel  # type: ignore[attr-defined]
    fake_mod.export_model_state = _export_model_state  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pocket_tts", fake_mod)


def test_pocket_extract_and_synthesize_with_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    exported: list[tuple[Any, str]] = []
    model = _FakePocketModel(has_voice_cloning=True)
    _install_fake_pocket_module(monkeypatch, model, exported)

    engine = PocketTTSEngine()
    ref_wav = tmp_path / "reference.wav"
    ref_wav.write_bytes(b"RIFF")
    emb_path = tmp_path / "embedding.safetensors"

    artifact = engine.extract_speaker_state(ref_wav, "hello", emb_path)
    assert artifact.path == emb_path
    assert emb_path.exists()
    assert len(exported) == 1

    # Normal synthesis loads cached .safetensors directly
    res = engine.synthesize_chunk(
        text="Does this work?",
        embedding_path=emb_path,
        reference_wav=ref_wav,
        reference_transcript="hello",
        language="en",
        options=SynthesisOptions(),
    )
    assert res.sample_rate == 24000
    assert res.audio.shape == (2400,)
    assert str(emb_path) in model.prompt_calls

    # Incompatible embedding triggers automatic re-extraction from reference WAV
    bad_emb = tmp_path / "bad.safetensors"
    bad_emb.write_bytes(b"old-synthetic")
    res2 = engine.synthesize_chunk(
        text="Migrated voice.",
        embedding_path=bad_emb,
        reference_wav=ref_wav,
        reference_transcript="hello",
        language="en",
        options=SynthesisOptions(),
    )
    assert res2.audio.shape == (2400,)
    assert len(exported) == 2


def test_pocket_raises_clear_error_when_gated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = _FakePocketModel(has_voice_cloning=False)
    _install_fake_pocket_module(monkeypatch, model, [])

    engine = PocketTTSEngine()
    with pytest.raises(EngineError, match="huggingface.co/kyutai/pocket-tts"):
        engine.extract_speaker_state(
            tmp_path / "ref.wav",
            "hello",
            tmp_path / "emb.safetensors",
        )
