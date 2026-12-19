"""Tests for text normalization, sentence-boundary chunking, crossfading, and WER."""

from __future__ import annotations

import numpy as np
import pytest

from voice_clone.domain.audio_stitching import compute_wer, stitch_chunks
from voice_clone.domain.text_processing import chunk_text, normalize_text


def test_normalize_text_expands_abbreviations_and_symbols() -> None:
    raw = "Dr. Smith & Prof. Lee improved accuracy by 12.5% for $50, etc."
    norm = normalize_text(raw)
    assert "Doctor Smith" in norm
    assert "Professor Lee" in norm
    assert "12.5 percent" in norm
    assert "50 dollars" in norm
    assert "et cetera" in norm


def test_chunk_text_respects_sentence_boundaries_and_bounds() -> None:
    sentences = [f"Sentence number {i} demonstrates clean sentence splitting." for i in range(12)]
    text = " ".join(sentences)
    chunks = chunk_text(text, max_chars=180, min_chars=80)
    assert len(chunks) >= 3
    assert all(len(c) <= 180 for c in chunks)
    # Reconstructed text preserves every word
    assert " ".join(chunks).split() == normalize_text(text).split()


def test_chunk_text_splits_oversized_single_sentence() -> None:
    long_sentence = (
        "This single sentence has many clauses, separated by commas, "
        "which should cleanly split into multiple bounded chunks, "
        "even when there is no period anywhere inside the paragraph."
    )
    chunks = chunk_text(long_sentence, max_chars=100, min_chars=40)
    assert len(chunks) >= 2
    assert all(len(c) <= 100 for c in chunks)


def test_chunk_text_rejects_invalid_max_chars() -> None:
    with pytest.raises(ValueError):
        chunk_text("Hello world.", max_chars=50)


@pytest.mark.parametrize("crossfade_ms", [0, 50, 200])
def test_stitch_chunks_crossfade_and_peak_limit(crossfade_ms: int) -> None:
    sr = 24000
    c1 = np.full(24000, 0.8, dtype=np.float32)
    c2 = np.full(24000, 0.8, dtype=np.float32)
    stitched = stitch_chunks([c1, c2], sample_rate=sr, crossfade_ms=crossfade_ms)

    expected_overlap = int(round((crossfade_ms / 1000.0) * sr))
    assert stitched.shape[0] == len(c1) + len(c2) - expected_overlap
    assert float(np.max(np.abs(stitched))) <= 0.991


def test_stitch_chunks_rejects_out_of_range_crossfade() -> None:
    with pytest.raises(ValueError):
        stitch_chunks([np.ones(100, dtype=np.float32)], sample_rate=24000, crossfade_ms=250)


def test_compute_wer_exact_and_partial() -> None:
    assert compute_wer("Hello, Dr. Smith!", "hello dr smith") == 0.0
    wer = compute_wer("the quick brown fox", "the fast brown")
    assert wer == pytest.approx(0.5, abs=1e-4)
