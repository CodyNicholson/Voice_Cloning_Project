"""Audio chunk crossfading, peak limiting, and round-trip WER scoring."""

from __future__ import annotations

import re

import numpy as np
import numpy.typing as npt

_PUNCT_RE = re.compile(r"[^\w\s']")


def stitch_chunks(
    chunks: list[npt.NDArray[np.float32]],
    sample_rate: int,
    crossfade_ms: int = 50,
) -> npt.NDArray[np.float32]:
    """Concatenate waveform chunks with equal-power crossfade and peak limiting."""
    if crossfade_ms < 0 or crossfade_ms > 200:
        raise ValueError("crossfade_ms must be between 0 and 200")
    if not chunks:
        return np.zeros(0, dtype=np.float32)

    cleaned = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks if c.size > 0]
    if not cleaned:
        return np.zeros(0, dtype=np.float32)

    target_fade_samples = int(round((crossfade_ms / 1000.0) * sample_rate))
    output = cleaned[0].copy()

    for nxt in cleaned[1:]:
        if target_fade_samples <= 0:
            output = np.concatenate([output, nxt])
            continue

        fade = min(target_fade_samples, len(output) // 2, len(nxt) // 2)
        if fade <= 0:
            output = np.concatenate([output, nxt])
            continue

        theta = np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32)
        fade_out = np.cos(theta)
        fade_in = np.sin(theta)

        blended = output[-fade:] * fade_out + nxt[:fade] * fade_in
        output = np.concatenate([output[:-fade], blended, nxt[fade:]])

    peak = float(np.max(np.abs(output))) if output.size else 0.0
    if peak > 0.99:
        output = (output * (0.99 / peak)).astype(np.float32)

    return output.astype(np.float32)


def _tokenize_words(text: str) -> list[str]:
    stripped = _PUNCT_RE.sub(" ", text.lower())
    return [w for w in stripped.split() if w]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) via word-level Levenshtein distance."""
    ref_words = _tokenize_words(reference)
    hyp_words = _tokenize_words(hypothesis)

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    rows = len(ref_words) + 1
    cols = len(hyp_words) + 1
    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return round(dp[-1][-1] / len(ref_words), 4)
