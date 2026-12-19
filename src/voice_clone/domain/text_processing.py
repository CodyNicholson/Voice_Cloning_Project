"""Text normalization and sentence-boundary chunking for unbounded synthesis."""

from __future__ import annotations

import re

_ABBREVIATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bDr\.", re.IGNORECASE), "Doctor"),
    (re.compile(r"\bMr\.", re.IGNORECASE), "Mister"),
    (re.compile(r"\bMrs\.", re.IGNORECASE), "Missus"),
    (re.compile(r"\bMs\.", re.IGNORECASE), "Ms"),
    (re.compile(r"\bProf\.", re.IGNORECASE), "Professor"),
    (re.compile(r"\bSr\.", re.IGNORECASE), "Senior"),
    (re.compile(r"\bJr\.", re.IGNORECASE), "Junior"),
    (re.compile(r"\bSt\.", re.IGNORECASE), "Saint"),
    (re.compile(r"\bvs\.", re.IGNORECASE), "versus"),
    (re.compile(r"\betc\.", re.IGNORECASE), "et cetera"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
)

_DOLLAR_RE = re.compile(r"\$(\d+(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")


def normalize_text(text: str) -> str:
    """Expand common abbreviations, symbols, and unicode punctuation cleanly."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": ", ",
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)

    for pattern, expansion in _ABBREVIATIONS:
        cleaned = pattern.sub(expansion, cleaned)

    cleaned = _DOLLAR_RE.sub(r"\1 dollars", cleaned)
    cleaned = _PERCENT_RE.sub(r"\1 percent", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n", cleaned)
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in cleaned.splitlines()]
    return "\n".join(line for line in lines if line)


def _split_oversized_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split a single sentence exceeding max_chars at clause then word boundaries."""
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    parts: list[str] = []
    current = ""

    for clause in clauses:
        if len(clause) > max_chars:
            if current:
                parts.append(current)
                current = ""
            words = clause.split()
            word_buf = ""
            for word in words:
                if len(word) > max_chars:
                    if word_buf:
                        parts.append(word_buf)
                        word_buf = ""
                    for idx in range(0, len(word), max_chars):
                        parts.append(word[idx : idx + max_chars])
                elif not word_buf:
                    word_buf = word
                elif len(word_buf) + 1 + len(word) <= max_chars:
                    word_buf = f"{word_buf} {word}"
                else:
                    parts.append(word_buf)
                    word_buf = word
            if word_buf:
                current = word_buf
        elif not current:
            current = clause
        elif len(current) + 1 + len(clause) <= max_chars:
            current = f"{current} {clause}"
        else:
            parts.append(current)
            current = clause

    if current:
        parts.append(current)
    return parts


def chunk_text(text: str, max_chars: int = 400, min_chars: int = 100) -> list[str]:
    """Split normalized text at sentence boundaries into balanced chunks."""
    if max_chars < 100 or max_chars > 5000:
        raise ValueError("max_chars must be between 100 and 5000")

    normalized = normalize_text(text)
    if not normalized:
        return []

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized) if s.strip()]
    sentences: list[str] = []
    for sentence in raw_sentences:
        if len(sentence) <= max_chars:
            sentences.append(sentence)
        else:
            sentences.extend(_split_oversized_sentence(sentence, max_chars))

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= max_chars:
            current = f"{current} {sentence}"
        else:
            chunks.append(current)
            current = sentence

    if current:
        if (
            chunks
            and len(current) < min_chars
            and len(chunks[-1]) + 1 + len(current) <= max_chars
        ):
            chunks[-1] = f"{chunks[-1]} {current}"
        else:
            chunks.append(current)

    return chunks
