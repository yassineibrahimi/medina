"""Sentence splitting and chunking of long documents for retrieval and RAG."""

from __future__ import annotations

import re

# Split at line breaks, after sentence-final punctuation (Latin, Arabic ؟ and CJK 。！？)
# followed by whitespace, and directly after CJK punctuation, which needs no space.
_SENTENCE_END_RE = re.compile(r"\s*\n\s*|(?<=[.!?؟])\s+|(?<=[。！？])\s*")


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences. A heuristic, good enough for chunking."""
    return [s.strip() for s in _SENTENCE_END_RE.split(text) if s and s.strip()]


def chunk_text(text: str, max_chars: int = 1000, overlap_sentences: int = 1) -> list[str]:
    """Pack whole sentences into chunks of at most ``max_chars`` characters.

    Consecutive chunks share ``overlap_sentences`` sentences, so a fact that
    straddles a boundary is still retrievable from one chunk. A single sentence
    longer than ``max_chars`` is cut at word boundaries where possible.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")
    pieces: list[str] = []
    for sentence in split_sentences(text):
        pieces.extend(_hard_split(sentence, max_chars))

    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for piece in pieces:
        if current and length + 1 + len(piece) > max_chars:
            chunks.append(" ".join(current))
            # Carry the overlap only if it leaves room for the next piece.
            carry = current[-overlap_sentences:] if overlap_sentences else []
            while carry and sum(len(c) + 1 for c in carry) + len(piece) > max_chars:
                carry = carry[1:]
            current = list(carry)
            length = sum(len(c) for c in current) + max(len(current) - 1, 0)
        current.append(piece)
        length += len(piece) + (1 if len(current) > 1 else 0)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]
    out: list[str] = []
    rest = sentence
    while len(rest) > max_chars:
        cut = rest.rfind(" ", 0, max_chars + 1)
        if cut <= 0:  # no space (e.g. Chinese): cut at the limit
            cut = max_chars
        out.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        out.append(rest)
    return out
