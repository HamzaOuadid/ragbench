"""Whitespace-token chunker with configurable size/overlap.

Deliberately dependency-free (no tokenizer model download needed just to
split text): "tokens" here means whitespace-delimited words, which is a
reasonable proxy for chunk-sizing purposes and keeps ingest fast.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    token_count: int
    position: int


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[Chunk]:
    """Split `text` into overlapping chunks of `chunk_size` whitespace tokens.

    - Empty or whitespace-only text yields zero chunks (no crash).
    - A document smaller than one chunk yields exactly one chunk.
    - `overlap` must be strictly less than `chunk_size`, or every window
      would be a no-op step; we clamp it defensively.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(overlap, chunk_size - 1))

    tokens = text.split()
    if not tokens:
        return []

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    position = 0
    start = 0
    n = len(tokens)
    while start < n:
        window = tokens[start : start + chunk_size]
        chunks.append(
            Chunk(text=" ".join(window), token_count=len(window), position=position)
        )
        position += 1
        if start + chunk_size >= n:
            break
        start += step

    return chunks
