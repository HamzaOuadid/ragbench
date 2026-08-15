"""Retriever implementations behind a common interface, plus RRF fusion."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ragbench.embed import embed_texts
from ragbench.sparse import BM25Index
from ragbench.storage import Index


class Retriever(Protocol):
    name: str

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return up to top_k (chunk_id, score) pairs, highest score first."""
        ...


class DenseRetriever:
    name = "dense"

    def __init__(self, index: Index, model_name: str):
        self.index = index
        self.model_name = model_name
        with index.connect() as conn:
            self.chunk_ids, self.matrix = index.all_embeddings(conn)
        if self.matrix.size:
            norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._normed = self.matrix / norms
        else:
            self._normed = self.matrix

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self.chunk_ids:
            return []
        q = embed_texts([query], model_name=self.model_name)[0]
        qn = q / (np.linalg.norm(q) or 1.0)
        scores = self._normed @ qn
        order = np.argsort(-scores)[:top_k]
        return [(self.chunk_ids[i], float(scores[i])) for i in order]


class SparseRetriever:
    name = "sparse"

    def __init__(self, bm25_index: BM25Index):
        self.bm25_index = bm25_index

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        return self.bm25_index.search(query, top_k)


class HybridRetriever:
    """Reciprocal Rank Fusion of a dense and a sparse retriever's rankings."""

    name = "hybrid"

    def __init__(self, dense: DenseRetriever, sparse: SparseRetriever, rrf_k: int = 60):
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        # Over-fetch from each retriever so fusion has enough candidates to
        # re-rank, then truncate to top_k at the end.
        fetch_k = max(top_k * 4, 50)
        dense_hits = self.dense.search(query, fetch_k)
        sparse_hits = self.sparse.search(query, fetch_k)
        return reciprocal_rank_fusion([dense_hits, sparse_hits], k=self.rrf_k, top_k=top_k)


def reciprocal_rank_fusion(
    rankings: list[list[tuple[int, float]]], k: int = 60, top_k: int | None = None
) -> list[tuple[int, float]]:
    """Fuse multiple (chunk_id, score) rankings via Reciprocal Rank Fusion.

    RRF score for a document = sum over rankings of 1 / (k + rank), where
    rank is 1-indexed position in that ranking. Documents absent from a
    ranking simply don't contribute a term for it. Deterministic tie-break:
    stable sort by chunk_id ascending after score.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (chunk_id, _score) in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)

    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    if top_k is not None:
        ordered = ordered[:top_k]
    return ordered
