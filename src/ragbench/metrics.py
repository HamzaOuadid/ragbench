"""Retrieval quality metrics: recall@k, precision@k, MRR.

Kept dependency-free and pure-function so they're trivially unit-testable
against hand-computed fixtures.
"""

from __future__ import annotations


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float | None:
    """Fraction of relevant chunks found in the top k retrieved.

    Returns None (undefined) when `relevant` is empty, rather than dividing
    by zero — callers must decide whether to exclude such queries.
    """
    if not relevant:
        return None
    top_k = set(retrieved[:k])
    return len(top_k & relevant) / len(relevant)


def precision_at_k(retrieved: list[int], relevant: set[int], k: int) -> float | None:
    """Fraction of the top k retrieved that are relevant.

    Returns None when k <= 0 (nothing was retrieved to score); a query with
    an empty `relevant` set is not itself a precision error (precision = 0
    is a well-defined "found nothing relevant" outcome), unlike recall.
    """
    if k <= 0:
        return None
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    return len(set(top_k) & relevant) / len(top_k)


def reciprocal_rank(retrieved: list[int], relevant: set[int]) -> float:
    """1 / rank of the first relevant hit, 0.0 if none found (or none relevant)."""
    if not relevant:
        return 0.0
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(per_query_rr: list[float]) -> float:
    if not per_query_rr:
        return 0.0
    return sum(per_query_rr) / len(per_query_rr)
