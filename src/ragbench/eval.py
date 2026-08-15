"""Eval harness: run a labelled query set against each retriever, score it."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from ragbench.embed import DEFAULT_MODEL
from ragbench.metrics import mean_reciprocal_rank, precision_at_k, recall_at_k, reciprocal_rank
from ragbench.retrieve import DenseRetriever, HybridRetriever, Retriever, SparseRetriever
from ragbench.sparse import BM25Index
from ragbench.storage import Index


@dataclass
class LabelledQuery:
    query_id: str
    query_text: str
    relevant_chunk_ids: set[int]


@dataclass
class PerQueryResult:
    query_id: str
    query_text: str
    retrieved: list[int]
    relevant: list[int]
    recall_at_k: dict[int, float | None]
    precision_at_k: dict[int, float | None]
    reciprocal_rank: float
    latency_ms: float
    excluded: bool = False


@dataclass
class RetrieverEvalResult:
    retriever_name: str
    ks: list[int]
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    mrr: float
    p50_latency_ms: float
    p95_latency_ms: float
    n_queries: int
    n_excluded: int
    per_query: list[PerQueryResult] = field(default_factory=list)

    def to_dict(self, include_per_query: bool = True) -> dict:
        d = {
            "retriever": self.retriever_name,
            "n_queries": self.n_queries,
            "n_excluded": self.n_excluded,
            "mrr": self.mrr,
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "recall_at_k": {str(k): v for k, v in self.recall_at_k.items()},
            "precision_at_k": {str(k): v for k, v in self.precision_at_k.items()},
        }
        if include_per_query:
            d["per_query"] = [
                {
                    "query_id": q.query_id,
                    "query_text": q.query_text,
                    "retrieved": q.retrieved,
                    "relevant": q.relevant,
                    "recall_at_k": {str(k): v for k, v in q.recall_at_k.items()},
                    "precision_at_k": {str(k): v for k, v in q.precision_at_k.items()},
                    "reciprocal_rank": q.reciprocal_rank,
                    "latency_ms": q.latency_ms,
                    "excluded": q.excluded,
                }
                for q in self.per_query
            ]
        return d


@dataclass
class EvalResult:
    corpus_chunk_count: int
    query_count: int
    model_name: str
    results: dict[str, RetrieverEvalResult]

    def to_dict(self, include_per_query: bool = True) -> dict:
        return {
            "corpus_chunk_count": self.corpus_chunk_count,
            "query_count": self.query_count,
            "model_name": self.model_name,
            "retrievers": {name: r.to_dict(include_per_query) for name, r in self.results.items()},
        }


def load_queries(path: str | Path) -> list[LabelledQuery]:
    queries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            queries.append(
                LabelledQuery(
                    query_id=str(data["query_id"]),
                    query_text=data["query_text"],
                    relevant_chunk_ids=set(data.get("relevant_chunk_ids", [])),
                )
            )
    return queries


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(pct / 100 * (len(s) - 1))))
    return s[idx]


def _eval_retriever(
    name: str,
    retriever: Retriever,
    queries: list[LabelledQuery],
    ks: list[int],
    rerank_fn,
    chunk_text_by_id: dict[int, str],
) -> RetrieverEvalResult:
    max_k = max(ks)
    per_query: list[PerQueryResult] = []
    n_excluded = 0

    for q in queries:
        start = time.perf_counter()
        hits = retriever.search(q.query_text, top_k=max_k if rerank_fn is None else max(max_k, 20))
        if rerank_fn is not None:
            hits = rerank_fn(q.query_text, hits, chunk_text_by_id, max_k)
        elapsed_ms = (time.perf_counter() - start) * 1000

        retrieved_ids = [chunk_id for chunk_id, _score in hits[:max_k]]
        excluded = len(q.relevant_chunk_ids) == 0
        if excluded:
            n_excluded += 1

        per_query.append(
            PerQueryResult(
                query_id=q.query_id,
                query_text=q.query_text,
                retrieved=retrieved_ids,
                relevant=sorted(q.relevant_chunk_ids),
                recall_at_k={k: recall_at_k(retrieved_ids, q.relevant_chunk_ids, k) for k in ks},
                precision_at_k={k: precision_at_k(retrieved_ids, q.relevant_chunk_ids, k) for k in ks},
                reciprocal_rank=reciprocal_rank(retrieved_ids, q.relevant_chunk_ids),
                latency_ms=elapsed_ms,
                excluded=excluded,
            )
        )

    scored = [pq for pq in per_query if not pq.excluded]
    recall_avg = {
        k: (sum(pq.recall_at_k[k] for pq in scored) / len(scored)) if scored else 0.0 for k in ks
    }
    precision_avg = {
        k: (sum(pq.precision_at_k[k] for pq in scored) / len(scored)) if scored else 0.0 for k in ks
    }
    mrr = mean_reciprocal_rank([pq.reciprocal_rank for pq in scored])
    latencies = [pq.latency_ms for pq in per_query]

    return RetrieverEvalResult(
        retriever_name=name,
        ks=ks,
        recall_at_k=recall_avg,
        precision_at_k=precision_avg,
        mrr=mrr,
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        n_queries=len(queries),
        n_excluded=n_excluded,
        per_query=per_query,
    )


def evaluate(
    index: Index,
    queries_path: str | Path,
    ks: list[int] | None = None,
    rerank: bool = False,
) -> EvalResult:
    """Run dense/sparse/hybrid (and optionally reranked) retrievers over a labelled query set."""
    ks = ks or [5, 10]
    meta = index.read_meta()
    queries = load_queries(queries_path)

    with index.connect() as conn:
        corpus_chunk_count = index.chunk_count(conn)
        rows = index.all_chunks(conn)
    chunk_text_by_id = {row["id"]: row["text"] for row in rows}

    dense = DenseRetriever(index, model_name=meta.model_name)
    bm25 = BM25Index.load(index.index_dir / "bm25.pkl")
    sparse = SparseRetriever(bm25)
    hybrid = HybridRetriever(dense, sparse)

    retrievers: dict[str, Retriever] = {"dense": dense, "sparse": sparse, "hybrid": hybrid}
    results: dict[str, RetrieverEvalResult] = {}
    for name, retriever in retrievers.items():
        results[name] = _eval_retriever(name, retriever, queries, ks, None, chunk_text_by_id)

    if rerank:
        from ragbench.rerank import rerank_hits

        results["hybrid+rerank"] = _eval_retriever(
            "hybrid+rerank", hybrid, queries, ks, rerank_hits, chunk_text_by_id
        )

    return EvalResult(
        corpus_chunk_count=corpus_chunk_count,
        query_count=len(queries),
        model_name=meta.model_name,
        results=results,
    )
