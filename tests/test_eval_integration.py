"""Integration test: full ingest -> eval round trip on a small synthetic fixture."""

import json
from pathlib import Path

from ragbench.eval import evaluate
from ragbench.ingest import ingest


def _build_fixture_index(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    # Five short, topically distinct docs so "correct" retrieval is unambiguous.
    docs = {
        "cats.txt": "Cats are small domesticated carnivorous mammals that purr and chase mice.",
        "postgres.txt": "PostgreSQL is an open source object-relational database system with pgvector.",
        "rockets.txt": "Rockets use combustion to generate thrust and escape Earth's gravity.",
        "bread.txt": "Sourdough bread is made by fermenting dough using naturally occurring yeast.",
        "chess.txt": "Chess is a two-player strategy board game played on an eight by eight grid.",
    }
    for name, text in docs.items():
        (docs_dir / name).write_text(text, encoding="utf-8")

    index = ingest(docs_dir, tmp_path / "index", chunk_size=50, overlap=0)

    with index.connect() as conn:
        rows = index.all_chunks(conn)
    chunk_id_by_doc_keyword = {}
    for row in rows:
        for keyword in ["cats", "postgres", "rockets", "bread", "chess"]:
            if keyword in row["text"].lower() or keyword[:-1] in row["text"].lower():
                chunk_id_by_doc_keyword.setdefault(keyword, row["id"])
    return index, chunk_id_by_doc_keyword


def test_eval_end_to_end_recall_and_mrr(tmp_path: Path):
    index, ids = _build_fixture_index(tmp_path)
    assert set(ids) == {"cats", "postgres", "rockets", "bread", "chess"}

    queries_path = tmp_path / "queries.jsonl"
    with open(queries_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "query_id": "q1",
            "query_text": "small domesticated pet that purrs",
            "relevant_chunk_ids": [ids["cats"]],
        }) + "\n")
        f.write(json.dumps({
            "query_id": "q2",
            "query_text": "open source relational database",
            "relevant_chunk_ids": [ids["postgres"]],
        }) + "\n")

    result = evaluate(index, queries_path, ks=[1, 5])

    assert result.query_count == 2
    assert result.corpus_chunk_count == 5
    assert set(result.results.keys()) == {"dense", "sparse", "hybrid"}

    for name, r in result.results.items():
        assert r.recall_at_k[5] >= 0.5, f"{name} recall@5 unexpectedly low: {r.recall_at_k}"
        assert 0.0 <= r.mrr <= 1.0
        assert r.p50_latency_ms >= 0.0
        assert r.n_excluded == 0


def test_eval_query_with_zero_relevant_chunks_is_excluded_not_crashed(tmp_path: Path):
    index, ids = _build_fixture_index(tmp_path)
    queries_path = tmp_path / "queries.jsonl"
    with open(queries_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"query_id": "q1", "query_text": "irrelevant", "relevant_chunk_ids": []}) + "\n")

    result = evaluate(index, queries_path, ks=[5])
    r = result.results["dense"]
    assert r.n_excluded == 1
    assert r.recall_at_k[5] == 0.0  # no scored queries -> defined as 0, not NaN/crash


def test_eval_with_rerank_adds_hybrid_rerank_retriever(tmp_path: Path):
    index, ids = _build_fixture_index(tmp_path)
    queries_path = tmp_path / "queries.jsonl"
    with open(queries_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "query_id": "q1", "query_text": "fermented sourdough yeast", "relevant_chunk_ids": [ids["bread"]],
        }) + "\n")

    result = evaluate(index, queries_path, ks=[5], rerank=True)
    assert "hybrid+rerank" in result.results
    assert result.results["hybrid+rerank"].n_queries == 1


def test_to_dict_includes_methodology_not_just_aggregates(tmp_path: Path):
    index, ids = _build_fixture_index(tmp_path)
    queries_path = tmp_path / "queries.jsonl"
    with open(queries_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "query_id": "q1", "query_text": "chess strategy game", "relevant_chunk_ids": [ids["chess"]],
        }) + "\n")

    result = evaluate(index, queries_path, ks=[5])
    d = result.to_dict(include_per_query=True)
    assert d["corpus_chunk_count"] == 5
    assert d["query_count"] == 1
    assert d["model_name"]
    assert "per_query" in d["retrievers"]["dense"]
    assert d["retrievers"]["dense"]["per_query"][0]["query_text"] == "chess strategy game"
