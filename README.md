# ragbench

Benchmark dense-only vs. hybrid (BM25 + dense, RRF-fused) vs. reranked retrieval on any document set. Reports recall@k, precision@k, MRR, and p50/p95 latency, with a CI gate that fails the build on regression.

> Retrieval quality is usually asserted, not measured. `ragbench` is the reusable answer to "is hybrid search actually better than vector-only for my corpus?"

## Status

Work in progress — see commit history for the currently implemented pieces. This README is filled in incrementally as each user story lands.

## Install

```bash
pip install -e .
```

Requires Python 3.10+.

## Usage

### Ingest a corpus

```bash
ragbench ingest ./docs --out ./index
```

Walks `./docs` for `.pdf`/`.md`/`.txt` files, chunks them (configurable `--chunk-size`/`--overlap`), embeds each chunk with a sentence-transformers model (`--model`, default `all-MiniLM-L6-v2`), and writes:

- `index/index.db` — SQLite: documents, chunks, dense embeddings
- `index/bm25.pkl` — persisted BM25 sparse index
- `index/meta.json` — model name and chunking config used, so `eval` can reproduce the same embedding space

Empty files and unsupported extensions are skipped, not treated as errors. Corrupt PDFs are skipped with a warning rather than aborting the whole run.

### Evaluate retrieval quality

```bash
ragbench eval ./index --queries queries.jsonl --k 5,10
```

`queries.jsonl` is line-delimited `{query_id, query_text, relevant_chunk_ids: [...]}` (chunk IDs come from `index/index.db`, assigned in deterministic ingestion order). Prints a comparison table across dense/sparse/hybrid retrievers: recall@k, precision@k, MRR, p50/p95 latency. Pass `--out result.json` to also write the full per-query breakdown (not just aggregates) for CI/audit consumption.

A query with an empty `relevant_chunk_ids` is excluded from recall/MRR averages (undefined, not divide-by-zero) and counted in `n_excluded` rather than silently skewing the numbers.

Pass `--rerank` to add a `hybrid+rerank` row: a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) rescoring the hybrid retriever's top candidates. If the reranker model can't be loaded (offline, download fails), it degrades gracefully — a warning is printed once and the unreranked hybrid order is used instead of crashing the run.

### CI regression gate

```bash
ragbench eval ./index --queries queries.jsonl --out result.json \
  --baseline baseline.json --fail-below -2pt
```

Compares `hybrid`'s `recall_at_5` (configurable via `--gate-retriever`/`--gate-metric`) against a committed baseline JSON (the `--out` of a previous run). Exits `1` if it dropped by more than the threshold (`-2pt` = 2 percentage points), so a CI job can gate a PR on retrieval-quality regression instead of eyeballing numbers. `--baseline` requires `--fail-below`.

## Architecture

- `loaders.py` — pdf/md/txt loader behind a pluggable interface (`register_loader`)
- `chunker.py` — whitespace-token chunker, configurable size/overlap
- `embed.py` — sentence-transformers wrapper with a process-local model cache
- `sparse.py` — BM25 index build/search/persist (`rank_bm25`)
- `storage.py` — SQLite schema for documents/chunks/embeddings/eval_runs
- `retrieve.py` — `DenseRetriever`, `SparseRetriever`, `HybridRetriever` (RRF fusion) behind one interface
- `metrics.py` — recall@k / precision@k / MRR, pure functions, unit-tested against hand-computed values
- `rerank.py` — optional cross-encoder reranking stage, degrades gracefully if the model is unavailable
- `eval.py` — runs a labelled query set through each retriever, scores it, measures p50/p95 latency
- `gate.py` — compares an eval run's JSON output against a committed baseline, the `--fail-below` CI gate
- `ingest.py` — orchestrates loader → chunker → embedder → storage, streaming in batches
- `cli.py` — Typer CLI (`ragbench ingest`, `ragbench eval`, more commands landing incrementally)

## License

MIT — see [LICENSE](LICENSE).
