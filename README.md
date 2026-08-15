# ragbench

Benchmark dense-only vs. hybrid (BM25 + dense, RRF-fused) vs. reranked retrieval on any document set. Reports recall@k, precision@k, MRR, and p50/p95 latency, with a CI gate that fails the build on regression.

> Retrieval quality is usually asserted, not measured. `ragbench` is the reusable answer to "is hybrid search actually better than vector-only for my corpus?"

## Status

v0.1 — ingest, eval (dense/sparse/hybrid/reranked), CI regression gate, and markdown/HTML reporting are all implemented and covered by the benchmark below.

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

### Report

```bash
ragbench report result.json --format md   # or --format html
```

Renders an eval JSON as a readable report: corpus size, query count, model name, the aggregate comparison table, *and* the full per-query results (retrieved vs. relevant chunk IDs, reciprocal rank, latency) for every retriever — so a reader can check exactly how the numbers were produced, not just trust the aggregates.

## Benchmark: Pride and Prejudice (public domain, 808 chunks)

CI runs this end to end on every push: ingest → eval → gate against a committed baseline. Corpus is the 60 chapters of Jane Austen's *Pride and Prejudice* ([Project Gutenberg #1342](https://www.gutenberg.org/ebooks/1342), public domain), chunked at 200 tokens / 40 overlap into 808 chunks. Query set is [fixtures/queries.jsonl](fixtures/queries.jsonl): 18 hand-labelled natural-language queries (paraphrased, not copy-pasted from the text) against known passages. Full raw numbers, including every retrieved chunk per query, are in [eval_baseline.json](eval_baseline.json).

| retriever | recall@5 | recall@10 | prec@5 | mrr | p50 latency |
|---|---|---|---|---|---|
| dense | 0.278 | 0.278 | 0.067 | 0.176 | 10ms |
| sparse (BM25) | 0.444 | 0.472 | 0.100 | 0.272 | 3ms |
| hybrid (RRF) | 0.278 | 0.361 | 0.067 | 0.184 | 14ms |
| hybrid + rerank | 0.333 | 0.389 | 0.078 | **0.300** | 124ms |

**Honest read of these numbers, not a cherry-picked story:** on this corpus, BM25 alone beats both dense-only and RRF-fused hybrid on recall@5. That's because the hand-labelled queries reference character/place names (*Darcy*, *Pemberley*, *Meryton militia*) that are rare, exact lexical matches — exactly the case sparse retrieval is built for, and where RRF fusion at a fixed `k=60` can actually pull a correctly-ranked BM25 hit down by averaging in a weak dense ranking for the same query. Reranking recovers this: hybrid+rerank lifts recall@5 back above dense-only (+20%) and gives the best MRR of any pipeline (+70% over dense-only, +9% over sparse-alone) by directly rescoring hybrid's candidate pool with a cross-encoder instead of trusting RRF's blind rank fusion. The tool's job is to measure this, not assert a winner — a corpus with more paraphrase-heavy queries and fewer proper nouns would likely flip the dense/sparse story, which is exactly why you'd run `ragbench` on *your* corpus instead of trusting someone else's benchmark.

Reproduce it: `ragbench ingest fixtures/docs --out /tmp/idx && ragbench eval /tmp/idx --queries fixtures/queries.jsonl --rerank --out result.json && ragbench eval /tmp/idx --queries fixtures/queries.jsonl --baseline eval_baseline.json --fail-below -2pt`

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
- `report.py` — renders an eval JSON as a markdown or HTML report, aggregates + full per-query detail
- `ingest.py` — orchestrates loader → chunker → embedder → storage, streaming in batches
- `cli.py` — Typer CLI: `ragbench ingest`, `ragbench eval`, `ragbench report`

## Testing

```bash
pytest tests/ -v
```

Unit tests cover the chunker's edge cases, RRF fusion math, and recall/precision/MRR against hand-computed fixtures. Integration tests run a full ingest → eval round trip on small synthetic corpora. `tests/test_perf_smoke.py` ingests the full 808-chunk public-corpus fixture and asserts it completes within a time budget.

## Environment

- Python 3.10+
- SQLite (bundled with Python) for dense storage — no server to stand up, which is what makes `ragbench ingest` a true one-command operation. A pgvector backend is a natural v2 (storage is isolated behind `storage.py`/`retrieve.py`'s interfaces) if you need concurrent multi-process writes or a corpus too large for a single SQLite file.
- `sentence-transformers`, `rank-bm25`, `torch` — pinned in `pyproject.toml`

## License

MIT — see [LICENSE](LICENSE).
