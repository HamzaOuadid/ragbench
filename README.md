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

## Architecture

- `loaders.py` — pdf/md/txt loader behind a pluggable interface (`register_loader`)
- `chunker.py` — whitespace-token chunker, configurable size/overlap
- `embed.py` — sentence-transformers wrapper with a process-local model cache
- `sparse.py` — BM25 index build/search/persist (`rank_bm25`)
- `storage.py` — SQLite schema for documents/chunks/embeddings/eval_runs
- `retrieve.py` — `DenseRetriever`, `SparseRetriever`, `HybridRetriever` (RRF fusion) behind one interface
- `ingest.py` — orchestrates loader → chunker → embedder → storage, streaming in batches
- `cli.py` — Typer CLI (`ragbench ingest`, more commands landing incrementally)

## License

MIT — see [LICENSE](LICENSE).
