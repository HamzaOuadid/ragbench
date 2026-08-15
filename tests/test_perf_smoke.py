"""Load/perf smoke test: ingest a 800+ chunk corpus within a time budget."""

import time
from pathlib import Path

from ragbench.ingest import ingest

FIXTURES_DOCS = Path(__file__).resolve().parent.parent / "fixtures" / "docs"
TIME_BUDGET_SECONDS = 180  # generous budget for CPU-only embedding of ~800 chunks


def test_ingest_public_corpus_within_time_budget(tmp_path: Path):
    assert FIXTURES_DOCS.exists(), "public-corpus fixture (Pride and Prejudice chapters) is missing"

    start = time.perf_counter()
    index = ingest(FIXTURES_DOCS, tmp_path / "index", chunk_size=200, overlap=40)
    elapsed = time.perf_counter() - start

    with index.connect() as conn:
        n_chunks = index.chunk_count(conn)

    assert n_chunks >= 500, f"expected 500+ chunks for the committed public-corpus fixture, got {n_chunks}"
    assert elapsed < TIME_BUDGET_SECONDS, f"ingest took {elapsed:.1f}s, over the {TIME_BUDGET_SECONDS}s budget"
