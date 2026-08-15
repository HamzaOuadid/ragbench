"""Integration test: full ingest round trip on a small fixture corpus."""

from pathlib import Path

from ragbench.ingest import ingest


def test_ingest_round_trip(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text(
        "The quick brown fox jumps over the lazy dog. " * 5, encoding="utf-8"
    )
    (docs_dir / "b.md").write_text(
        "# Postgres\n\nPostgres is a relational database with pgvector support. " * 5,
        encoding="utf-8",
    )
    # An empty file must not crash ingest (edge case: 0-1 chunk documents).
    (docs_dir / "empty.txt").write_text("", encoding="utf-8")

    out_dir = tmp_path / "index"
    index = ingest(docs_dir, out_dir, chunk_size=20, overlap=5)

    with index.connect() as conn:
        n_chunks = index.chunk_count(conn)
        chunk_ids, matrix = index.all_embeddings(conn)

    assert n_chunks > 0
    assert len(chunk_ids) == n_chunks
    assert matrix.shape[0] == n_chunks
    assert matrix.shape[1] > 0  # real embedding dimension, not a stub

    meta = index.read_meta()
    assert meta.chunk_size == 20
    assert meta.overlap == 5
    assert meta.embedding_dim == matrix.shape[1]

    assert (out_dir / "bm25.pkl").exists()
