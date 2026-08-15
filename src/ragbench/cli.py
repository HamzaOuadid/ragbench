"""ragbench CLI."""

from __future__ import annotations

import typer

from ragbench.embed import DEFAULT_MODEL
from ragbench.ingest import ingest as ingest_fn

app = typer.Typer(help="Benchmark dense vs. sparse vs. hybrid vs. reranked retrieval.")


@app.command()
def ingest(
    path: str = typer.Argument(..., help="Folder (or single file) of .pdf/.md/.txt documents"),
    out: str = typer.Option(..., "--out", help="Output index directory"),
    chunk_size: int = typer.Option(200, "--chunk-size", help="Chunk size in whitespace tokens"),
    overlap: int = typer.Option(40, "--overlap", help="Overlap in whitespace tokens between consecutive chunks"),
    model: str = typer.Option(DEFAULT_MODEL, "--model", help="sentence-transformers model name"),
):
    """Ingest a document corpus into dense+sparse+hybrid-ready indexes."""
    index = ingest_fn(path, out, chunk_size=chunk_size, overlap=overlap, model=model)
    with index.connect() as conn:
        n_chunks = index.chunk_count(conn)
    typer.echo(f"Ingested {n_chunks} chunks into {out}")


if __name__ == "__main__":
    app()
