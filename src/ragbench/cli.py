"""ragbench CLI."""

from __future__ import annotations

import json

import typer

from ragbench.embed import DEFAULT_MODEL
from ragbench.eval import evaluate as evaluate_fn
from ragbench.gate import check_regression, load_json, parse_fail_below
from ragbench.ingest import ingest as ingest_fn
from ragbench.report import load_eval_json, render
from ragbench.storage import Index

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


@app.command()
def eval(
    index_dir: str = typer.Argument(..., help="Index directory produced by `ragbench ingest`"),
    queries: str = typer.Option(..., "--queries", help="Labelled query set (.jsonl)"),
    k: str = typer.Option("5,10", "--k", help="Comma-separated cutoffs, e.g. 5,10"),
    rerank: bool = typer.Option(False, "--rerank", help="Add a cross-encoder reranked hybrid pass"),
    out: str = typer.Option(None, "--out", help="Write full JSON result here (default: stdout summary only)"),
    baseline: str = typer.Option(None, "--baseline", help="Committed baseline JSON (from a prior --out run) to gate against"),
    fail_below: str = typer.Option(None, "--fail-below", help="e.g. '-2pt' -- exit 1 if hybrid recall@5 drops more than this many points"),
    gate_retriever: str = typer.Option("hybrid", "--gate-retriever", help="Which retriever's metric to gate on"),
    gate_metric: str = typer.Option("recall_at_5", "--gate-metric", help="Which metric to gate on"),
):
    """Evaluate dense/sparse/hybrid (and optionally reranked) retrieval quality."""
    ks = [int(x) for x in k.split(",") if x.strip()]
    index = Index(index_dir)
    result = evaluate_fn(index, queries, ks=ks, rerank=rerank)
    result_dict = result.to_dict(include_per_query=True)

    _print_comparison_table(result)

    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result_dict, f, indent=2)
        typer.echo(f"\nFull results written to {out}")

    if baseline:
        if not fail_below:
            raise typer.BadParameter("--baseline requires --fail-below (e.g. --fail-below -2pt)")
        threshold = parse_fail_below(fail_below)
        gate = check_regression(
            load_json(baseline), result_dict, retriever=gate_retriever, metric=gate_metric, fail_below_pts=threshold
        )
        typer.echo(f"\n[gate] {gate.message}")
        if not gate.passed:
            raise typer.Exit(code=1)


def _print_comparison_table(result) -> None:
    ks = next(iter(result.results.values())).ks
    header = ["retriever"] + [f"recall@{k}" for k in ks] + [f"prec@{k}" for k in ks] + ["mrr", "p50_ms", "p95_ms"]
    typer.echo("  ".join(f"{h:>12}" for h in header))
    for name, r in result.results.items():
        row = (
            [name]
            + [f"{r.recall_at_k[k]:.3f}" for k in ks]
            + [f"{r.precision_at_k[k]:.3f}" for k in ks]
            + [f"{r.mrr:.3f}", f"{r.p50_latency_ms:.1f}", f"{r.p95_latency_ms:.1f}"]
        )
        typer.echo("  ".join(f"{c:>12}" for c in row))


@app.command()
def report(
    eval_output: str = typer.Argument(..., help="JSON produced by `ragbench eval --out ...`"),
    format: str = typer.Option("md", "--format", help="md or html"),
    out: str = typer.Option(None, "--out", help="Write the report here (default: stdout)"),
):
    """Render an eval JSON result as a human-readable markdown or HTML report."""
    result = load_eval_json(eval_output)
    rendered = render(result, fmt=format)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(rendered)
        typer.echo(f"Report written to {out}")
    else:
        typer.echo(rendered)


if __name__ == "__main__":
    app()
