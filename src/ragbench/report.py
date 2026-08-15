"""Render an eval result dict (from `EvalResult.to_dict()`) as markdown or HTML.

The report always includes corpus size, query count, model name, and the
raw per-query results table -- not just the aggregate comparison -- so a
reader can see exactly how the numbers were produced (spec user story 4).
"""

from __future__ import annotations

import json
from pathlib import Path

_MD_TEMPLATE = """# ragbench eval report

- Corpus: {corpus_chunk_count} chunks
- Queries: {query_count}
- Embedding model: `{model_name}`

## Comparison

| retriever | {k_headers_recall} | {k_headers_precision} | mrr | p50 (ms) | p95 (ms) |
|---|{k_sep_recall}|{k_sep_precision}|---|---|---|
{comparison_rows}

## Per-query results

{per_query_sections}
"""


def _comparison_rows(retrievers: dict, ks: list[str]) -> str:
    rows = []
    for name, r in retrievers.items():
        recall_cells = " | ".join(f"{r['recall_at_k'][k]:.3f}" for k in ks)
        precision_cells = " | ".join(f"{r['precision_at_k'][k]:.3f}" for k in ks)
        rows.append(
            f"| {name} | {recall_cells} | {precision_cells} | {r['mrr']:.3f} "
            f"| {r['p50_latency_ms']:.1f} | {r['p95_latency_ms']:.1f} |"
        )
    return "\n".join(rows)


def _per_query_sections(retrievers: dict) -> str:
    sections = []
    for name, r in retrievers.items():
        lines = [f"### {name}", "", "| query_id | query_text | retrieved | relevant | RR | latency (ms) |", "|---|---|---|---|---|---|"]
        for pq in r.get("per_query", []):
            note = " (excluded)" if pq["excluded"] else ""
            lines.append(
                f"| {pq['query_id']} | {pq['query_text']}{note} | {pq['retrieved']} | "
                f"{pq['relevant']} | {pq['reciprocal_rank']:.3f} | {pq['latency_ms']:.1f} |"
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def render_markdown(result: dict) -> str:
    retrievers = result["retrievers"]
    ks = sorted(next(iter(retrievers.values()))["recall_at_k"].keys(), key=int)
    return _MD_TEMPLATE.format(
        corpus_chunk_count=result["corpus_chunk_count"],
        query_count=result["query_count"],
        model_name=result["model_name"],
        k_headers_recall=" | ".join(f"recall@{k}" for k in ks),
        k_headers_precision=" | ".join(f"prec@{k}" for k in ks),
        k_sep_recall="|".join("---" for _ in ks),
        k_sep_precision="|".join("---" for _ in ks),
        comparison_rows=_comparison_rows(retrievers, ks),
        per_query_sections=_per_query_sections(retrievers),
    )


def render_html(result: dict) -> str:
    from jinja2 import Template

    md = render_markdown(result)
    # Minimal, dependency-light HTML wrapper -- the markdown content itself
    # is human-readable and the tables render fine as preformatted text,
    # but we also produce real <table> markup for the comparison section.
    retrievers = result["retrievers"]
    ks = sorted(next(iter(retrievers.values()))["recall_at_k"].keys(), key=int)

    template = Template(
        """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>ragbench eval report</title>
<style>
body { font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; }
table { border-collapse: collapse; width: 100%; margin-bottom: 1.5rem; }
th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: left; font-size: 0.9rem; }
th { background: #f4f4f4; }
</style></head><body>
<h1>ragbench eval report</h1>
<p>Corpus: {{ corpus_chunk_count }} chunks &middot; Queries: {{ query_count }} &middot; Model: <code>{{ model_name }}</code></p>
<h2>Comparison</h2>
<table>
<tr><th>retriever</th>{% for k in ks %}<th>recall@{{k}}</th>{% endfor %}{% for k in ks %}<th>prec@{{k}}</th>{% endfor %}<th>mrr</th><th>p50 ms</th><th>p95 ms</th></tr>
{% for name, r in retrievers.items() %}
<tr><td>{{ name }}</td>{% for k in ks %}<td>{{ "%.3f"|format(r["recall_at_k"][k]) }}</td>{% endfor %}{% for k in ks %}<td>{{ "%.3f"|format(r["precision_at_k"][k]) }}</td>{% endfor %}<td>{{ "%.3f"|format(r["mrr"]) }}</td><td>{{ "%.1f"|format(r["p50_latency_ms"]) }}</td><td>{{ "%.1f"|format(r["p95_latency_ms"]) }}</td></tr>
{% endfor %}
</table>
<h2>Per-query results</h2>
{% for name, r in retrievers.items() %}
<h3>{{ name }}</h3>
<table>
<tr><th>query_id</th><th>query_text</th><th>retrieved</th><th>relevant</th><th>RR</th><th>latency ms</th></tr>
{% for pq in r.get("per_query", []) %}
<tr><td>{{ pq["query_id"] }}</td><td>{{ pq["query_text"] }}{% if pq["excluded"] %} (excluded){% endif %}</td><td>{{ pq["retrieved"] }}</td><td>{{ pq["relevant"] }}</td><td>{{ "%.3f"|format(pq["reciprocal_rank"]) }}</td><td>{{ "%.1f"|format(pq["latency_ms"]) }}</td></tr>
{% endfor %}
</table>
{% endfor %}
</body></html>
"""
    )
    return template.render(
        corpus_chunk_count=result["corpus_chunk_count"],
        query_count=result["query_count"],
        model_name=result["model_name"],
        ks=ks,
        retrievers=retrievers,
    )


def render(result: dict, fmt: str = "md") -> str:
    if fmt == "md":
        return render_markdown(result)
    if fmt == "html":
        return render_html(result)
    raise ValueError(f"unknown format {fmt!r}, expected 'md' or 'html'")


def load_eval_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
