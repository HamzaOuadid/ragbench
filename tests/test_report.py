from ragbench.report import render_html, render_markdown


def _fake_result() -> dict:
    return {
        "corpus_chunk_count": 808,
        "query_count": 18,
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "retrievers": {
            "dense": {
                "recall_at_k": {"5": 0.278, "10": 0.278},
                "precision_at_k": {"5": 0.067, "10": 0.033},
                "mrr": 0.176,
                "p50_latency_ms": 10.1,
                "p95_latency_ms": 29.6,
                "per_query": [
                    {
                        "query_id": "q01",
                        "query_text": "wealthy single man wanting a wife",
                        "retrieved": [31, 5, 9],
                        "relevant": [31],
                        "reciprocal_rank": 1.0,
                        "latency_ms": 8.2,
                        "excluded": False,
                    }
                ],
            }
        },
    }


def test_markdown_report_includes_methodology_not_just_aggregates():
    md = render_markdown(_fake_result())
    assert "808 chunks" in md
    assert "18" in md
    assert "all-MiniLM-L6-v2" in md
    assert "recall@5" in md
    assert "q01" in md  # raw per-query row present, not just the aggregate table
    assert "[31, 5, 9]" in md


def test_html_report_renders_real_table_markup():
    html = render_html(_fake_result())
    assert "<table>" in html
    assert "808" in html
    assert "q01" in html
    assert "<html>" in html.lower()
