"""End-to-end test of the --baseline/--fail-below CI gate through the actual CLI."""

import json
from pathlib import Path

from typer.testing import CliRunner

from ragbench.cli import app
from ragbench.ingest import ingest

runner = CliRunner()


def _build_index(tmp_path: Path) -> Path:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.txt").write_text("Paris is the capital of France. " * 10, encoding="utf-8")
    (docs_dir / "b.txt").write_text("Tokyo is the capital of Japan. " * 10, encoding="utf-8")
    index_dir = tmp_path / "index"
    index = ingest(docs_dir, index_dir, chunk_size=15, overlap=0)
    with index.connect() as conn:
        chunk_id = index.all_chunks(conn)[0]["id"]
    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text(
        json.dumps({"query_id": "q1", "query_text": "capital of France", "relevant_chunk_ids": [chunk_id]}) + "\n",
        encoding="utf-8",
    )
    return index_dir, queries_path


def test_cli_eval_gate_passes_against_itself(tmp_path: Path):
    index_dir, queries_path = _build_index(tmp_path)
    baseline_path = tmp_path / "baseline.json"

    # First run establishes the baseline.
    result1 = runner.invoke(app, ["eval", str(index_dir), "--queries", str(queries_path), "--out", str(baseline_path)])
    assert result1.exit_code == 0, result1.output

    # Re-running against its own baseline must pass (no regression).
    result2 = runner.invoke(
        app,
        [
            "eval", str(index_dir),
            "--queries", str(queries_path),
            "--baseline", str(baseline_path),
            "--fail-below", "-2pt",
        ],
    )
    assert result2.exit_code == 0, result2.output
    assert "PASS" in result2.output


def test_cli_eval_gate_fails_on_synthetic_regression(tmp_path: Path):
    index_dir, _unused_queries = _build_index(tmp_path)
    # A query set whose "relevant" chunk id doesn't exist in the corpus
    # guarantees current recall@5 = 0.0, i.e. a guaranteed regression
    # against a baseline that claims perfect recall.
    bad_queries_path = tmp_path / "bad_queries.jsonl"
    bad_queries_path.write_text(
        json.dumps({"query_id": "q1", "query_text": "capital of France", "relevant_chunk_ids": [999999]}) + "\n",
        encoding="utf-8",
    )
    fake_baseline = {"retrievers": {"hybrid": {"recall_at_k": {"5": 1.0}, "mrr": 1.0}}}
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(fake_baseline), encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "eval", str(index_dir),
            "--queries", str(bad_queries_path),
            "--baseline", str(baseline_path),
            "--fail-below", "-2pt",
        ],
    )
    assert result.exit_code == 1
    assert "FAIL" in result.output


def test_cli_eval_baseline_without_fail_below_errors(tmp_path: Path):
    index_dir, queries_path = _build_index(tmp_path)
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps({"retrievers": {"hybrid": {"recall_at_k": {"5": 1.0}}}}), encoding="utf-8")

    result = runner.invoke(app, ["eval", str(index_dir), "--queries", str(queries_path), "--baseline", str(baseline_path)])
    assert result.exit_code != 0
