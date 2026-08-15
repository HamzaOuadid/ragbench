from pathlib import Path

from typer.testing import CliRunner

from ragbench.cli import app

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cli_report_md_from_committed_baseline(tmp_path: Path):
    out_path = tmp_path / "report.md"
    result = runner.invoke(app, ["report", str(REPO_ROOT / "eval_baseline.json"), "--out", str(out_path)])
    assert result.exit_code == 0, result.output
    content = out_path.read_text(encoding="utf-8")
    assert "ragbench eval report" in content
    assert "recall@5" in content


def test_cli_report_html_from_committed_baseline(tmp_path: Path):
    out_path = tmp_path / "report.html"
    result = runner.invoke(
        app, ["report", str(REPO_ROOT / "eval_baseline.json"), "--format", "html", "--out", str(out_path)]
    )
    assert result.exit_code == 0, result.output
    content = out_path.read_text(encoding="utf-8")
    assert "<table>" in content
