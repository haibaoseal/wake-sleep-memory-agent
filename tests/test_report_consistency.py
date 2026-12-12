from pathlib import Path

import pytest

from scripts.verify_report_consistency import _check_evidence_map


@pytest.fixture
def evidence_tree(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir()
    report = tmp_path / "reports" / "perf" / "run.json"
    report.parent.mkdir(parents=True)
    report.write_text("{}", encoding="utf-8")
    (docs / "RESULTS.md").write_text("Source: `reports/perf/run.json`", encoding="utf-8")
    (docs / "EVIDENCE_MAP.md").write_text("[Run](../reports/perf/run.json)", encoding="utf-8")
    (tmp_path / "README.md").write_text("[Evidence](docs/EVIDENCE_MAP.md)", encoding="utf-8")
    return tmp_path


def test_evidence_map_links_results_to_reports(evidence_tree: Path) -> None:
    errors: list[str] = []
    _check_evidence_map(errors, evidence_tree)
    assert not errors


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("README.md", "README.md must link"),
        ("docs/EVIDENCE_MAP.md", "does not link to reports/perf/run.json"),
        ("reports/perf/run.json", "Broken local link"),
    ],
)
def test_incomplete_evidence_map(evidence_tree: Path, path: str, message: str) -> None:
    target = evidence_tree / path
    if path.endswith(".md"):
        target.write_text("", encoding="utf-8")
    else:
        target.unlink()
    errors: list[str] = []
    _check_evidence_map(errors, evidence_tree)
    assert any(message in error for error in errors)
