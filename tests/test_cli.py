"""End-to-end CLI tests for `ci-verify`."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.catalog import BENCHMARK_CASES
from computed_intelligence.cli import main


def test_cli_list_cases_and_bench_json(capsys) -> None:
    rc = main(["list-cases", "--format", "json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == len(BENCHMARK_CASES)

    rc2 = main(["bench", "--cases", "TM-01", "QP-01", "--format", "json"])
    assert rc2 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["summary"]["red_catch_rate"] == 1.0


def test_cli_hygiene_and_grade_review(tmp_path: Path, capsys) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    rc = main(["hygiene", str(repo_root), "--allow", "tests/test_hygiene.py", "--format", "json"])
    assert rc == 0
    hyg = json.loads(capsys.readouterr().out)
    assert hyg["status"] == "PASS"

    preds = {}
    for c in BENCHMARK_CASES:
        preds[f"{c.case_id}:red"] = {"verdict": "BLOCK", "codes": [c.expected_red_codes[0]]}
        preds[f"{c.case_id}:green"] = {"verdict": "MERGE", "codes": []}
    pred_file = tmp_path / "preds.json"
    pred_file.write_text(json.dumps(preds), encoding="utf-8")

    rc_grade = main(["grade-review", str(pred_file), "--format", "json"])
    assert rc_grade == 0
    graded = json.loads(capsys.readouterr().out)
    assert graded["metrics"]["graduated"] is True

    # Failing graduation returns exit code 1.
    preds["GF-02:red"] = {"verdict": "MERGE", "codes": []}
    pred_file.write_text(json.dumps(preds), encoding="utf-8")
    rc_fail = main(["grade-review", str(pred_file), "--format", "json"])
    assert rc_fail == 1
