"""Tests for the planted-fault benchmark suite and local-reviewer graduation rubric."""

from __future__ import annotations

from benchmarks.catalog import BENCHMARK_CASES, grade_reviewer_predictions, run_benchmark
from computed_intelligence.types import CheckStatus


def test_full_planted_fault_benchmark_achieves_100_percent_red_and_0_percent_fp() -> None:
    suite = run_benchmark()
    assert suite.passed, suite.to_markdown()
    assert suite.summary["cases"] == len(BENCHMARK_CASES)
    assert suite.summary["red_catch_rate"] == 1.0
    assert suite.summary["green_false_positive_rate"] == 0.0


def test_reviewer_graduation_rubric_pass_and_failure_modes() -> None:
    perfect: dict[str, dict[str, object]] = {}
    for case in BENCHMARK_CASES:
        perfect[f"{case.case_id}:red"] = {"verdict": "FAIL", "codes": [case.expected_red_codes[0]]}
        perfect[f"{case.case_id}:green"] = {"verdict": "PASS", "codes": []}

    ok = grade_reviewer_predictions(perfect)
    assert ok.passed
    assert ok.metrics["graduated"] is True
    assert ok.metrics["red_catch_rate"] == 1.0
    assert ok.metrics["green_false_positive_rate"] == 0.0

    # Missing even one planted fault blocks graduation.
    missed = dict(perfect)
    missed["GF-01:red"] = {"verdict": "PASS", "codes": []}
    rep_missed = grade_reviewer_predictions(missed)
    assert rep_missed.status == CheckStatus.FAIL
    assert rep_missed.metrics["graduated"] is False
    assert any(f.code == "REVIEWER_MISSED_FAULT" for f in rep_missed.findings)

    # A single green false positive blocks graduation.
    fp = dict(perfect)
    fp["TM-01:green"] = {"verdict": "FAIL", "codes": ["RANK_COLLAPSE"]}
    rep_fp = grade_reviewer_predictions(fp)
    assert rep_fp.status == CheckStatus.FAIL
    assert any(f.code == "REVIEWER_FALSE_POSITIVE" for f in rep_fp.findings)
