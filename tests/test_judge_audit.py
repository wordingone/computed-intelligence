"""Red-before-green tests for judge_audit verifiers."""

from __future__ import annotations

from benchmarks.cases.judge_audit_cases import case_ja01_green, case_ja01_red
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers.judge_audit import (
    check_gold_calibration,
    check_panel_independence,
    check_position_bias,
)


def test_ja01_combined_judge_audit_red_and_green() -> None:
    red = case_ja01_red()
    assert red.status == CheckStatus.FAIL
    codes = {f.code for f in red.findings}
    assert {"SELF_FAMILY_MAJORITY", "POSITION_BIAS", "SYCOPHANTIC_FALSE_PASS"} <= codes

    green = case_ja01_green()
    assert green.passed


def test_individual_judge_checks() -> None:
    fam_fail = check_panel_independence([{"id": "j1", "family": "x"}, {"id": "j2", "family": "x"}])
    assert fam_fail.status == CheckStatus.FAIL
    assert any(f.code == "INSUFFICIENT_FAMILY_DIVERSITY" for f in fam_fail.findings)

    swap_ok = check_position_bias(["A", "B", "tie"], ["B", "A", "tie"])
    assert swap_ok.passed
    assert swap_ok.metrics["flip_rate"] == 0.0

    cal_fail = check_gold_calibration([True, False, True, False], [True, True, False, True])
    assert cal_fail.status == CheckStatus.FAIL
    assert any(f.code == "LOW_JUDGE_ACCURACY" for f in cal_fail.findings)
