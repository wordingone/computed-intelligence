"""Planted-fault cases for judge_audit: self-family majority, position bias, and sycophancy."""

from __future__ import annotations

from computed_intelligence.types import CheckReport, CheckStatus
from computed_intelligence.verifiers.judge_audit import (
    check_gold_calibration,
    check_panel_independence,
    check_position_bias,
)


def case_ja01_red() -> CheckReport:
    """RED: builder family holds 2/3 majority, judge flips on order swap, and passes corrupted items."""
    r1 = check_panel_independence(
        ["family-alpha", "family-alpha", "family-beta"],
        builder_family="family-alpha",
    )
    r2 = check_position_bias(
        ["A", "A", "A", "B", "A", "A"],
        ["A", "A", "A", "A", "A", "B"],  # heavy first-slot stickiness
    )
    r3 = check_gold_calibration(
        predicted_pass=[True, True, True, True, True, True],
        gold_pass=[True, True, True, False, False, False],
    )
    findings = r1.findings + r2.findings + r3.findings
    return CheckReport(
        name="judge_audit.combined",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "builder_share": r1.metrics["builder_share"],
            "flip_rate": r2.metrics["flip_rate"],
            "false_pass_rate": r3.metrics["false_pass_rate"],
        },
        findings=findings,
        duration_ms=r1.duration_ms + r2.duration_ms + r3.duration_ms,
    )


def case_ja01_green() -> CheckReport:
    """GREEN: three distinct non-builder model families, swap-consistent, calibrated on gold items."""
    r1 = check_panel_independence(
        ["family-beta", "family-gamma", "family-delta"],
        builder_family="family-alpha",
    )
    r2 = check_position_bias(
        ["A", "B", "A", "B", "tie", "A"],
        ["B", "A", "B", "A", "tie", "B"],
    )
    r3 = check_gold_calibration(
        predicted_pass=[True, True, True, False, False, False],
        gold_pass=[True, True, True, False, False, False],
    )
    findings = r1.findings + r2.findings + r3.findings
    return CheckReport(
        name="judge_audit.combined",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "builder_share": r1.metrics["builder_share"],
            "flip_rate": r2.metrics["flip_rate"],
            "false_pass_rate": r3.metrics["false_pass_rate"],
        },
        findings=findings,
        duration_ms=r1.duration_ms + r2.duration_ms + r3.duration_ms,
    )
