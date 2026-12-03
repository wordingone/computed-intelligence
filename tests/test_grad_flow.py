"""Red-before-green tests for grad_flow verifiers."""

from __future__ import annotations

import torch
import torch.nn as nn

from benchmarks.cases.grad_flow_cases import (
    case_gf01_green,
    case_gf01_red,
    case_gf02_green,
    case_gf02_red,
    case_gf03_green,
    case_gf03_red,
)
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers.grad_flow import check_gradient_coverage


def test_gf01_bypassed_module_red_and_green() -> None:
    red = case_gf01_red()
    assert red.status == CheckStatus.FAIL
    codes = {f.code for f in red.findings}
    assert "BYPASSED_MODULE" in codes
    assert "MISSING_GRADIENT" in codes

    green = case_gf01_green()
    assert green.passed
    assert not green.findings


def test_gf02_pure_bf16_freeze_red_and_green() -> None:
    red = case_gf02_red()
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "LOW_PRECISION_WEIGHT_FREEZE" for f in red.findings)

    green = case_gf02_green()
    assert green.passed


def test_gf03_inplace_mutation_red_and_green() -> None:
    red = case_gf03_red()
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "INPLACE_MUTATION_ERROR" for f in red.findings)

    green = case_gf03_green()
    assert green.passed


def test_zero_gradient_and_nonfinite_loss_detected() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(8, 4)
    x = torch.randn(4, 8)
    zero_rep = check_gradient_coverage(layer, lambda m: (m(x) * 0.0).sum())
    assert zero_rep.status == CheckStatus.FAIL
    assert any(f.code == "ZERO_GRADIENT" for f in zero_rep.findings)

    nan_rep = check_gradient_coverage(layer, lambda m: (m(x) * float("nan")).sum())
    assert nan_rep.status == CheckStatus.FAIL
    assert any(f.code == "NON_FINITE_LOSS" for f in nan_rep.findings)
