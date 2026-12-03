"""Red-before-green tests for tensor_math verifiers."""

from __future__ import annotations

import numpy as np

from benchmarks.cases.tensor_math_cases import (
    case_tm01_green,
    case_tm01_red,
    case_tm02_green,
    case_tm02_red,
)
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers.tensor_math import check_matrix_rank


def test_tm01_rank2_collapse_red_and_green() -> None:
    red = case_tm01_red()
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "RANK_COLLAPSE" for f in red.findings)
    assert red.metrics["proj_init.rank"] == 2

    green = case_tm01_green()
    assert green.passed
    assert green.metrics["proj_init.rank"] == 64


def test_tm02_stride_parity_red_and_green() -> None:
    red = case_tm02_red()
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "STRIDE_VALUE_MISMATCH" for f in red.findings)

    green = case_tm02_green()
    assert green.passed
    assert green.metrics["max_abs_err"] < 1e-10


def test_rank_catches_nonfinite_and_zero_matrices() -> None:
    bad = np.eye(8)
    bad[0, 0] = np.nan
    rep = check_matrix_rank({"nan_w": bad, "zero_w": np.zeros((8, 8))})
    assert rep.status == CheckStatus.FAIL
    codes = {f.code for f in rep.findings}
    assert "NON_FINITE_WEIGHTS" in codes
    assert "RANK_COLLAPSE" in codes
