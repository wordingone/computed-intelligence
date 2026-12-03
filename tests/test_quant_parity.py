"""Red-before-green tests for quant_parity verifiers."""

from __future__ import annotations

import numpy as np

from benchmarks.cases.quant_parity_cases import (
    case_qp01_green,
    case_qp01_red,
    case_qp02_green,
    case_qp02_red,
)
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers.quant_parity import check_quant_logit_parity


def test_qp01_tokenizer_parity_red_and_green() -> None:
    red = case_qp01_red()
    assert red.status == CheckStatus.FAIL
    codes = {f.code for f in red.findings}
    assert "SPECIAL_TOKEN_SPLIT_OR_DRIFT" in codes
    assert "TOKEN_ID_MISMATCH" in codes

    green = case_qp01_green()
    assert green.passed


def test_qp02_quant_logit_parity_red_and_green() -> None:
    red = case_qp02_red()
    assert red.status == CheckStatus.FAIL
    codes = {f.code for f in red.findings}
    assert {"QUANT_KL_DRIFT", "QUANT_TOP1_DRIFT", "QUANT_PPL_DRIFT"} <= codes

    green = case_qp02_green()
    assert green.passed
    assert green.metrics["mean_kl"] < 0.01
    assert green.metrics["top1_agreement"] >= 0.98


def test_quant_logit_parity_rejects_nonfinite_and_shape_mismatch() -> None:
    a = np.zeros((4, 8))
    b = np.zeros((4, 8))
    b[0, 0] = np.inf
    rep = check_quant_logit_parity(a, b)
    assert rep.status == CheckStatus.FAIL
    assert any(f.code == "NON_FINITE_LOGITS" for f in rep.findings)

    shape_rep = check_quant_logit_parity(a, np.zeros((4, 7)))
    assert shape_rep.status == CheckStatus.FAIL
    assert any(f.code == "LOGIT_SHAPE_MISMATCH" for f in shape_rep.findings)
