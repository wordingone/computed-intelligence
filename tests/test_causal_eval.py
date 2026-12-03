"""Red-before-green tests for causal_eval verifiers."""

from __future__ import annotations

import numpy as np

from benchmarks.cases.causal_eval_cases import (
    case_ce01_green,
    case_ce01_red,
    case_ce02_green,
    case_ce02_red,
    case_ce03_green,
    case_ce03_red,
)
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers.causal_eval import (
    check_causal_alignment,
    check_eval_uses_trained_weights,
    check_split_leakage,
)


def test_ce01_causal_shift_and_future_leakage() -> None:
    red = case_ce01_red()
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "CAUSAL_SHIFT_MISMATCH" for f in red.findings)

    green = case_ce01_green()
    assert green.passed
    assert green.metrics["best_lag"] == 0

    # Future leakage: Y_t depends on X_{t+1} (lag -1).
    rng = np.random.default_rng(11)
    x = rng.standard_normal((16, 25, 3))
    w = np.array([1.0, -2.0, 0.5])
    y = np.roll(x @ w, shift=-1, axis=1)
    y[:, -1] = 0.0
    fut = check_causal_alignment(x, y, expected_lag=0, max_lag=2)
    assert fut.status == CheckStatus.FAIL
    assert any(f.code == "FUTURE_LEAKAGE" for f in fut.findings)


def test_ce02_split_leakage_exact_and_ngram() -> None:
    red = case_ce02_red()
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "EXACT_SPLIT_LEAKAGE" for f in red.findings)

    green = case_ce02_green()
    assert green.passed

    ng = check_split_leakage(
        ["the quick brown fox jumps over the lazy dog"],
        ["prefix text the quick brown fox jumps suffix"],
        ngram_size=4,
        max_ngram_overlap_rate=0.0,
    )
    assert ng.status == CheckStatus.FAIL
    assert any(f.code == "NGRAM_SPLIT_LEAKAGE" for f in ng.findings)


def test_ce03_eval_weight_usage_red_and_green() -> None:
    red = case_ce03_red()
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "STOCHASTIC_EVAL_BYPASS" for f in red.findings)

    const_red = check_eval_uses_trained_weights(lambda _w: np.ones(4), np.ones((2, 2)), np.zeros((2, 2)))
    assert const_red.status == CheckStatus.FAIL
    assert any(f.code == "UNTRAINED_EVAL_ARM" for f in const_red.findings)

    green = case_ce03_green()
    assert green.passed
