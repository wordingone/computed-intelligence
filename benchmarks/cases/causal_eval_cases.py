"""Planted-fault cases for causal_eval: temporal off-by-one shift, split leakage, untrained eval arm."""

from __future__ import annotations

import numpy as np

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.causal_eval import (
    check_causal_alignment,
    check_eval_uses_trained_weights,
    check_split_leakage,
)


def _make_aligned_sequences() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((24, 30, 4))
    w = np.array([1.5, -0.8, 0.4, 2.0])
    y = x @ w + 0.05 * rng.standard_normal((24, 30))
    return x, y


def case_ce01_red() -> CheckReport:
    """RED: targets accidentally shifted by one step (a_{t-1} paired with s_t)."""
    x, y = _make_aligned_sequences()
    y_shifted = np.roll(y, shift=1, axis=1)
    y_shifted[:, 0] = 0.0
    return check_causal_alignment(x, y_shifted, expected_lag=0, max_lag=2)


def case_ce01_green() -> CheckReport:
    """GREEN: targets causally aligned with features at lag 0."""
    x, y = _make_aligned_sequences()
    return check_causal_alignment(x, y, expected_lag=0, max_lag=2)


def case_ce02_red() -> CheckReport:
    """RED: eval split contains verbatim duplicates from train split."""
    train = [f"sample prompt number {i} with distinct tokens" for i in range(50)]
    eval_split = [f"eval prompt number {i}" for i in range(18)] + [train[3], train[17]]
    return check_split_leakage(train, eval_split, max_exact_overlap=0)


def case_ce02_green() -> CheckReport:
    """GREEN: train and eval splits are strictly disjoint."""
    train = [f"train prompt alpha {i}" for i in range(50)]
    eval_split = [f"heldout eval beta {i}" for i in range(20)]
    return check_split_leakage(train, eval_split, max_exact_overlap=0)


def case_ce03_red() -> CheckReport:
    """RED: eval arm ignores passed trained weights and returns unseeded random predictions."""
    rng = np.random.default_rng()
    trained = np.ones((4, 4)) * 3.0
    untrained = np.zeros((4, 4))
    return check_eval_uses_trained_weights(lambda _w: rng.integers(0, 10, size=(8,)), trained, untrained)


def case_ce03_green() -> CheckReport:
    """GREEN: deterministic eval computes outputs directly from the passed weights."""
    x = np.arange(16, dtype=np.float64).reshape(4, 4) * 0.25
    trained = np.eye(4) * 2.5
    untrained = np.zeros((4, 4))
    return check_eval_uses_trained_weights(lambda w: x @ w, trained, untrained)
