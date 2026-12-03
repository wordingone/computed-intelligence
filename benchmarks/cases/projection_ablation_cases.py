"""Planted-fault cases for projection_ablation: unnormalized direction ablation and wrong-axis projection."""

from __future__ import annotations

import numpy as np

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.projection_ablation import (
    extract_mean_diff_direction,
    project_out_subspace,
    verify_orthogonal_projection,
)


def _pa01_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(101)
    pos = rng.normal(loc=1.5, scale=0.3, size=(32, 16))
    neg = rng.normal(loc=-1.0, scale=0.3, size=(32, 16))
    w = rng.normal(size=(16, 12))
    return pos, neg, w


def case_pa01_red() -> CheckReport:
    """RED: raw mean-difference vector (norm >> 1) used in an outer-product subtraction."""
    pos, neg, w = _pa01_inputs()
    d_raw = extract_mean_diff_direction(pos, neg, normalize=False)
    w_after = w - np.outer(d_raw, d_raw @ w)
    return verify_orthogonal_projection(w, w_after, d_raw, axis="out", name="pa01_weight")


def case_pa01_green() -> CheckReport:
    """GREEN: unit-normalized direction with project_out_subspace."""
    pos, neg, w = _pa01_inputs()
    d_unit = extract_mean_diff_direction(pos, neg, normalize=True)
    w_after = project_out_subspace(w, d_unit, axis="out")
    return verify_orthogonal_projection(w, w_after, d_unit, axis="out", name="pa01_weight")


def _pa02_inputs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(202)
    w = rng.normal(size=(16, 16))
    d = rng.normal(size=16)
    d /= np.linalg.norm(d)
    return w, d


def case_pa02_red() -> CheckReport:
    """RED: input-axis projection applied to a square layer when output-axis ablation is required."""
    w, d = _pa02_inputs()
    w_after = project_out_subspace(w, d, axis="in")
    return verify_orthogonal_projection(w, w_after, d, axis="out", name="pa02_weight")


def case_pa02_green() -> CheckReport:
    """GREEN: output-axis projection on the same square layer."""
    w, d = _pa02_inputs()
    w_after = project_out_subspace(w, d, axis="out")
    return verify_orthogonal_projection(w, w_after, d, axis="out", name="pa02_weight")
