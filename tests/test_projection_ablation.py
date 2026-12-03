"""Tests for cleanroom directional extraction and orthogonal subspace ablation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers.projection_ablation import (
    extract_mean_diff_direction,
    orthonormalize_directions,
    project_out_subspace,
    verify_orthogonal_projection,
)


def test_clean_single_and_multi_direction_projections_out_and_in() -> None:
    rng = np.random.default_rng(7)
    pos = rng.normal(loc=2.0, scale=0.3, size=(32, 16))
    neg = rng.normal(loc=-1.0, scale=0.3, size=(32, 16))
    d1 = extract_mean_diff_direction(pos, neg)
    assert np.isclose(np.linalg.norm(d1), 1.0, atol=1e-9)

    w_out = rng.normal(size=(16, 12))
    proj_out = project_out_subspace(w_out, d1, axis="out")
    rep_out = verify_orthogonal_projection(w_out, proj_out, d1, axis="out")
    assert rep_out.passed
    assert rep_out.metrics["max_residual_leakage"] < 1e-12
    assert rep_out.metrics["max_orthogonal_drift"] < 1e-12

    # Multi-direction subspace along input axis (linearly dependent + 2 distinct dims).
    raw_dirs = np.column_stack([d1, rng.normal(size=16), 2.0 * d1])
    q, rank = orthonormalize_directions(raw_dirs)
    assert rank == 2
    assert q.shape == (16, 2)

    w_in = rng.normal(size=(10, 16))
    proj_in = project_out_subspace(w_in, q, axis="in")
    rep_in = verify_orthogonal_projection(w_in, proj_in, q, axis="in")
    assert rep_in.passed
    assert rep_in.metrics["effective_rank"] == 2
    assert rep_in.metrics["max_residual_leakage"] < 1e-12


def test_catches_unnormalized_direction_ablation_fault() -> None:
    rng = np.random.default_rng(11)
    w = rng.normal(size=(12, 8))
    d_unit = rng.normal(size=12)
    d_unit /= np.linalg.norm(d_unit)
    d_scaled = 2.0 * d_unit  # Fault: unnormalized ||d|| = 2 flips sign & overshoots instead of zeroing.

    w_buggy = w - np.outer(d_scaled, d_scaled @ w)
    rep = verify_orthogonal_projection(w, w_buggy, d_scaled, axis="out")
    assert rep.status == CheckStatus.FAIL
    codes = {f.code for f in rep.findings}
    assert "NON_ORTHONORMAL_BASIS" in codes
    assert "RESIDUAL_DIRECTION_LEAKAGE" in codes


def test_catches_wrong_axis_and_bypassed_projection() -> None:
    rng = np.random.default_rng(13)
    w = rng.normal(size=(10, 10))
    d = rng.normal(size=10)
    d /= np.linalg.norm(d)

    # Fault A: applied input-axis formula when output-axis ablation was requested.
    w_wrong_axis = project_out_subspace(w, d, axis="in")
    rep_axis = verify_orthogonal_projection(w, w_wrong_axis, d, axis="out")
    assert rep_axis.status == CheckStatus.FAIL
    codes_axis = {f.code for f in rep_axis.findings}
    assert "RESIDUAL_DIRECTION_LEAKAGE" in codes_axis
    assert "ORTHOGONAL_COMPLEMENT_DRIFT" in codes_axis

    # Fault B: bypassed / unapplied projection (weight unchanged).
    rep_bypass = verify_orthogonal_projection(w, w.copy(), d, axis="out")
    assert rep_bypass.status == CheckStatus.FAIL
    assert {f.code for f in rep_bypass.findings} == {"RESIDUAL_DIRECTION_LEAKAGE"}


def test_catches_orthogonal_drift_and_excessive_collapse() -> None:
    rng = np.random.default_rng(17)
    w = rng.normal(size=(12, 8))
    d = np.zeros(12)
    d[0] = 1.0

    # Fault C: corrupted orthogonal complement.
    w_clean = project_out_subspace(w, d, axis="out")
    w_drifted = w_clean.copy()
    w_drifted[3, 2] += 0.25
    rep_drift = verify_orthogonal_projection(w, w_drifted, d, axis="out")
    assert rep_drift.status == CheckStatus.FAIL
    assert "ORTHOGONAL_COMPLEMENT_DRIFT" in {f.code for f in rep_drift.findings}

    # Fault D: nearly all weight energy lay in the removed subspace (> 50% norm drop).
    w_mostly_d = np.outer(d, np.ones(8)) + 0.01 * rng.normal(size=(12, 8))
    w_ablated = project_out_subspace(w_mostly_d, d, axis="out")
    rep_collapse = verify_orthogonal_projection(
        w_mostly_d,
        w_ablated,
        d,
        axis="out",
        max_relative_frobenius_drop=0.5,
    )
    assert rep_collapse.status == CheckStatus.FAIL
    assert "EXCESSIVE_WEIGHT_COLLAPSE" in {f.code for f in rep_collapse.findings}


def test_torch_tensor_inputs_supported_on_cpu() -> None:
    torch.manual_seed(0)
    pos = torch.randn(16, 12) + 1.5
    neg = torch.randn(16, 12) - 1.5
    d = extract_mean_diff_direction(pos, neg)
    w = torch.randn(12, 8)
    w_proj = project_out_subspace(w, torch.from_numpy(d), axis="out")
    rep = verify_orthogonal_projection(w, torch.from_numpy(w_proj), torch.from_numpy(d), axis="out")
    assert rep.passed
    assert pytest.approx(1.0, abs=1e-7) == np.linalg.norm(d)


def test_benchmark_pa_cases_red_fails_with_expected_codes_and_green_passes() -> None:
    from benchmarks.catalog import BENCHMARK_CASES

    cases = {c.case_id: c for c in BENCHMARK_CASES if c.case_id.startswith("PA-")}
    assert set(cases) == {"PA-01", "PA-02"}
    for case in cases.values():
        red = case.run_red()
        green = case.run_green()
        assert red.status == CheckStatus.FAIL
        assert set(case.expected_red_codes) <= {f.code for f in red.findings}
        assert green.status == CheckStatus.PASS
        assert not green.findings
