"""Cleanroom directional extraction and orthogonal subspace ablation verifiers."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from computed_intelligence.types import CheckReport, CheckStatus, Finding


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy"):
        return arr.detach().cpu().float().numpy()
    return np.asarray(arr)


def extract_mean_diff_direction(
    pos_acts: Any,
    neg_acts: Any,
    *,
    normalize: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute a difference-of-means direction vector across two activation sets."""
    pos = _to_numpy(pos_acts).astype(np.float64, copy=False)
    neg = _to_numpy(neg_acts).astype(np.float64, copy=False)

    if pos.ndim == 1:
        pos = pos.reshape(1, -1)
    if neg.ndim == 1:
        neg = neg.reshape(1, -1)

    if pos.ndim != 2 or neg.ndim != 2:
        raise ValueError(f"Expected 1D or 2D activation arrays, got ndim {pos.ndim} and {neg.ndim}.")
    if pos.shape[0] == 0 or neg.shape[0] == 0 or pos.shape[1] == 0:
        raise ValueError("Activation batches and feature dimension must be non-empty.")
    if pos.shape[1] != neg.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {pos.shape[1]} != {neg.shape[1]}.")
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        raise ValueError("Activation arrays must contain only finite values.")

    diff = pos.mean(axis=0) - neg.mean(axis=0)
    if not normalize:
        return diff

    norm = float(np.linalg.norm(diff))
    if norm <= eps:
        raise ValueError("Mean difference vector norm is zero (cannot normalize).")
    return diff / norm


def orthonormalize_directions(
    directions: Any,
    *,
    tol: float = 1e-6,
) -> tuple[np.ndarray, int]:
    """Return an orthonormal column basis Q (shape d x r) and numerical rank r."""
    mat = _to_numpy(directions).astype(np.float64, copy=False)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    if mat.ndim != 2:
        raise ValueError(f"Expected 1D or 2D directions, got ndim={mat.ndim}.")
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError("Directions matrix must be non-empty.")
    if not np.isfinite(mat).all():
        raise ValueError("Directions contain NaN or Inf.")

    u, s, _ = np.linalg.svd(mat, full_matrices=False)
    s_max = float(s[0]) if s.size else 0.0
    if s_max == 0.0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64), 0

    rank = int(np.sum(s > tol * s_max))
    return np.ascontiguousarray(u[:, :rank]), rank


def project_out_subspace(
    weight: Any,
    basis: Any,
    *,
    axis: str = "out",
) -> np.ndarray:
    """Project out the span of `basis` from `weight` along `axis` ('out' or 'in')."""
    if axis not in ("out", "in"):
        raise ValueError(f"axis must be 'out' or 'in', got {axis!r}.")

    w = _to_numpy(weight).astype(np.float64, copy=False)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got ndim={w.ndim}.")
    if not np.isfinite(w).all():
        raise ValueError("Weight matrix contains NaN or Inf.")

    q, rank = orthonormalize_directions(basis)
    expected_dim = w.shape[0] if axis == "out" else w.shape[1]
    if q.shape[0] != expected_dim:
        raise ValueError(f"Basis dimension {q.shape[0]} does not match axis={axis!r} dim {expected_dim}.")
    if rank == 0:
        return w.copy()

    if axis == "out":
        return w - q @ (q.T @ w)
    return w - (w @ q) @ q.T


def verify_orthogonal_projection(
    weight_before: Any,
    weight_after: Any,
    basis: Any,
    *,
    axis: str = "out",
    name: str = "weight",
    atol: float = 1e-5,
    max_relative_frobenius_drop: float = 0.5,
) -> CheckReport:
    """Verify directional/subspace weight projection is orthonormal, complete, and drift-free."""
    if axis not in ("out", "in"):
        raise ValueError(f"axis must be 'out' or 'in', got {axis!r}.")

    t0 = time.perf_counter()
    findings: list[Finding] = []
    metrics: dict[str, Any] = {"axis": axis, "atol": atol}

    wb = _to_numpy(weight_before).astype(np.float64, copy=False)
    wa = _to_numpy(weight_after).astype(np.float64, copy=False)
    b_raw = _to_numpy(basis).astype(np.float64, copy=False)
    if b_raw.ndim == 1:
        b_raw = b_raw.reshape(-1, 1)

    if wb.ndim != 2 or wa.ndim != 2 or wb.shape != wa.shape:
        findings.append(
            Finding(
                code="SHAPE_MISMATCH",
                severity="P0",
                message=f"Weight shapes must match and be 2D (before={wb.shape}, after={wa.shape}).",
                location=name,
            )
        )
        return CheckReport(
            name="projection_ablation",
            status=CheckStatus.FAIL,
            metrics=metrics,
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if not (np.isfinite(wb).all() and np.isfinite(wa).all()):
        findings.append(
            Finding(
                code="NON_FINITE_WEIGHTS",
                severity="P0",
                message=f"Matrix `{name}` before or after projection contains NaN or Inf.",
                location=name,
            )
        )
        return CheckReport(
            name="projection_ablation",
            status=CheckStatus.FAIL,
            metrics=metrics,
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    expected_dim = wb.shape[0] if axis == "out" else wb.shape[1]
    if b_raw.ndim != 2 or b_raw.shape[0] != expected_dim or b_raw.shape[1] == 0:
        findings.append(
            Finding(
                code="BASIS_SHAPE_MISMATCH",
                severity="P0",
                message=(
                    f"Basis shape {b_raw.shape} is incompatible with axis={axis!r} "
                    f"(expected rows={expected_dim}, cols>=1)."
                ),
                location=name,
            )
        )
        return CheckReport(
            name="projection_ablation",
            status=CheckStatus.FAIL,
            metrics=metrics,
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if not np.isfinite(b_raw).all():
        findings.append(
            Finding(
                code="NON_FINITE_BASIS",
                severity="P0",
                message=f"Projection basis for `{name}` contains NaN or Inf.",
                location=name,
            )
        )
        return CheckReport(
            name="projection_ablation",
            status=CheckStatus.FAIL,
            metrics=metrics,
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    gram = b_raw.T @ b_raw
    ortho_err = float(np.max(np.abs(gram - np.eye(b_raw.shape[1], dtype=np.float64))))
    metrics["basis_ortho_err"] = ortho_err
    if ortho_err > atol:
        findings.append(
            Finding(
                code="NON_ORTHONORMAL_BASIS",
                severity="P0",
                message=f"Basis for `{name}` is not orthonormal (max |Q^T Q - I| = {ortho_err:.3e}).",
                location=name,
                evidence={"basis_ortho_err": ortho_err},
            )
        )

    q_ref, eff_rank = orthonormalize_directions(b_raw)
    metrics["effective_rank"] = eff_rank
    if eff_rank == 0:
        findings.append(
            Finding(
                code="ZERO_BASIS",
                severity="P0",
                message=f"Projection basis for `{name}` has zero numerical rank.",
                location=name,
            )
        )
        return CheckReport(
            name="projection_ablation",
            status=CheckStatus.FAIL,
            metrics=metrics,
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if axis == "out":
        residual = q_ref.T @ wa
        w_expected = wb - q_ref @ (q_ref.T @ wb)
        wa_orth = wa - q_ref @ (q_ref.T @ wa)
    else:
        residual = wa @ q_ref
        w_expected = wb - (wb @ q_ref) @ q_ref.T
        wa_orth = wa - (wa @ q_ref) @ q_ref.T

    max_residual = float(np.max(np.abs(residual)))
    orth_drift = float(np.max(np.abs(wa_orth - w_expected)))
    norm_before = float(np.linalg.norm(wb))
    norm_after = float(np.linalg.norm(wa))
    rel_drop = (norm_before - norm_after) / norm_before if norm_before > 0.0 else 0.0

    metrics["max_residual_leakage"] = max_residual
    metrics["max_orthogonal_drift"] = orth_drift
    metrics["relative_frobenius_drop"] = round(rel_drop, 6)

    if max_residual > atol:
        findings.append(
            Finding(
                code="RESIDUAL_DIRECTION_LEAKAGE",
                severity="P0",
                message=(
                    f"Projected `{name}` still retains subspace component "
                    f"(max residual {max_residual:.3e} > {atol:.3e})."
                ),
                location=name,
                evidence={"max_residual_leakage": max_residual},
            )
        )

    if orth_drift > atol:
        findings.append(
            Finding(
                code="ORTHOGONAL_COMPLEMENT_DRIFT",
                severity="P0",
                message=(
                    f"Orthogonal complement of `{name}` drifted by {orth_drift:.3e} (> {atol:.3e})."
                ),
                location=name,
                evidence={"max_orthogonal_drift": orth_drift},
            )
        )

    if rel_drop > max_relative_frobenius_drop:
        findings.append(
            Finding(
                code="EXCESSIVE_WEIGHT_COLLAPSE",
                severity="P1",
                message=(
                    f"Frobenius norm of `{name}` dropped by {rel_drop:.1%} "
                    f"(> {max_relative_frobenius_drop:.1%})."
                ),
                location=name,
                evidence={"relative_frobenius_drop": round(rel_drop, 6)},
            )
        )

    return CheckReport(
        name="projection_ablation",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics=metrics,
        findings=findings,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
