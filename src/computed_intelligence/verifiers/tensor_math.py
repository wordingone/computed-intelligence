"""Matrix numerical rank and tensor stride/layout parity verifiers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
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


def check_matrix_rank(
    matrices: Mapping[str, Any],
    *,
    min_rank_ratio: float = 0.5,
    rtol: float = 1e-5,
    min_effective_rank_ratio: float | None = None,
) -> CheckReport:
    """Verify 2D weight/projection initializers have healthy numerical and effective rank.

    Catches rank-collapsed projections (for example outer-product or trigonometric sum
    constructions such as `sin(i + j)` which have exact rank 2 regardless of width).
    """
    t0 = time.perf_counter()
    findings: list[Finding] = []
    metrics: dict[str, Any] = {"matrices_checked": len(matrices)}
    min_observed_ratio = 1.0

    for name, raw in matrices.items():
        arr = _to_numpy(raw).astype(np.float64, copy=False)
        if arr.ndim != 2:
            findings.append(
                Finding(
                    code="INVALID_RANK_NDIM",
                    severity="P0",
                    message=f"Matrix `{name}` has ndim={arr.ndim}; expected 2D.",
                    location=name,
                    evidence={"shape": list(arr.shape)},
                )
            )
            continue
        if not np.isfinite(arr).all():
            findings.append(
                Finding(
                    code="NON_FINITE_WEIGHTS",
                    severity="P0",
                    message=f"Matrix `{name}` contains NaN or Inf values.",
                    location=name,
                )
            )
            continue

        max_possible = min(arr.shape)
        if max_possible == 0:
            findings.append(
                Finding(
                    code="EMPTY_MATRIX",
                    severity="P0",
                    message=f"Matrix `{name}` has zero dimension {arr.shape}.",
                    location=name,
                )
            )
            continue

        s = np.linalg.svd(arr, compute_uv=False)
        s_max = float(s[0]) if s.size else 0.0
        if s_max == 0.0:
            num_rank = 0
            eff_rank = 0.0
        else:
            num_rank = int(np.sum(s > rtol * s_max))
            p = s / float(np.sum(s))
            p = p[p > 0.0]
            entropy = float(-np.sum(p * np.log(p)))
            eff_rank = math.exp(entropy)

        rank_ratio = num_rank / max_possible
        eff_ratio = eff_rank / max_possible
        min_observed_ratio = min(min_observed_ratio, rank_ratio)

        metrics[f"{name}.rank"] = num_rank
        metrics[f"{name}.max_rank"] = max_possible
        metrics[f"{name}.effective_rank"] = round(eff_rank, 3)

        if rank_ratio < min_rank_ratio:
            findings.append(
                Finding(
                    code="RANK_COLLAPSE",
                    severity="P0",
                    message=(
                        f"Matrix `{name}` shape {arr.shape} has numerical rank {num_rank}/{max_possible} "
                        f"({rank_ratio:.1%} < {min_rank_ratio:.1%}); effective rank {eff_rank:.2f}."
                    ),
                    location=name,
                    evidence={
                        "shape": list(arr.shape),
                        "numerical_rank": num_rank,
                        "max_rank": max_possible,
                        "rank_ratio": round(rank_ratio, 4),
                        "effective_rank": round(eff_rank, 4),
                    },
                )
            )
        elif min_effective_rank_ratio is not None and eff_ratio < min_effective_rank_ratio:
            findings.append(
                Finding(
                    code="LOW_EFFECTIVE_RANK",
                    severity="P1",
                    message=(
                        f"Matrix `{name}` effective rank {eff_rank:.2f}/{max_possible} "
                        f"({eff_ratio:.1%} < {min_effective_rank_ratio:.1%})."
                    ),
                    location=name,
                    evidence={
                        "effective_rank": round(eff_rank, 4),
                        "effective_rank_ratio": round(eff_ratio, 4),
                    },
                )
            )

    metrics["min_rank_ratio"] = round(min_observed_ratio, 4) if matrices else None
    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="tensor_math.rank",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics=metrics,
        findings=findings,
        duration_ms=duration_ms,
    )


def _make_noncontiguous_variants(arr: np.ndarray) -> dict[str, np.ndarray]:
    """Construct mathematically equal arrays with distinct memory strides."""
    variants: dict[str, np.ndarray] = {"contiguous_c": np.ascontiguousarray(arr)}
    if arr.ndim >= 2:
        # Fortran-ordered (column-major) view with identical logical values and shape.
        variants["fortran_order"] = np.asfortranarray(arr)
        # Double-transpose from a transposed contiguous buffer: logical values identical, non-unit last stride.
        transposed_buf = np.ascontiguousarray(np.swapaxes(arr, -2, -1))
        variants["transposed_view"] = np.swapaxes(transposed_buf, -2, -1)
    # Strided slice view (step 2 along axis 0).
    if arr.ndim >= 1 and arr.shape[0] >= 1:
        padded = np.empty((arr.shape[0] * 2,) + arr.shape[1:], dtype=arr.dtype)
        padded[::2] = arr
        padded[1::2] = -999.0 if np.issubdtype(arr.dtype, np.floating) else 0
        variants["strided_slice"] = padded[::2]
    return variants


def check_stride_parity(
    op_fn: Callable[..., Any],
    reference_fn: Callable[..., Any],
    sample_inputs: tuple[np.ndarray, ...],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> CheckReport:
    """Verify `op_fn` matches `reference_fn` across contiguous, Fortran, transposed, and strided views.

    Catches kernels (grouped GEMM, Triton, C/FFI wrappers) that silently assume unit inner
    stride or row-major layout and read wrong offsets when passed transposed/strided tensors.
    """
    t0 = time.perf_counter()
    findings: list[Finding] = []
    ref_out = _to_numpy(reference_fn(*sample_inputs)).astype(np.float64, copy=False)

    variant_sets = [_make_noncontiguous_variants(_to_numpy(x)) for x in sample_inputs]
    layout_names = list(variant_sets[0].keys())
    cases_run = 0
    max_abs_err = 0.0

    for layout in layout_names:
        args = tuple(vset.get(layout, vset["contiguous_c"]) for vset in variant_sets)
        cases_run += 1
        try:
            got = _to_numpy(op_fn(*args)).astype(np.float64, copy=False)
        except Exception as exc:  # noqa: BLE001
            findings.append(
                Finding(
                    code="STRIDE_OP_EXCEPTION",
                    severity="P0",
                    message=f"op_fn raised {type(exc).__name__} on layout `{layout}`: {exc}",
                    location=layout,
                )
            )
            continue

        if got.shape != ref_out.shape:
            findings.append(
                Finding(
                    code="STRIDE_SHAPE_MISMATCH",
                    severity="P0",
                    message=f"Layout `{layout}` returned shape {got.shape}, expected {ref_out.shape}.",
                    location=layout,
                )
            )
            continue

        if not np.isfinite(got).all():
            findings.append(
                Finding(
                    code="STRIDE_NON_FINITE",
                    severity="P0",
                    message=f"Layout `{layout}` produced NaN/Inf outputs.",
                    location=layout,
                )
            )
            continue

        abs_err = float(np.max(np.abs(got - ref_out))) if got.size else 0.0
        max_abs_err = max(max_abs_err, abs_err)
        if not np.allclose(got, ref_out, atol=atol, rtol=rtol):
            findings.append(
                Finding(
                    code="STRIDE_VALUE_MISMATCH",
                    severity="P0",
                    message=(
                        f"Layout `{layout}` diverged from reference: max_abs_err={abs_err:.3e} "
                        f"(atol={atol:.1e}, rtol={rtol:.1e})."
                    ),
                    location=layout,
                    evidence={
                        "layout": layout,
                        "max_abs_err": round(abs_err, 6),
                        "input_strides": [list(a.strides) for a in args],
                    },
                )
            )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="tensor_math.stride_parity",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "layouts_checked": cases_run,
            "max_abs_err": round(max_abs_err, 6),
            "findings": len(findings),
        },
        findings=findings,
        duration_ms=duration_ms,
    )
