"""Causal alignment, split leakage, and trained-vs-untrained eval-arm verifiers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import hashlib
import time
from typing import Any

import numpy as np

from computed_intelligence.types import CheckReport, CheckStatus, Finding


def _linear_r2(x: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> float:
    """Closed-form ridge-regularized R^2 predicting y from x (with bias)."""
    n = x.shape[0]
    if n < 3:
        return 0.0
    x2 = x.reshape(n, -1).astype(np.float64, copy=False)
    y2 = y.reshape(n, -1).astype(np.float64, copy=False)
    design = np.concatenate([x2, np.ones((n, 1), dtype=np.float64)], axis=1)
    gram = design.T @ design + ridge * np.eye(design.shape[1], dtype=np.float64)
    w = np.linalg.solve(gram, design.T @ y2)
    pred = design @ w
    ss_res = float(np.sum((y2 - pred) ** 2))
    ss_tot = float(np.sum((y2 - np.mean(y2, axis=0, keepdims=True)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return max(0.0, 1.0 - ss_res / ss_tot)


def check_causal_alignment(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    expected_lag: int = 0,
    max_lag: int = 2,
    min_advantage: float = 0.15,
) -> CheckReport:
    """Verify temporal alignment between features X_t and targets Y_t across lags.

    For lag `k`, measures predictive R^2 of `features[..., t - k, :] -> targets[..., t, :]`.
    - `expected_lag = 0` means `features[t]` should best predict `targets[t]`.
    - If a dataset accidentally aligned `a_{t-1}` with `s_t` (off-by-one shift), lag `+1` or `-1`
      dominates `expected_lag` by more than `min_advantage`.
    - If future information leaked (`k < 0` dominates), flags `FUTURE_LEAKAGE`.
    """
    t0 = time.perf_counter()
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, :, :]
    if y.ndim == 1:
        y = y[None, :, None]
    elif y.ndim == 2:
        if y.shape[:2] == x.shape[:2]:
            y = y[:, :, None]
        else:
            y = y[None, :, :]

    findings: list[Finding] = []
    if x.shape[:2] != y.shape[:2]:
        findings.append(
            Finding(
                code="CAUSAL_SHAPE_MISMATCH",
                severity="P0",
                message=f"Batch/time dimensions differ: features {x.shape[:2]} vs targets {y.shape[:2]}.",
            )
        )
        return CheckReport(
            name="causal_eval.alignment",
            status=CheckStatus.FAIL,
            metrics={},
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    seq_len = x.shape[1]
    lag_scores: dict[int, float] = {}
    for lag in range(-max_lag, max_lag + 1):
        # Match X[t - lag] -> Y[t]
        t_start = max(0, lag)
        t_end = min(seq_len, seq_len + lag)
        if t_end - t_start < 2:
            continue
        x_slice = x[:, t_start - lag : t_end - lag, :].reshape(-1, x.shape[-1])
        y_slice = y[:, t_start:t_end, :].reshape(-1, y.shape[-1])
        lag_scores[lag] = round(_linear_r2(x_slice, y_slice), 4)

    expected_r2 = lag_scores.get(expected_lag, 0.0)
    best_lag = max(lag_scores, key=lambda k: lag_scores[k])
    best_r2 = lag_scores[best_lag]

    if best_lag != expected_lag and (best_r2 - expected_r2) >= min_advantage:
        code = "FUTURE_LEAKAGE" if best_lag < expected_lag else "CAUSAL_SHIFT_MISMATCH"
        findings.append(
            Finding(
                code=code,
                severity="P0",
                message=(
                    f"Peak predictability occurs at lag {best_lag} (R^2={best_r2:.3f}) rather than "
                    f"expected lag {expected_lag} (R^2={expected_r2:.3f}; delta={best_r2 - expected_r2:.3f})."
                ),
                evidence={
                    "expected_lag": expected_lag,
                    "best_lag": best_lag,
                    "lag_scores": lag_scores,
                },
            )
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="causal_eval.alignment",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "expected_lag": expected_lag,
            "best_lag": best_lag,
            "expected_r2": expected_r2,
            "best_r2": best_r2,
            "lag_scores": lag_scores,
        },
        findings=findings,
        duration_ms=duration_ms,
    )


def _normalize_record(rec: Any) -> str:
    if isinstance(rec, bytes):
        text = rec.decode("utf-8", errors="replace")
    else:
        text = str(rec)
    return " ".join(text.strip().lower().split())


def check_split_leakage(
    train_records: Sequence[Any],
    eval_records: Sequence[Any],
    *,
    max_exact_overlap: int = 0,
    ngram_size: int | None = None,
    max_ngram_overlap_rate: float = 0.05,
) -> CheckReport:
    """Detect exact duplicate or n-gram leakage between training and evaluation splits."""
    t0 = time.perf_counter()
    findings: list[Finding] = []

    train_norm = [_normalize_record(r) for r in train_records]
    eval_norm = [_normalize_record(r) for r in eval_records]

    train_hashes = {hashlib.sha256(s.encode("utf-8")).hexdigest() for s in train_norm}
    exact_hits = [
        idx
        for idx, s in enumerate(eval_norm)
        if hashlib.sha256(s.encode("utf-8")).hexdigest() in train_hashes
    ]
    if len(exact_hits) > max_exact_overlap:
        findings.append(
            Finding(
                code="EXACT_SPLIT_LEAKAGE",
                severity="P0",
                message=(
                    f"Found {len(exact_hits)}/{len(eval_norm)} eval records appearing verbatim in train "
                    f"(allowed <= {max_exact_overlap})."
                ),
                evidence={"sample_eval_indices": exact_hits[:10], "overlap_count": len(exact_hits)},
            )
        )

    ngram_rate = 0.0
    if ngram_size is not None and ngram_size > 0 and eval_norm:
        train_ngrams: set[tuple[str, ...]] = set()
        for s in train_norm:
            toks = s.split()
            for i in range(max(0, len(toks) - ngram_size + 1)):
                train_ngrams.add(tuple(toks[i : i + ngram_size]))
        contaminated = 0
        for s in eval_norm:
            toks = s.split()
            grams = [tuple(toks[i : i + ngram_size]) for i in range(max(0, len(toks) - ngram_size + 1))]
            if grams and any(g in train_ngrams for g in grams):
                contaminated += 1
        ngram_rate = contaminated / len(eval_norm)
        if ngram_rate > max_ngram_overlap_rate:
            findings.append(
                Finding(
                    code="NGRAM_SPLIT_LEAKAGE",
                    severity="P1",
                    message=(
                        f"{contaminated}/{len(eval_norm)} ({ngram_rate:.1%}) eval records share a "
                        f"{ngram_size}-gram with train (threshold {max_ngram_overlap_rate:.1%})."
                    ),
                    evidence={"ngram_size": ngram_size, "ngram_overlap_rate": round(ngram_rate, 4)},
                )
            )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="causal_eval.split_leakage",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "train_count": len(train_norm),
            "eval_count": len(eval_norm),
            "exact_overlap": len(exact_hits),
            "ngram_overlap_rate": round(ngram_rate, 4),
        },
        findings=findings,
        duration_ms=duration_ms,
    )


def check_eval_uses_trained_weights(
    eval_fn: Callable[[Any], Any],
    trained_weights: Any,
    reference_weights: Any,
    *,
    min_output_delta: float = 1e-4,
    deterministic_repeats: int = 2,
) -> CheckReport:
    """Verify an evaluation arm is deterministic and actually depends on trained weights.

    Catches two silent failure modes:
    1. Eval ignores trained weights (uses an untrained head, hardcoded baseline, or wrong checkpoint),
       producing identical output for `trained_weights` and `reference_weights`.
    2. Eval calls unseeded randomness (`randint` / stochastic fallback) instead of the model,
       producing different outputs across repeated calls with identical weights.
    """
    t0 = time.perf_counter()
    findings: list[Finding] = []

    repeats = max(2, deterministic_repeats)
    trained_runs = [np.asarray(eval_fn(trained_weights), dtype=np.float64) for _ in range(repeats)]
    repeat_drift = max(float(np.max(np.abs(r - trained_runs[0]))) for r in trained_runs[1:])
    if repeat_drift > 1e-6:
        findings.append(
            Finding(
                code="STOCHASTIC_EVAL_BYPASS",
                severity="P0",
                message=(
                    f"Repeated eval calls on identical weights diverged by {repeat_drift:.3e} "
                    "(eval may be calling unseeded randomness instead of deterministic weights)."
                ),
                evidence={"repeat_max_abs_diff": round(repeat_drift, 6)},
            )
        )

    ref_out = np.asarray(eval_fn(reference_weights), dtype=np.float64)
    weight_delta = float(np.max(np.abs(trained_runs[0] - ref_out))) if ref_out.size else 0.0
    if weight_delta < min_output_delta:
        findings.append(
            Finding(
                code="UNTRAINED_EVAL_ARM",
                severity="P0",
                message=(
                    f"Eval output for trained weights matched reference/untrained weights within "
                    f"{weight_delta:.3e} (< {min_output_delta:.1e}); trained weights may not be loaded."
                ),
                evidence={"trained_vs_ref_max_abs_diff": round(weight_delta, 6)},
            )
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="causal_eval.weight_usage",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "repeat_max_abs_diff": round(repeat_drift, 6),
            "trained_vs_ref_max_abs_diff": round(weight_delta, 6),
        },
        findings=findings,
        duration_ms=duration_ms,
    )
