"""FP8 (e4m3) dynamic-scale numerics and quantized-weight cache verifiers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import time
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from computed_intelligence.types import CheckReport, CheckStatus, Finding

E4M3_MAX = 448.0


def _reconstruct(result: Any) -> torch.Tensor:
    """Turn a quantizer return value into a float32 reconstruction.

    Accepted forms: ``(quantized, dequant_scale)`` where ``x ~= quantized * dequant_scale``,
    or a single tensor that already approximates ``x``.
    """
    if isinstance(result, (tuple, list)):
        if len(result) < 2:
            raise ValueError("quantizer tuple must be (quantized, dequant_scale, ...)")
        quantized, scale = result[0], result[1]
        return quantized.float() * torch.as_tensor(scale).float()
    if isinstance(result, torch.Tensor):
        return result.float()
    raise TypeError(f"quantizer returned unsupported type {type(result).__name__}")


def _probe_tensor(dtype: torch.dtype, amax: float) -> torch.Tensor:
    """Deterministic 8x8 probe: exact zeros alongside a signed spread whose |max| is ``amax``."""
    base = torch.linspace(-1.0, 1.0, 64, dtype=torch.float32).reshape(8, 8)
    base[0, :4] = 0.0
    base[7, 7] = 1.0
    return (base * amax).to(dtype)


def _rel_err(approx: torch.Tensor, ref: torch.Tensor) -> float:
    ref32 = ref.float()
    denom = float(ref32.abs().max())
    if denom == 0.0:
        return float(approx.abs().max())
    return float((approx - ref32).abs().max()) / denom


def check_fp8_scale_stability(
    quantize_fn: Callable[[torch.Tensor], Any],
    *,
    dtypes: Sequence[torch.dtype] = (torch.float16, torch.bfloat16),
    scales: Sequence[float] = (1e-4, 1e-3, 1e-2, 1.0, 1e2),
    max_rel_err: float = 0.25,
) -> CheckReport:
    """Sweep a per-tensor e4m3 quantizer across dtypes and dynamic ranges.

    A dynamic scale is ``448 / amax``. Computing or storing that factor in float16 overflows to
    ``inf`` once ``amax < 448 / 65504 ~= 6.8e-3``; zeros then become ``0 * inf = NaN`` and every
    nonzero saturates. Flags ``FP8_SCALE_OVERFLOW_NAN`` for any non-finite reconstruction and
    ``FP8_DEQUANT_DRIFT`` when the max error relative to ``amax`` exceeds ``max_rel_err``.
    """
    t0 = time.perf_counter()
    findings: list[Finding] = []
    grid: dict[str, Any] = {}
    worst = 0.0

    for dtype in dtypes:
        dname = str(dtype).replace("torch.", "")
        for amax in scales:
            key = f"{dname}@{amax:g}"
            x = _probe_tensor(dtype, amax)
            try:
                recon = _reconstruct(quantize_fn(x))
            except Exception as exc:  # noqa: BLE001 - surfaced as a finding, never swallowed
                findings.append(
                    Finding(
                        code="FP8_QUANTIZE_ERROR",
                        severity="P0",
                        message=f"quantize_fn raised on {key}: {type(exc).__name__}: {exc}",
                        location=key,
                    )
                )
                grid[key] = "error"
                continue

            if recon.shape != x.shape:
                findings.append(
                    Finding(
                        code="FP8_QUANTIZE_ERROR",
                        severity="P0",
                        message=f"reconstruction shape {tuple(recon.shape)} != input {tuple(x.shape)} on {key}",
                        location=key,
                    )
                )
                grid[key] = "shape"
                continue

            non_finite = int((~torch.isfinite(recon)).sum())
            if non_finite:
                grid[key] = f"non_finite={non_finite}"
                findings.append(
                    Finding(
                        code="FP8_SCALE_OVERFLOW_NAN",
                        severity="P0",
                        message=(
                            f"{non_finite}/{recon.numel()} reconstructed values are NaN/Inf for "
                            f"{dname} input with amax={amax:g} (scale factor overflow)."
                        ),
                        location=key,
                        evidence={"dtype": dname, "amax": amax, "non_finite": non_finite},
                    )
                )
                continue

            err = _rel_err(recon, x)
            worst = max(worst, err)
            grid[key] = round(err, 6)
            if err > max_rel_err:
                findings.append(
                    Finding(
                        code="FP8_DEQUANT_DRIFT",
                        severity="P0",
                        message=(
                            f"Dequantized error {err:.3e} relative to amax exceeds {max_rel_err:g} "
                            f"for {dname} input with amax={amax:g}."
                        ),
                        location=key,
                        evidence={"dtype": dname, "amax": amax, "rel_err": err},
                    )
                )

    return CheckReport(
        name="fp8_numerics.scale_stability",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={"max_rel_err_seen": round(worst, 6), "threshold": max_rel_err, "grid": grid},
        findings=findings,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


def check_quant_cache_aliasing(
    quantize_weight_fn: Callable[[torch.Tensor], Any],
    *,
    iterations: int = 128,
    shape: tuple[int, int] = (8, 8),
    max_rel_err: float = 0.125,
) -> CheckReport:
    """Stress a memoizing weight quantizer for stale entries.

    Alias leg: fresh same-shape tensors with distinct contents are allocated and freed in a loop.
    CPython reuses object addresses, so a cache keyed on ``id()`` without holding the source
    tensor hands a new tensor the previous occupant's bytes (``STALE_QUANT_CACHE_ALIAS``).

    Mutation leg: one tensor is quantized, mutated in place, and quantized again. A cache that
    ignores the tensor version counter returns the pre-mutation bytes
    (``STALE_QUANT_CACHE_MUTATION``).
    """
    if iterations < 2:
        raise ValueError("iterations must be >= 2")
    t0 = time.perf_counter()
    findings: list[Finding] = []

    seen_ids: set[int] = set()
    id_reuse = 0
    alias_stale = 0
    alias_stale_on_reuse = 0
    first_alias: dict[str, Any] = {}
    base = torch.linspace(0.25, 1.0, shape[0] * shape[1], dtype=torch.float32).reshape(shape)

    for i in range(iterations):
        w = torch.full(shape, float(i % 13 + 1), dtype=torch.float32)
        w.mul_(base)
        ident = id(w)
        reused = ident in seen_ids
        seen_ids.add(ident)
        id_reuse += int(reused)
        recon = _reconstruct(quantize_weight_fn(w))
        err = _rel_err(recon, w)
        if err > max_rel_err:
            alias_stale += 1
            alias_stale_on_reuse += int(reused)
            if not first_alias:
                first_alias = {"iteration": i, "rel_err": err, "id_reused": reused}
        del recon
        del w

    if alias_stale:
        findings.append(
            Finding(
                code="STALE_QUANT_CACHE_ALIAS",
                severity="P0",
                message=(
                    f"{alias_stale}/{iterations} freshly allocated tensors received another "
                    f"tensor's quantized bytes ({alias_stale_on_reuse} on a reused object id)."
                ),
                location="alias_leg",
                evidence=first_alias,
            )
        )

    mutation_stale = 0
    mutation_rounds = 4
    w = (base * 2.0).clone()
    _reconstruct(quantize_weight_fn(w))
    for r in range(mutation_rounds):
        with torch.no_grad():
            w.mul_(3.0 + r)
        recon = _reconstruct(quantize_weight_fn(w))
        if _rel_err(recon, w) > max_rel_err:
            mutation_stale += 1
    if mutation_stale:
        findings.append(
            Finding(
                code="STALE_QUANT_CACHE_MUTATION",
                severity="P0",
                message=(
                    f"{mutation_stale}/{mutation_rounds} in-place weight updates were served "
                    "pre-update quantized bytes (version counter not checked)."
                ),
                location="mutation_leg",
                evidence={"stale_rounds": mutation_stale},
            )
        )

    return CheckReport(
        name="fp8_numerics.quant_cache_aliasing",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "iterations": iterations,
            "id_reuse_events": id_reuse,
            "alias_stale": alias_stale,
            "mutation_stale": mutation_stale,
        },
        findings=findings,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _describe_operand_dtype(op: Any) -> str:
    return str(op.dtype).replace("torch.", "") if isinstance(op, torch.Tensor) else type(op).__name__


def _is_half_tensor_arg(op: Any) -> bool:
    return isinstance(op, torch.Tensor) and op.dtype == torch.float16 and op.ndim >= 1


def _is_scalar_promotion_arg(op: Any) -> bool:
    if isinstance(op, float):
        return True
    return (
        isinstance(op, torch.Tensor)
        and op.ndim == 0
        and op.dtype in (torch.float16, torch.float32, torch.float64)
    )


class _HalfScalarOpmathTracer(TorchDispatchMode):
    """Intercept aten mul/div ops that keep float16 output against 0-d or Python scalars."""

    def __init__(self) -> None:
        super().__init__()
        self.hits: list[dict[str, Any]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
        out = func(*args, **(kwargs or {}))
        packet = getattr(func, "overloadpacket", None)
        if (
            packet in (torch.ops.aten.mul, torch.ops.aten.div)
            and isinstance(out, torch.Tensor)
            and out.dtype == torch.float16
            and len(args) >= 2
        ):
            a, b = args[0], args[1]
            if (_is_half_tensor_arg(a) and _is_scalar_promotion_arg(b)) or (
                _is_half_tensor_arg(b) and _is_scalar_promotion_arg(a)
            ):
                self.hits.append(
                    {
                        "op": str(func),
                        "arg_dtypes": [_describe_operand_dtype(a), _describe_operand_dtype(b)],
                        "out_dtype": "float16",
                    }
                )
        return out


def check_fp8_mul_opmath(
    quantize_fn: Callable[[torch.Tensor], Any],
    *,
    scales: Sequence[float] = (1e-4, 1e-2, 1.0),
) -> CheckReport:
    """Detect implicit float16 scalar promotion in quantization arithmetic.

    Under PyTorch eager promotion, ``float16_tensor * float32_0d_scalar`` (or
    ``float16_tensor * python_float``) silently executes in ``float16`` rather than promoting to
    ``float32``. Intercepts ``aten.mul``/``aten.div`` via ``TorchDispatchMode`` so the bug is
    caught deterministically even at unit scale before overflow occurs, while leaving
    ``bfloat16``-preserving quantizers unpenalized unless they produce non-finite outputs.
    """
    t0 = time.perf_counter()
    findings: list[Finding] = []
    total_hits = 0

    for amax in scales:
        key = f"float16@{amax:g}"
        x = _probe_tensor(torch.float16, amax)
        try:
            with _HalfScalarOpmathTracer() as tracer:
                result = quantize_fn(x)
        except Exception as exc:  # noqa: BLE001 - surfaced as a finding, never swallowed
            findings.append(
                Finding(
                    code="FP8_QUANTIZE_ERROR",
                    severity="P0",
                    message=f"quantize_fn raised on {key}: {type(exc).__name__}: {exc}",
                    location=key,
                )
            )
            continue

        if tracer.hits:
            total_hits += len(tracer.hits)
            findings.append(
                Finding(
                    code="FP16_SCALAR_DOWNCAST_OPMATH",
                    severity="P0",
                    message=(
                        f"{len(tracer.hits)} float16 scalar multiply/divide op(s) stayed in float16 "
                        f"on {key} without upcasting to float32."
                    ),
                    location=key,
                    evidence={"dtype": "float16", "amax": amax, "hits": tracer.hits[:4]},
                )
            )

        try:
            recon = _reconstruct(result)
        except Exception as exc:  # noqa: BLE001 - surfaced as a finding, never swallowed
            findings.append(
                Finding(
                    code="FP8_QUANTIZE_ERROR",
                    severity="P0",
                    message=f"reconstruction failed on {key}: {type(exc).__name__}: {exc}",
                    location=key,
                )
            )
            continue

        non_finite = int((~torch.isfinite(recon)).sum())
        if non_finite:
            findings.append(
                Finding(
                    code="FP8_SCALE_OVERFLOW_NAN",
                    severity="P0",
                    message=f"{non_finite}/{recon.numel()} reconstructed values are NaN/Inf on {key}.",
                    location=key,
                    evidence={"dtype": "float16", "amax": amax, "non_finite": non_finite},
                )
            )

    bf16_key = "bfloat16@0.0001"
    x_bf16 = _probe_tensor(torch.bfloat16, 1e-4)
    try:
        recon_bf16 = _reconstruct(quantize_fn(x_bf16))
        non_finite_bf16 = int((~torch.isfinite(recon_bf16)).sum())
        if non_finite_bf16:
            findings.append(
                Finding(
                    code="FP8_SCALE_OVERFLOW_NAN",
                    severity="P0",
                    message=f"{non_finite_bf16}/{recon_bf16.numel()} reconstructed values are NaN/Inf on {bf16_key}.",
                    location=bf16_key,
                    evidence={"dtype": "bfloat16", "amax": 1e-4, "non_finite": non_finite_bf16},
                )
            )
    except Exception as exc:  # noqa: BLE001 - surfaced as a finding, never swallowed
        findings.append(
            Finding(
                code="FP8_QUANTIZE_ERROR",
                severity="P0",
                message=f"quantize_fn raised on {bf16_key}: {type(exc).__name__}: {exc}",
                location=bf16_key,
            )
        )

    return CheckReport(
        name="fp8_numerics.mul_opmath",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={"scales_checked": list(scales), "downcast_ops_detected": total_hits},
        findings=findings,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
