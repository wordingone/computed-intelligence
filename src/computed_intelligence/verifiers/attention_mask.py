"""Causal attention future-leakage and padding-invariance verifiers."""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

import torch

from computed_intelligence.types import CheckReport, CheckStatus, Finding

_INTEGER_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _err_report(
    name: str, code: str, message: str, location: str, metrics: dict[str, Any], t0: float
) -> CheckReport:
    return CheckReport(
        name=name,
        status=CheckStatus.FAIL,
        metrics=metrics,
        findings=[Finding(code=code, severity="P0", message=message, location=location)],
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def _perturbed_token_ids(
    base_slice: torch.Tensor, *, vocab_size: int | None, avoid_id: int | None = None
) -> torch.Tensor:
    max_observed = int(base_slice.max().item()) if base_slice.numel() else 0
    mod = max(vocab_size if vocab_size is not None else max(max_observed + 4, 16), 3)
    shifted = (base_slice + 1) % mod
    same = shifted == base_slice
    if same.any():
        shifted = torch.where(same, (shifted + 1) % mod, shifted)
    if avoid_id is not None:
        hit_avoid = shifted == avoid_id
        if hit_avoid.any():
            alt = (shifted + 1) % mod
            alt = torch.where(alt == base_slice, (alt + 1) % mod, alt)
            shifted = torch.where(hit_avoid, alt, shifted)
    return shifted


def _call_no_grad(fn: Callable[..., torch.Tensor], *args: Any) -> torch.Tensor:
    with torch.no_grad():
        return fn(*args)


def check_causal_leak(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    input_ids: torch.Tensor,
    *,
    vocab_size: int | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> CheckReport:
    """Verify altering suffix tokens `t >= split` never changes prefix outputs `t < split`."""
    t0 = time.perf_counter()
    if input_ids.ndim != 2 or input_ids.dtype not in _INTEGER_DTYPES:
        return _err_report(
            "attention.causal",
            "INVALID_ATTENTION_INPUT",
            f"Expected 2D integer input_ids (batch, seq_len), got shape {tuple(input_ids.shape)} {input_ids.dtype}.",
            "input_ids",
            {"shape": list(input_ids.shape)},
            t0,
        )
    batch, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if batch < 1 or seq_len < 2:
        return _err_report(
            "attention.causal",
            "INVALID_ATTENTION_INPUT",
            f"Expected batch >= 1 and seq_len >= 2, got {(batch, seq_len)}.",
            "input_ids",
            {"batch": batch, "seq_len": seq_len},
            t0,
        )
    if vocab_size is not None and vocab_size < 2:
        return _err_report(
            "attention.causal",
            "INVALID_ATTENTION_INPUT",
            f"Expected vocab_size >= 2, got {vocab_size}.",
            "vocab_size",
            {"vocab_size": vocab_size},
            t0,
        )

    base = _call_no_grad(forward_fn, input_ids)
    if not isinstance(base, torch.Tensor) or base.ndim != 3 or tuple(base.shape[:2]) != (batch, seq_len):
        got = tuple(base.shape) if isinstance(base, torch.Tensor) else type(base).__name__
        return _err_report(
            "attention.causal",
            "INVALID_ATTENTION_OUTPUT",
            f"Expected 3D output tensor (batch, seq_len, dim) with prefix {(batch, seq_len)}, got {got}.",
            "forward_fn(input_ids)",
            {"expected_prefix": [batch, seq_len]},
            t0,
        )
    if not torch.isfinite(base).all():
        return _err_report(
            "attention.causal",
            "ATTENTION_NONFINITE",
            "Baseline forward output contains NaN or Inf.",
            "forward_fn(input_ids)",
            {"shape": list(base.shape)},
            t0,
        )

    splits = sorted({max(1, seq_len // 2), seq_len - 1})
    worst_prefix_diff = 0.0
    worst_split = splits[0]
    first_leak_pos: int | None = None
    min_suffix_diff = float("inf")

    for split in splits:
        perturbed = input_ids.clone()
        perturbed[:, split:] = _perturbed_token_ids(input_ids[:, split:], vocab_size=vocab_size)
        pert_out = _call_no_grad(forward_fn, perturbed)
        if not isinstance(pert_out, torch.Tensor) or pert_out.shape != base.shape:
            return _err_report(
                "attention.causal",
                "INVALID_ATTENTION_OUTPUT",
                f"Perturbed output shape mismatch at split={split}.",
                f"split={split}",
                {"split": split},
                t0,
            )
        if not torch.isfinite(pert_out).all():
            return _err_report(
                "attention.causal",
                "ATTENTION_NONFINITE",
                f"Perturbed output contains NaN or Inf at split={split}.",
                f"split={split}",
                {"split": split},
                t0,
            )

        prefix_diff = (base[:, :split] - pert_out[:, :split]).abs()
        pos_max = prefix_diff.amax(dim=(0, 2))
        max_pdiff = float(pos_max.max().item())
        prefix_scale = float(base[:, :split].abs().max().item())
        limit = atol + rtol * prefix_scale
        if max_pdiff > worst_prefix_diff:
            worst_prefix_diff = max_pdiff
            worst_split = split
        if max_pdiff > limit and first_leak_pos is None:
            leaking = torch.nonzero(pos_max > limit, as_tuple=False).flatten()
            if leaking.numel():
                first_leak_pos = int(leaking[0].item())

        suffix_diff = float((base[:, split:] - pert_out[:, split:]).abs().max().item())
        min_suffix_diff = min(min_suffix_diff, suffix_diff)

    findings: list[Finding] = []
    threshold = atol + rtol * float(base.abs().max().item())
    if first_leak_pos is not None or worst_prefix_diff > threshold:
        findings.append(
            Finding(
                code="CAUSAL_FUTURE_LEAK",
                severity="P0",
                message=(
                    f"Perturbing suffix tokens t >= {worst_split} altered prefix position "
                    f"{first_leak_pos if first_leak_pos is not None else 0} by {worst_prefix_diff:.6g} "
                    f"(limit {threshold:.6g})."
                ),
                location=f"split={worst_split}",
                evidence={
                    "max_prefix_diff": worst_prefix_diff,
                    "worst_split": worst_split,
                    "first_leaking_pos": first_leak_pos,
                    "threshold": threshold,
                },
            )
        )
    if min_suffix_diff == 0.0:
        findings.append(
            Finding(
                code="CONSTANT_ATTENTION_OUTPUT",
                severity="P0",
                message="Model outputs did not change at perturbed suffix positions (dead or constant forward).",
                location="forward_fn(perturbed_ids)",
                evidence={"min_suffix_diff": min_suffix_diff},
            )
        )

    return CheckReport(
        name="attention.causal",
        status=CheckStatus.FAIL if findings else CheckStatus.PASS,
        metrics={
            "max_prefix_diff": worst_prefix_diff,
            "min_suffix_diff": min_suffix_diff,
            "worst_split": worst_split,
            "first_leaking_pos": first_leak_pos,
        },
        findings=findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def check_padding_invariance(
    forward_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    input_ids: torch.Tensor,
    *,
    pad_token_id: int = 0,
    pad_lengths: tuple[int, ...] = (2, 4),
    side: str = "left",
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> CheckReport:
    """Verify left or right padding with attention_mask=0 leaves non-pad outputs invariant."""
    t0 = time.perf_counter()
    if input_ids.ndim != 2 or input_ids.dtype not in _INTEGER_DTYPES:
        return _err_report(
            "attention.padding",
            "INVALID_ATTENTION_INPUT",
            f"Expected 2D integer input_ids (batch, seq_len), got shape {tuple(input_ids.shape)} {input_ids.dtype}.",
            "input_ids",
            {"shape": list(input_ids.shape)},
            t0,
        )
    batch, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if batch < 1 or seq_len < 1 or side not in ("left", "right") or not pad_lengths or any(p < 1 for p in pad_lengths):
        return _err_report(
            "attention.padding",
            "INVALID_ATTENTION_INPUT",
            f"Invalid arguments: batch={batch}, seq_len={seq_len}, side={side!r}, pad_lengths={pad_lengths}.",
            "inputs",
            {"batch": batch, "seq_len": seq_len, "side": side, "pad_lengths": list(pad_lengths)},
            t0,
        )

    base_mask = torch.ones_like(input_ids, dtype=torch.long)
    base = _call_no_grad(forward_fn, input_ids, base_mask)
    if not isinstance(base, torch.Tensor) or base.ndim != 3 or tuple(base.shape[:2]) != (batch, seq_len):
        got = tuple(base.shape) if isinstance(base, torch.Tensor) else type(base).__name__
        return _err_report(
            "attention.padding",
            "INVALID_ATTENTION_OUTPUT",
            f"Expected 3D baseline output (batch, seq_len, dim) with prefix {(batch, seq_len)}, got {got}.",
            "forward_fn(input_ids, mask)",
            {"expected_prefix": [batch, seq_len]},
            t0,
        )
    if not torch.isfinite(base).all():
        return _err_report(
            "attention.padding",
            "ATTENTION_NONFINITE",
            "Unpadded baseline output contains NaN or Inf.",
            "forward_fn(input_ids, mask)",
            {"shape": list(base.shape)},
            t0,
        )

    threshold = atol + rtol * float(base.abs().max().item())
    worst_diff = 0.0
    worst_pad_len = pad_lengths[0]
    pad_value_leak_diff = 0.0

    for pad_len in pad_lengths:
        for fill_id in (pad_token_id, pad_token_id + 1):
            pad_ids = torch.full((batch, pad_len), fill_id, dtype=input_ids.dtype, device=input_ids.device)
            pad_zeros = torch.zeros((batch, pad_len), dtype=torch.long, device=input_ids.device)
            if side == "left":
                ids_pad = torch.cat([pad_ids, input_ids], dim=1)
                mask_pad = torch.cat([pad_zeros, base_mask], dim=1)
            else:
                ids_pad = torch.cat([input_ids, pad_ids], dim=1)
                mask_pad = torch.cat([base_mask, pad_zeros], dim=1)

            out_pad = _call_no_grad(forward_fn, ids_pad, mask_pad)
            if (
                not isinstance(out_pad, torch.Tensor)
                or out_pad.ndim != 3
                or tuple(out_pad.shape[:2]) != (batch, seq_len + pad_len)
                or out_pad.shape[2] != base.shape[2]
            ):
                return _err_report(
                    "attention.padding",
                    "INVALID_ATTENTION_OUTPUT",
                    f"Padded output shape mismatch at pad_len={pad_len}.",
                    f"pad_len={pad_len}",
                    {"pad_len": pad_len},
                    t0,
                )
            if not torch.isfinite(out_pad).all():
                return _err_report(
                    "attention.padding",
                    "ATTENTION_NONFINITE",
                    f"Padded output contains NaN or Inf at pad_len={pad_len}.",
                    f"pad_len={pad_len}",
                    {"pad_len": pad_len},
                    t0,
                )

            real_out = out_pad[:, pad_len:] if side == "left" else out_pad[:, :seq_len]
            diff = float((real_out - base).abs().max().item())
            if diff > worst_diff:
                worst_diff = diff
                worst_pad_len = pad_len
            if fill_id != pad_token_id and diff > pad_value_leak_diff:
                pad_value_leak_diff = diff

    findings: list[Finding] = []
    if worst_diff > threshold:
        findings.append(
            Finding(
                code="PADDING_MASK_LEAK",
                severity="P0",
                message=(
                    f"{side}-padding by {worst_pad_len} masked token(s) drifted real-token outputs by "
                    f"{worst_diff:.6g} (limit {threshold:.6g})."
                ),
                location=f"side={side}, pad_len={worst_pad_len}",
                evidence={
                    "max_pad_diff": worst_diff,
                    "pad_value_leak_diff": pad_value_leak_diff,
                    "side": side,
                    "worst_pad_len": worst_pad_len,
                    "threshold": threshold,
                },
            )
        )

    return CheckReport(
        name="attention.padding",
        status=CheckStatus.FAIL if findings else CheckStatus.PASS,
        metrics={
            "max_pad_diff": worst_diff,
            "pad_value_leak_diff": pad_value_leak_diff,
            "side": side,
            "worst_pad_len": worst_pad_len,
        },
        findings=findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
