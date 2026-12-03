"""KV-cache prefill-vs-incremental-decode parity verifier."""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

import torch
import torch.nn.functional as F

from computed_intelligence.types import CheckReport, CheckStatus, Finding

FullForwardFn = Callable[[torch.Tensor], torch.Tensor]
StepForwardFn = Callable[[torch.Tensor, Any], tuple[torch.Tensor, Any]]


def _max_kl_divergence(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> float:
    ref_probs = F.softmax(ref_logits, dim=-1)
    ref_log_probs = F.log_softmax(ref_logits, dim=-1)
    cand_log_probs = F.log_softmax(cand_logits, dim=-1)
    kl = (ref_probs * (ref_log_probs - cand_log_probs)).sum(dim=-1)
    return float(kl.clamp_min(0.0).max().item())


def check_kv_cache_parity(
    full_forward: FullForwardFn,
    step_forward: StepForwardFn,
    token_ids: torch.Tensor,
    *,
    max_abs_tol: float = 1e-4,
    max_kl: float = 1e-4,
    prefix_len: int | None = None,
) -> CheckReport:
    """Verify full-sequence prefill logits match step-by-step and chunked KV-cache decode."""
    t0 = time.perf_counter()
    if token_ids.ndim != 2 or token_ids.shape[1] < 3:
        return CheckReport(
            name="kv_cache.parity",
            status=CheckStatus.FAIL,
            metrics={"shape": list(token_ids.shape)},
            findings=[
                Finding(
                    code="INVALID_KV_PROBE_SHAPE",
                    severity="P0",
                    message=f"Expected 2D token_ids with sequence length >= 3, got shape {tuple(token_ids.shape)}.",
                    location="token_ids",
                )
            ],
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    seq_len = int(token_ids.shape[1])
    split_pos = prefix_len if prefix_len is not None else max(1, seq_len // 2)
    split_pos = max(1, min(split_pos, seq_len - 1))

    with torch.no_grad():
        full_logits = full_forward(token_ids).float()

        inc_chunks: list[torch.Tensor] = []
        past_kv: Any = None
        for idx in range(seq_len):
            step_logits, past_kv = step_forward(token_ids[:, idx : idx + 1], past_kv)
            inc_chunks.append(step_logits.float())
        inc_logits = torch.cat(inc_chunks, dim=1)

        split_past: Any = None
        prefill_logits, split_past = step_forward(token_ids[:, :split_pos], split_past)
        split_chunks = [prefill_logits.float()]
        for idx in range(split_pos, seq_len):
            step_logits, split_past = step_forward(token_ids[:, idx : idx + 1], split_past)
            split_chunks.append(step_logits.float())
        split_logits = torch.cat(split_chunks, dim=1)

        first_probe = inc_chunks[0]
        second_probe_raw, _ = step_forward(token_ids[:, :1], None)
        second_probe = second_probe_raw.float()

    findings: list[Finding] = []
    if not (torch.isfinite(full_logits).all() and torch.isfinite(inc_logits).all() and torch.isfinite(split_logits).all() and torch.isfinite(second_probe).all()):
        findings.append(
            Finding(
                code="KV_CACHE_NONFINITE",
                severity="P0",
                message="Non-finite logits observed during KV-cache parity check.",
                location="step_forward",
            )
        )
        return CheckReport(
            name="kv_cache.parity",
            status=CheckStatus.FAIL,
            metrics={"seq_len": seq_len, "prefix_len": split_pos, "finite": False},
            findings=findings,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    state_leak_diff = float((second_probe - first_probe).abs().max().item())
    if state_leak_diff > max_abs_tol:
        findings.append(
            Finding(
                code="KV_CACHE_STATE_LEAK",
                severity="P0",
                message=(
                    f"Calling step_forward with past_kv=None produced divergent first-token logits "
                    f"after decoding (delta={state_leak_diff:.3e} > tol={max_abs_tol:.3e})."
                ),
                location="step_forward",
                evidence={"state_leak_abs_diff": round(state_leak_diff, 8)},
            )
        )

    t0_abs_diff = float((inc_logits[:, :1] - full_logits[:, :1]).abs().max().item())
    inc_tail_abs_diff = float((inc_logits[:, 1:] - full_logits[:, 1:]).abs().max().item())
    split_abs_diff = float((split_logits - full_logits).abs().max().item())
    max_abs_diff = max(t0_abs_diff, inc_tail_abs_diff, split_abs_diff)
    max_kl_div = max(
        _max_kl_divergence(full_logits, inc_logits),
        _max_kl_divergence(full_logits, split_logits),
    )

    if t0_abs_diff <= max_abs_tol and (inc_tail_abs_diff > max_abs_tol or split_abs_diff > max_abs_tol or max_kl_div > max_kl):
        findings.append(
            Finding(
                code="KV_CACHE_POSITION_DRIFT",
                severity="P0",
                message=(
                    f"Token-0 matches prefill (diff={t0_abs_diff:.3e}) but subsequent KV-cached decode steps drift "
                    f"(tail_diff={inc_tail_abs_diff:.3e}, chunk_diff={split_abs_diff:.3e}, max_kl={max_kl_div:.3e})."
                ),
                location="step_forward",
                evidence={
                    "t0_abs_diff": round(t0_abs_diff, 8),
                    "inc_tail_abs_diff": round(inc_tail_abs_diff, 8),
                    "split_abs_diff": round(split_abs_diff, 8),
                    "max_kl": round(max_kl_div, 8),
                },
            )
        )
    elif max_abs_diff > max_abs_tol or max_kl_div > max_kl:
        findings.append(
            Finding(
                code="KV_CACHE_LOGIT_DRIFT",
                severity="P0",
                message=(
                    f"KV-cached decode logits diverge from full prefill "
                    f"(max_abs_diff={max_abs_diff:.3e} > {max_abs_tol:.3e}, max_kl={max_kl_div:.3e})."
                ),
                location="step_forward",
                evidence={"max_abs_diff": round(max_abs_diff, 8), "max_kl": round(max_kl_div, 8)},
            )
        )

    return CheckReport(
        name="kv_cache.parity",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "seq_len": seq_len,
            "prefix_len": split_pos,
            "t0_abs_diff": round(t0_abs_diff, 8),
            "inc_tail_abs_diff": round(inc_tail_abs_diff, 8),
            "split_abs_diff": round(split_abs_diff, 8),
            "max_abs_diff": round(max_abs_diff, 8),
            "max_kl": round(max_kl_div, 8),
            "state_leak_abs_diff": round(state_leak_diff, 8),
            "finite": True,
        },
        findings=findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
