"""Mixture-of-Experts routing health and LoRA merge numerical parity verifiers."""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from computed_intelligence.types import CheckReport, CheckStatus, Finding


def _err_report(name: str, code: str, message: str, location: str, metrics: dict, t0: float) -> CheckReport:
    return CheckReport(
        name=name,
        status=CheckStatus.FAIL,
        metrics=metrics,
        findings=[Finding(code=code, severity="P0", message=message, location=location)],
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def check_moe_routing_health(
    router_logits: torch.Tensor,
    *,
    top_k: int = 2,
    max_dead_expert_frac: float = 0.0,
    max_load_imbalance: float = 4.0,
    min_entropy_ratio: float = 0.35,
) -> CheckReport:
    """Verify sparse MoE router logits avoid dead experts, load collapse, and deterministic entropy collapse."""
    t0 = time.perf_counter()
    if router_logits.ndim < 2 or router_logits.shape[-1] < 2:
        return _err_report(
            "moe.routing",
            "INVALID_MOE_SHAPE",
            f"Expected router_logits with ndim >= 2 and num_experts >= 2, got shape {tuple(router_logits.shape)}.",
            "router_logits",
            {"shape": list(router_logits.shape)},
            t0,
        )

    num_experts = int(router_logits.shape[-1])
    flat_logits = router_logits.reshape(-1, num_experts)
    num_tokens = int(flat_logits.shape[0])
    if top_k < 1 or top_k > num_experts or num_tokens < num_experts:
        return _err_report(
            "moe.routing",
            "INVALID_MOE_SHAPE",
            (
                f"Expected 1 <= top_k ({top_k}) <= num_experts ({num_experts}) "
                f"and num_tokens ({num_tokens}) >= num_experts."
            ),
            "router_logits",
            {"num_tokens": num_tokens, "num_experts": num_experts, "top_k": top_k},
            t0,
        )

    if not torch.isfinite(flat_logits).all():
        return _err_report(
            "moe.routing",
            "MOE_ROUTER_NONFINITE",
            "Non-finite values found in MoE router logits.",
            "router_logits",
            {"num_tokens": num_tokens, "num_experts": num_experts, "finite": False},
            t0,
        )

    with torch.no_grad():
        probs = F.softmax(flat_logits.float(), dim=-1)
        topk_idx = torch.topk(probs, k=top_k, dim=-1).indices
        counts = torch.bincount(topk_idx.reshape(-1), minlength=num_experts).float()
        total_assign = float(num_tokens * top_k)
        load_frac = counts / total_assign
        dead_experts = int((counts == 0).sum().item())
        dead_expert_frac = float(dead_experts) / float(num_experts)
        load_imbalance = float(load_frac.max().item()) * float(num_experts)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean()
        entropy_ratio = float(entropy.item()) / math.log(float(num_experts))

    findings: list[Finding] = []
    if dead_expert_frac > max_dead_expert_frac:
        findings.append(
            Finding(
                code="MOE_EXPERT_COLLAPSE",
                severity="P0",
                message=(
                    f"{dead_experts}/{num_experts} experts received zero routed tokens "
                    f"(dead_frac={dead_expert_frac:.3f} > max={max_dead_expert_frac:.3f})."
                ),
                location="router_logits",
                evidence={"dead_experts": dead_experts, "dead_expert_frac": round(dead_expert_frac, 4)},
            )
        )
    if load_imbalance > max_load_imbalance:
        findings.append(
            Finding(
                code="MOE_LOAD_IMBALANCE",
                severity="P1",
                message=(
                    f"Peak expert routing load is {load_imbalance:.2f}x uniform "
                    f"(max_allowed={max_load_imbalance:.2f}x)."
                ),
                location="router_logits",
                evidence={"load_imbalance": round(load_imbalance, 4), "max_load_frac": round(float(load_frac.max().item()), 4)},
            )
        )
    if entropy_ratio < min_entropy_ratio:
        findings.append(
            Finding(
                code="MOE_ENTROPY_COLLAPSE",
                severity="P1",
                message=(
                    f"Mean routing entropy ratio collapsed to {entropy_ratio:.3f} "
                    f"(< min={min_entropy_ratio:.3f})."
                ),
                location="router_logits",
                evidence={"entropy_ratio": round(entropy_ratio, 4)},
            )
        )

    return CheckReport(
        name="moe.routing",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "num_tokens": num_tokens,
            "num_experts": num_experts,
            "top_k": top_k,
            "dead_experts": dead_experts,
            "dead_expert_frac": round(dead_expert_frac, 4),
            "load_imbalance": round(load_imbalance, 4),
            "entropy_ratio": round(entropy_ratio, 4),
        },
        findings=findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def check_lora_merge_parity(
    base_weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    merged_weight: torch.Tensor,
    *,
    alpha: float,
    r: int | None = None,
    input_probe: torch.Tensor | None = None,
    max_abs_tol: float = 1e-4,
) -> CheckReport:
    """Verify merged W' equals base + (alpha / rank) * B @ A in both weights and linear outputs."""
    t0 = time.perf_counter()
    if (
        base_weight.ndim != 2
        or merged_weight.ndim != 2
        or lora_a.ndim != 2
        or lora_b.ndim != 2
        or base_weight.shape != merged_weight.shape
        or lora_a.shape[1] != base_weight.shape[1]
        or lora_b.shape[0] != base_weight.shape[0]
        or lora_a.shape[0] != lora_b.shape[1]
        or lora_a.shape[0] < 1
        or (r is not None and r != int(lora_a.shape[0]))
    ):
        return _err_report(
            "lora.merge_parity",
            "INVALID_LORA_SHAPE",
            (
                f"Incompatible LoRA merge shapes: base={tuple(base_weight.shape)}, "
                f"merged={tuple(merged_weight.shape)}, A={tuple(lora_a.shape)}, "
                f"B={tuple(lora_b.shape)}, r={r}."
            ),
            "merged_weight",
            {"base_shape": list(base_weight.shape), "merged_shape": list(merged_weight.shape)},
            t0,
        )

    if not (
        torch.isfinite(base_weight).all()
        and torch.isfinite(lora_a).all()
        and torch.isfinite(lora_b).all()
        and torch.isfinite(merged_weight).all()
        and math.isfinite(float(alpha))
    ):
        return _err_report(
            "lora.merge_parity",
            "LORA_MERGE_NONFINITE",
            "Non-finite values found in LoRA merge tensors or alpha.",
            "merged_weight",
            {"finite": False},
            t0,
        )

    rank = int(lora_a.shape[0])
    scale = float(alpha) / float(rank)
    in_features = int(base_weight.shape[1])

    with torch.no_grad():
        base_f = base_weight.float()
        a_f = lora_a.float()
        b_f = lora_b.float()
        merged_f = merged_weight.float()
        delta_raw = b_f @ a_f
        expected = base_f + scale * delta_raw
        max_weight_diff = float((merged_f - expected).abs().max().item())

        if input_probe is None:
            probe = torch.linspace(
                -1.0,
                1.0,
                steps=4 * in_features,
                dtype=torch.float32,
                device=base_weight.device,
            ).view(4, in_features)
        else:
            probe = input_probe.float()

        expected_out = probe @ base_f.t() + scale * ((probe @ a_f.t()) @ b_f.t())
        actual_out = probe @ merged_f.t()
        max_out_diff = float((actual_out - expected_out).abs().max().item())

        unscaled_diff = float((merged_f - (base_f + delta_raw)).abs().max().item())
        alpha_only_diff = float((merged_f - (base_f + float(alpha) * delta_raw)).abs().max().item())

    findings: list[Finding] = []
    if max_weight_diff > max_abs_tol or max_out_diff > max_abs_tol:
        scale_dropped = abs(scale - 1.0) > 1e-6 and unscaled_diff <= max_abs_tol
        rank_div_dropped = abs(scale - float(alpha)) > 1e-6 and alpha_only_diff <= max_abs_tol
        if scale_dropped or rank_div_dropped:
            findings.append(
                Finding(
                    code="LORA_SCALE_MISMATCH",
                    severity="P0",
                    message=(
                        f"Merged LoRA weight used wrong scaling instead of alpha/r={scale:.4g} "
                        f"(max_weight_diff={max_weight_diff:.3e}, max_out_diff={max_out_diff:.3e})."
                    ),
                    location="merged_weight",
                    evidence={
                        "expected_scale": round(scale, 6),
                        "max_weight_diff": round(max_weight_diff, 8),
                        "max_out_diff": round(max_out_diff, 8),
                    },
                )
            )
        else:
            findings.append(
                Finding(
                    code="LORA_MERGE_PARITY_MISMATCH",
                    severity="P0",
                    message=(
                        f"Merged LoRA weights/outputs diverge from base + (alpha/r)*B@A "
                        f"(max_weight_diff={max_weight_diff:.3e}, max_out_diff={max_out_diff:.3e})."
                    ),
                    location="merged_weight",
                    evidence={
                        "max_weight_diff": round(max_weight_diff, 8),
                        "max_out_diff": round(max_out_diff, 8),
                    },
                )
            )

    return CheckReport(
        name="lora.merge_parity",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "rank": rank,
            "alpha": float(alpha),
            "scale": round(scale, 6),
            "max_weight_diff": round(max_weight_diff, 8),
            "max_out_diff": round(max_out_diff, 8),
        },
        findings=findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
