"""Planted-fault MoE routing collapse and LoRA merge scaling parity benchmark cases."""

from __future__ import annotations

import torch

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.moe_lora import (
    check_lora_merge_parity,
    check_moe_routing_health,
)


def _run_moe_case(*, bias_collapsed: bool) -> CheckReport:
    torch.manual_seed(0)
    router_logits = torch.randn(32, 8, dtype=torch.float32) * 0.4
    if bias_collapsed:
        router_logits[:, :2] += 12.0
        router_logits[:, 2:] -= 12.0
    return check_moe_routing_health(router_logits, top_k=2)


def case_ml01_red() -> CheckReport:
    """RED: Biased MoE router routes exclusively to two experts, starving the rest."""
    return _run_moe_case(bias_collapsed=True)


def case_ml01_green() -> CheckReport:
    """GREEN: Balanced MoE router utilizes all experts with healthy routing entropy."""
    return _run_moe_case(bias_collapsed=False)


def _run_lora_case(*, drop_scaling: bool) -> CheckReport:
    torch.manual_seed(0)
    base_weight = torch.randn(16, 12, dtype=torch.float32) * 0.2
    lora_a = torch.randn(4, 12, dtype=torch.float32) * 0.1
    lora_b = torch.randn(16, 4, dtype=torch.float32) * 0.1
    alpha = 16.0
    rank = 4
    scale = 1.0 if drop_scaling else (alpha / float(rank))
    merged_weight = base_weight + scale * (lora_b @ lora_a)
    return check_lora_merge_parity(base_weight, lora_a, lora_b, merged_weight, alpha=alpha, r=rank)


def case_ml02_red() -> CheckReport:
    """RED: LoRA weight merge omits the alpha / r scaling factor."""
    return _run_lora_case(drop_scaling=True)


def case_ml02_green() -> CheckReport:
    """GREEN: LoRA weight merge applies exact alpha / r scaling."""
    return _run_lora_case(drop_scaling=False)
