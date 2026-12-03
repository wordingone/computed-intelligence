"""Planted-fault cases for toy_task: collapsed MoE router vs balanced sparse MoE."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.toy_task import run_sparse_moe_toy


def _collapsed_moe_factory(
    in_dim: int,
    num_classes: int,
    num_experts: int,
    seed: int,
) -> Callable[[Any, Any], tuple[float, float, list[int]]]:
    """RED: hard-routes every token to expert 0 (router collapse / dead experts)."""
    torch.manual_seed(seed)
    experts = torch.nn.ModuleList(
        [torch.nn.Sequential(torch.nn.Linear(in_dim, 16), torch.nn.GELU(), torch.nn.Linear(16, num_classes)) for _ in range(num_experts)]
    )
    opt = torch.optim.AdamW(experts.parameters(), lr=2e-2)

    def step(x: Any, y: Any) -> tuple[float, float, list[int]]:
        opt.zero_grad(set_to_none=True)
        logits = experts[0](x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
        counts = [int(x.shape[0])] + [0] * (num_experts - 1)
        return float(loss.item()), acc, counts

    return step


def case_tt01_red() -> CheckReport:
    return run_sparse_moe_toy(_collapsed_moe_factory, steps=60, seed=0)


def case_tt01_green() -> CheckReport:
    return run_sparse_moe_toy(None, steps=100, seed=0)
