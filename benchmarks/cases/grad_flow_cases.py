"""Planted-fault cases for grad_flow: bypassed submodules, pure-BF16 weight freeze, in-place mutation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.grad_flow import check_grad_flow, check_gradient_coverage


class _BypassedQuantExpert(nn.Module):
    """RED: installs quantized projection submodules but accidentally calls F.linear on raw weights."""

    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.raw_w = nn.Parameter(torch.randn(d, d) * 0.1)
        # Registered quantized projection that forward forgets to call.
        self.quant_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.raw_w)


class _WiredQuantExpert(nn.Module):
    """GREEN: forward invokes the registered projection submodule."""

    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.quant_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_proj(x)


def case_gf01_red() -> CheckReport:
    torch.manual_seed(0)
    model = _BypassedQuantExpert()
    x = torch.randn(8, 16)
    return check_gradient_coverage(model, lambda m: m(x).pow(2).mean())


def case_gf01_green() -> CheckReport:
    torch.manual_seed(0)
    model = _WiredQuantExpert()
    x = torch.randn(8, 16)
    return check_gradient_coverage(model, lambda m: m(x).pow(2).mean())


def case_gf02_red() -> CheckReport:
    """RED: pure BF16 parameters with small LR and no FP32 master weights freeze under ULP rounding."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 32, bias=False), nn.ReLU(), nn.Linear(32, 8, bias=False)).to(torch.bfloat16)
    # Weights around magnitude 1.0 have BF16 ULP ~ 2^-7 = 7.8e-3; lr=1e-4 AdamW steps ~1e-4 round to 0.
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.ones_like(p) + 0.05 * torch.randn_like(p))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(16, 32, dtype=torch.bfloat16)

    def loss_fn(m: nn.Module) -> torch.Tensor:
        return m(x).pow(2).mean()

    def step_fn(m: nn.Module) -> None:
        opt.zero_grad(set_to_none=True)
        loss_fn(m).backward()
        opt.step()

    return check_grad_flow(model, loss_fn, step_fn=step_fn, min_changed_fraction=0.5)


def case_gf02_green() -> CheckReport:
    """GREEN: FP32 master weights receive full-precision AdamW updates even when forward computes in BF16."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 32, bias=False), nn.ReLU(), nn.Linear(32, 8, bias=False))
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.ones_like(p) + 0.05 * torch.randn_like(p))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(16, 32)

    def loss_fn(m: nn.Module) -> torch.Tensor:
        return m(x).pow(2).mean()

    def step_fn(m: nn.Module) -> None:
        opt.zero_grad(set_to_none=True)
        loss_fn(m).backward()
        opt.step()

    return check_grad_flow(model, loss_fn, step_fn=step_fn, min_changed_fraction=0.5)


class _InplaceBugNet(nn.Module):
    """RED: clobbers a saved activation tensor in-place before backward."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.sigmoid(self.fc1(x))
        # Sigmoid backward needs output `h`; modifying `h` in-place trips version check.
        out = self.fc2(h)
        h.add_(1.0)
        return out


class _OutOfPlaceNet(nn.Module):
    """GREEN: preserves activations needed for backward."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.sigmoid(self.fc1(x))
        return self.fc2(h)


def case_gf03_red() -> CheckReport:
    torch.manual_seed(0)
    x = torch.randn(8, 16)
    return check_gradient_coverage(_InplaceBugNet(), lambda m: m(x).pow(2).mean())


def case_gf03_green() -> CheckReport:
    torch.manual_seed(0)
    x = torch.randn(8, 16)
    return check_gradient_coverage(_OutOfPlaceNet(), lambda m: m(x).pow(2).mean())
