"""Planted-fault cases for fp8_numerics: float16 scale overflow and id()-keyed weight cache."""

from __future__ import annotations

from typing import Any

import torch

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.fp8_numerics import (
    E4M3_MAX,
    check_fp8_mul_opmath,
    check_fp8_scale_stability,
    check_quant_cache_aliasing,
)

_MIN_AMAX = 1e-12


def _quantize_low_precision_factor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RED: the 448/amax factor is cast to the input dtype before the multiply."""
    amax = x.detach().abs().amax().float().clamp_min(_MIN_AMAX)
    scale = E4M3_MAX / amax
    factor = scale.to(x.dtype) if x.dtype in (torch.float16, torch.bfloat16) else scale
    q = (x * factor).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q, (1.0 / scale).to(torch.float32)


def _quantize_fp32_factor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """GREEN: amax, factor, and multiply all in float32."""
    amax = x.detach().abs().amax().float().clamp_min(_MIN_AMAX)
    scale = E4M3_MAX / amax
    q = (x.float() * scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q, (1.0 / scale).to(torch.float32)


def case_fp01_red() -> CheckReport:
    """RED: float16 inputs with amax < 6.8e-3 overflow the factor to inf -> NaN / saturation."""
    return check_fp8_scale_stability(_quantize_low_precision_factor)


def case_fp01_green() -> CheckReport:
    """GREEN: float32 scale computation stays finite and accurate across the sweep."""
    return check_fp8_scale_stability(_quantize_fp32_factor)


class IdKeyedWeightCache:
    """RED: memo keyed on id(weight); holds no reference to the source and checks no version."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def __call__(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hit = self._entries.get(id(weight))
        if hit is not None:
            return hit
        out = _quantize_fp32_factor(weight)
        self._entries[id(weight)] = out
        return out


class PinnedVersionedWeightCache:
    """GREEN: entry pins the source tensor, requires identity, and matches its version counter."""

    def __init__(self, max_entries: int = 64) -> None:
        self._entries: dict[int, tuple[torch.Tensor, int, tuple[torch.Tensor, torch.Tensor]]] = {}
        self._max = max_entries

    def __call__(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hit: Any = self._entries.get(id(weight))
        if hit is not None and hit[0] is weight and hit[1] == weight._version:
            return hit[2]
        out = _quantize_fp32_factor(weight)
        self._entries[id(weight)] = (weight, weight._version, out)
        while len(self._entries) > self._max:
            self._entries.pop(next(iter(self._entries)))
        return out


def case_fp02_red() -> CheckReport:
    """RED: id()-keyed cache serves recycled-id tensors and in-place updates stale bytes."""
    return check_quant_cache_aliasing(IdKeyedWeightCache())


def case_fp02_green() -> CheckReport:
    """GREEN: strong-reference + version-checked cache."""
    return check_quant_cache_aliasing(PinnedVersionedWeightCache())


def _quantize_implicit_fp16_mul(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RED: scale is a float32 0-d scalar, but `x * scale` stays float16 under PyTorch promotion."""
    amax = x.detach().abs().amax().float().clamp_min(_MIN_AMAX)
    scale = E4M3_MAX / amax
    q = (x * scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q, (1.0 / scale).to(torch.float32)


def case_fp03_red() -> CheckReport:
    """RED: float16 tensor multiplied by float32 0-d scalar stays float16 under PyTorch promotion."""
    return check_fp8_mul_opmath(_quantize_implicit_fp16_mul)


def case_fp03_green() -> CheckReport:
    """GREEN: float16 inputs are cast to float32 before multiplying by the dynamic scale."""
    return check_fp8_mul_opmath(_quantize_fp32_factor)
