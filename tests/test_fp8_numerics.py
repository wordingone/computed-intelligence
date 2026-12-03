"""Tests for FP8 dynamic-scale numerics and quantized-weight cache verifiers."""

from __future__ import annotations

import torch

from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers import (
    check_fp8_mul_opmath,
    check_fp8_scale_stability,
    check_quant_cache_aliasing,
)
from benchmarks.cases.fp8_numerics_cases import (
    IdKeyedWeightCache,
    PinnedVersionedWeightCache,
    _quantize_fp32_factor,
    _quantize_implicit_fp16_mul,
    _quantize_low_precision_factor,
)


def _codes(rep) -> set[str]:
    return {f.code for f in rep.findings}


def test_fp32_factor_quantizer_is_stable_across_dtypes_and_ranges() -> None:
    rep = check_fp8_scale_stability(_quantize_fp32_factor)
    assert rep.status == CheckStatus.PASS
    assert not rep.findings
    assert rep.metrics["max_rel_err_seen"] < 0.0625


def test_low_precision_factor_overflows_only_for_small_float16_amax() -> None:
    rep = check_fp8_scale_stability(_quantize_low_precision_factor)
    assert rep.status == CheckStatus.FAIL
    assert _codes(rep) == {"FP8_SCALE_OVERFLOW_NAN"}
    flagged = {f.location for f in rep.findings}
    assert flagged == {"float16@0.0001", "float16@0.001"}

    bf16_only = check_fp8_scale_stability(_quantize_low_precision_factor, dtypes=(torch.bfloat16,))
    assert bf16_only.status == CheckStatus.PASS


def test_dequant_drift_and_quantizer_errors_are_flagged() -> None:
    def off_by_two(x: torch.Tensor):
        q, s = _quantize_fp32_factor(x)
        return q, s * 2.0

    drift = check_fp8_scale_stability(off_by_two, dtypes=(torch.float32,), scales=(1.0,))
    assert drift.status == CheckStatus.FAIL
    assert _codes(drift) == {"FP8_DEQUANT_DRIFT"}

    def raises(x: torch.Tensor):
        raise RuntimeError("unsupported")

    err = check_fp8_scale_stability(raises, dtypes=(torch.float32,), scales=(1.0,))
    assert err.status == CheckStatus.FAIL
    assert _codes(err) == {"FP8_QUANTIZE_ERROR"}


def test_single_tensor_return_form_is_accepted() -> None:
    def dequantized(x: torch.Tensor) -> torch.Tensor:
        q, s = _quantize_fp32_factor(x)
        return q.float() * s

    assert check_fp8_scale_stability(dequantized).passed


def test_id_keyed_cache_is_caught_on_both_legs() -> None:
    rep = check_quant_cache_aliasing(IdKeyedWeightCache())
    assert rep.status == CheckStatus.FAIL
    assert _codes(rep) == {"STALE_QUANT_CACHE_ALIAS", "STALE_QUANT_CACHE_MUTATION"}
    assert rep.metrics["id_reuse_events"] > 0


def test_version_checked_cache_without_strong_reference_is_still_caught() -> None:
    class VersionOnlyCache:
        def __init__(self) -> None:
            self.entries: dict[int, tuple[int, tuple[torch.Tensor, torch.Tensor]]] = {}

        def __call__(self, w: torch.Tensor):
            hit = self.entries.get(id(w))
            if hit is not None and hit[0] == w._version:
                return hit[1]
            out = _quantize_fp32_factor(w)
            self.entries[id(w)] = (w._version, out)
            return out

    rep = check_quant_cache_aliasing(VersionOnlyCache())
    assert rep.status == CheckStatus.FAIL
    assert _codes(rep) == {"STALE_QUANT_CACHE_ALIAS"}


def test_pinned_versioned_cache_and_uncached_quantizer_pass() -> None:
    assert check_quant_cache_aliasing(PinnedVersionedWeightCache()).passed
    assert check_quant_cache_aliasing(_quantize_fp32_factor).passed


def test_mul_opmath_catches_fp32_scalar_downcast_even_at_unit_scale() -> None:
    rep = check_fp8_mul_opmath(_quantize_implicit_fp16_mul, scales=(1.0,))
    assert rep.status == CheckStatus.FAIL
    assert _codes(rep) == {"FP16_SCALAR_DOWNCAST_OPMATH"}
    assert rep.metrics["downcast_ops_detected"] >= 1


def test_mul_opmath_catches_python_float_scale_on_fp16() -> None:
    def py_float_scale(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        amax = float(x.detach().abs().amax().clamp_min(1e-12))
        scale = 448.0 / amax
        q = (x * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q, torch.tensor(1.0 / scale, dtype=torch.float32)

    rep = check_fp8_mul_opmath(py_float_scale, scales=(1.0,))
    assert rep.status == CheckStatus.FAIL
    assert "FP16_SCALAR_DOWNCAST_OPMATH" in _codes(rep)


def test_mul_opmath_passes_fp32_upcast_and_bf16_preserving_quantizer() -> None:
    assert check_fp8_mul_opmath(_quantize_fp32_factor).passed

    def fp16_upcast_bf16_preserved(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        amax = x.detach().abs().amax().float().clamp_min(1e-12)
        scale = 448.0 / amax
        src = x.float() if x.dtype == torch.float16 else x
        q = (src * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q, (1.0 / scale).to(torch.float32)

    assert check_fp8_mul_opmath(fp16_upcast_bf16_preserved).passed


def test_benchmark_fp_cases_red_fails_with_expected_codes_and_green_passes() -> None:
    from benchmarks.catalog import BENCHMARK_CASES

    cases = {c.case_id: c for c in BENCHMARK_CASES if c.case_id.startswith("FP-")}
    assert set(cases) == {"FP-01", "FP-02", "FP-03"}
    assert len(BENCHMARK_CASES) == 17
    for case in cases.values():
        red = case.run_red()
        green = case.run_green()
        assert red.status == CheckStatus.FAIL
        assert set(case.expected_red_codes) <= _codes(red)
        assert green.status == CheckStatus.PASS
        assert not green.findings
