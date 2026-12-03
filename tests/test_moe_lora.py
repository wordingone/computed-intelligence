"""Tests for `computed_intelligence.verifiers.moe_lora` and `ML-01`/`ML-02` benchmark cases."""

from __future__ import annotations

import torch

from benchmarks.cases.moe_lora_cases import (
    case_ml01_green,
    case_ml01_red,
    case_ml02_green,
    case_ml02_red,
)
from benchmarks.catalog import BENCHMARK_CASES
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers import (
    check_lora_merge_parity,
    check_moe_routing_health,
)


def test_moe_routing_health_catches_collapse_imbalance_entropy_and_bad_inputs() -> None:
    green = case_ml01_green()
    assert green.status == CheckStatus.PASS
    assert not green.findings
    assert green.metrics["dead_experts"] == 0

    red = case_ml01_red()
    assert red.status == CheckStatus.FAIL
    assert "MOE_EXPERT_COLLAPSE" in {f.code for f in red.findings}

    # Skewed distribution touching every expert once triggers imbalance without dead experts.
    logits = torch.full((40, 4), -4.0)
    logits[:, 0] = 6.0
    logits[:38, 1] = 5.0
    logits[38, 2] = 5.5
    logits[39, 3] = 5.5
    skewed = check_moe_routing_health(logits, top_k=2, max_load_imbalance=1.5, min_entropy_ratio=0.5)
    assert skewed.status == CheckStatus.FAIL
    assert {"MOE_LOAD_IMBALANCE", "MOE_ENTROPY_COLLAPSE"}.issubset({f.code for f in skewed.findings})

    bad_shape = check_moe_routing_health(torch.zeros(2, 4), top_k=2)
    assert bad_shape.status == CheckStatus.FAIL
    assert bad_shape.findings[0].code == "INVALID_MOE_SHAPE"

    bad_nan = check_moe_routing_health(torch.tensor([[1.0, float("nan")], [0.2, 0.3], [0.1, 0.2]]))
    assert bad_nan.status == CheckStatus.FAIL
    assert bad_nan.findings[0].code == "MOE_ROUTER_NONFINITE"


def test_lora_merge_parity_catches_scale_and_value_mismatches() -> None:
    green = case_ml02_green()
    assert green.status == CheckStatus.PASS
    assert not green.findings
    assert green.metrics["max_weight_diff"] < 1e-6
    assert green.metrics["max_out_diff"] < 1e-5

    red_scale = case_ml02_red()
    assert red_scale.status == CheckStatus.FAIL
    assert red_scale.findings[0].code == "LORA_SCALE_MISMATCH"

    torch.manual_seed(0)
    base = torch.randn(8, 6)
    lora_a = torch.randn(2, 6) * 0.1
    lora_b = torch.randn(8, 2) * 0.1
    wrong = base + 99.0 * (lora_b @ lora_a)
    red_mismatch = check_lora_merge_parity(base, lora_a, lora_b, wrong, alpha=8.0, r=2)
    assert red_mismatch.status == CheckStatus.FAIL
    assert red_mismatch.findings[0].code == "LORA_MERGE_PARITY_MISMATCH"

    bad_shape = check_lora_merge_parity(base, lora_a, lora_b, torch.zeros(4, 6), alpha=8.0, r=2)
    assert bad_shape.status == CheckStatus.FAIL
    assert bad_shape.findings[0].code == "INVALID_LORA_SHAPE"

    bad_nan = check_lora_merge_parity(base, lora_a, lora_b, torch.full_like(base, float("inf")), alpha=8.0, r=2)
    assert bad_nan.status == CheckStatus.FAIL
    assert bad_nan.findings[0].code == "LORA_MERGE_NONFINITE"


def test_benchmark_moe_lora_cases_registered() -> None:
    ids = {c.case_id for c in BENCHMARK_CASES}
    assert {"ML-01", "ML-02"}.issubset(ids)
    assert len(BENCHMARK_CASES) == 21
