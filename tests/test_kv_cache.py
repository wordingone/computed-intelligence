"""Tests for `computed_intelligence.verifiers.kv_cache` and `KV-01`/`KV-02` benchmark cases."""

from __future__ import annotations

import torch

from benchmarks.cases.kv_cache_cases import (
    _TinyRoPEDecoder,
    case_kv01_green,
    case_kv01_red,
    case_kv02_green,
    case_kv02_red,
)
from benchmarks.catalog import BENCHMARK_CASES
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers import check_kv_cache_parity


def test_kv_cache_parity_passes_on_clean_rope_decoder() -> None:
    rep = case_kv01_green()
    assert rep.status == CheckStatus.PASS
    assert not rep.findings
    assert rep.metrics["max_abs_diff"] < 1e-5
    assert rep.metrics["state_leak_abs_diff"] < 1e-6


def test_kv_cache_parity_catches_rope_offset_and_stale_state() -> None:
    red1 = case_kv01_red()
    assert red1.status == CheckStatus.FAIL
    assert "KV_CACHE_POSITION_DRIFT" in {f.code for f in red1.findings}

    red2 = case_kv02_red()
    assert red2.status == CheckStatus.FAIL
    assert "KV_CACHE_STATE_LEAK" in {f.code for f in red2.findings}

    green2 = case_kv02_green()
    assert green2.status == CheckStatus.PASS


def test_kv_cache_parity_nonfinite_and_invalid_shape() -> None:
    torch.manual_seed(0)
    decoder = _TinyRoPEDecoder()
    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    def nan_step(chunk_ids: torch.Tensor, past_kv):
        logits, nxt = decoder.step_forward(chunk_ids, past_kv)
        return logits.masked_fill(logits.isfinite(), float("nan")), nxt

    rep_nan = check_kv_cache_parity(decoder.full_forward, nan_step, tokens)
    assert rep_nan.status == CheckStatus.FAIL
    assert "KV_CACHE_NONFINITE" in {f.code for f in rep_nan.findings}

    rep_short = check_kv_cache_parity(decoder.full_forward, decoder.step_forward, torch.tensor([[1, 2]]))
    assert rep_short.status == CheckStatus.FAIL
    assert "INVALID_KV_PROBE_SHAPE" in {f.code for f in rep_short.findings}


def test_benchmark_kv_cases_registered() -> None:
    ids = {c.case_id for c in BENCHMARK_CASES}
    assert {"KV-01", "KV-02"}.issubset(ids)
    assert len(BENCHMARK_CASES) >= 19
