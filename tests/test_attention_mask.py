"""Tests for `computed_intelligence.verifiers.attention_mask` and `AM-01`/`AM-02` benchmark cases."""

from __future__ import annotations

import torch

from benchmarks.cases.attention_mask_cases import (
    _TinyCausalSelfAttn,
    case_am01_green,
    case_am01_red,
    case_am02_green,
    case_am02_red,
)
from benchmarks.catalog import BENCHMARK_CASES
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers import (
    check_causal_leak,
    check_padding_invariance,
)


def test_causal_leak_catches_future_leak_dead_forward_and_bad_inputs() -> None:
    green = case_am01_green()
    assert green.status == CheckStatus.PASS
    assert not green.findings
    assert green.metrics["max_prefix_diff"] < 1e-6
    assert green.metrics["min_suffix_diff"] > 0.0

    red = case_am01_red()
    assert red.status == CheckStatus.FAIL
    assert "CAUSAL_FUTURE_LEAK" in {f.code for f in red.findings}
    assert red.metrics["max_prefix_diff"] > 1e-3

    # Constant forward output cannot pass as causal.
    dead = check_causal_leak(
        lambda ids: torch.zeros((ids.shape[0], ids.shape[1], 8), dtype=torch.float32),
        torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
    )
    assert dead.status == CheckStatus.FAIL
    assert "CONSTANT_ATTENTION_OUTPUT" in {f.code for f in dead.findings}

    # Non-finite output fails cleanly.
    nan_rep = check_causal_leak(
        lambda ids: torch.full((ids.shape[0], ids.shape[1], 4), float("nan")),
        torch.tensor([[1, 2, 3]], dtype=torch.long),
    )
    assert nan_rep.status == CheckStatus.FAIL
    assert nan_rep.findings[0].code == "ATTENTION_NONFINITE"

    # Bad rank / short sequence rejected.
    bad_seq = check_causal_leak(lambda ids: ids.float().unsqueeze(-1), torch.tensor([[1]], dtype=torch.long))
    assert bad_seq.status == CheckStatus.FAIL
    assert bad_seq.findings[0].code == "INVALID_ATTENTION_INPUT"


def test_padding_invariance_left_and_right_catches_unmasked_keys_and_unshifted_pos() -> None:
    green_left = case_am02_green()
    assert green_left.status == CheckStatus.PASS
    assert not green_left.findings
    assert green_left.metrics["max_pad_diff"] < 1e-6

    red_left = case_am02_red()
    assert red_left.status == CheckStatus.FAIL
    assert "PADDING_MASK_LEAK" in {f.code for f in red_left.findings}

    torch.manual_seed(1)
    model = _TinyCausalSelfAttn(vocab_size=32, hidden_dim=16).eval()
    tokens = torch.tensor([[4, 9, 14, 21]], dtype=torch.long)

    # Right padding with proper key mask + causal mask is invariant.
    right_ok = check_padding_invariance(
        lambda ids, mask: model(ids, mask, is_causal=True, mask_padding=True, shift_left_pad_positions=True),
        tokens,
        side="right",
    )
    assert right_ok.status == CheckStatus.PASS

    # Non-causal right padding leaks pad tokens backward into real tokens.
    right_leak = check_padding_invariance(
        lambda ids, mask: model(ids, mask, is_causal=False, mask_padding=False, shift_left_pad_positions=True),
        tokens,
        side="right",
    )
    assert right_leak.status == CheckStatus.FAIL
    assert right_leak.findings[0].code == "PADDING_MASK_LEAK"

    bad_side = check_padding_invariance(lambda ids, mask: ids.float().unsqueeze(-1), tokens, side="middle")
    assert bad_side.status == CheckStatus.FAIL
    assert bad_side.findings[0].code == "INVALID_ATTENTION_INPUT"


def test_benchmark_attention_mask_cases_registered() -> None:
    ids = {c.case_id for c in BENCHMARK_CASES}
    assert {"AM-01", "AM-02"}.issubset(ids)
    assert len(BENCHMARK_CASES) == 23
