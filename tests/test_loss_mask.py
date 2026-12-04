"""Tests for `computed_intelligence.verifiers.loss_mask` and `LM-01`/`LM-02` benchmark cases."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from benchmarks.cases.loss_mask_cases import (
    _sample_batch,
    case_lm01_green,
    case_lm01_red,
    case_lm02_green,
    case_lm02_red,
)
from benchmarks.catalog import BENCHMARK_CASES
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers import (
    check_ignore_index_invariance,
    check_loss_shift_parity,
)


def test_loss_shift_parity_catches_unshifted_mismatch_nonfinite_and_bad_inputs() -> None:
    green = case_lm01_green()
    assert green.status == CheckStatus.PASS
    assert not green.findings
    assert green.metrics["shifted_diff"] < 1e-6
    assert green.metrics["last_logit_delta"] == 0.0
    assert green.metrics["first_label_delta"] == 0.0

    red = case_lm01_red()
    assert red.status == CheckStatus.FAIL
    assert "LOSS_UNSHIFTED_ALIGNMENT" in {f.code for f in red.findings}

    logits, labels = _sample_batch()
    # Wrong-scale shifted loss fails with LOSS_SHIFT_MISMATCH.
    wrong_scale = check_loss_shift_parity(
        lambda l, y: 2.0 * F.cross_entropy(l[:, :-1].reshape(-1, l.shape[-1]), y[:, 1:].reshape(-1), ignore_index=-100),
        logits,
        labels,
    )
    assert wrong_scale.status == CheckStatus.FAIL
    assert wrong_scale.findings[0].code == "LOSS_SHIFT_MISMATCH"

    # Non-finite output fails cleanly.
    nan_rep = check_loss_shift_parity(lambda l, y: torch.tensor(float("nan")), logits, labels)
    assert nan_rep.status == CheckStatus.FAIL
    assert nan_rep.findings[0].code == "LOSS_NONFINITE"

    # All-ignored shifted targets fail cleanly.
    all_ignored = torch.full_like(labels, -100)
    bad_targets = check_loss_shift_parity(lambda l, y: torch.tensor(0.0), logits, all_ignored)
    assert bad_targets.status == CheckStatus.FAIL
    assert bad_targets.findings[0].code == "INVALID_LOSS_INPUT"

    # Short sequence rejected.
    short = check_loss_shift_parity(
        lambda l, y: torch.tensor(0.0),
        torch.randn(1, 1, 8),
        torch.tensor([[1]]),
    )
    assert short.status == CheckStatus.FAIL
    assert short.findings[0].code == "INVALID_LOSS_INPUT"


def test_ignore_index_invariance_shifted_and_unshifted() -> None:
    green = case_lm02_green()
    assert green.status == CheckStatus.PASS
    assert not green.findings
    assert green.metrics["max_masked_grad"] == 0.0
    assert green.metrics["max_unmasked_grad"] > 0.0
    assert green.metrics["masked_loss_delta"] == 0.0

    red = case_lm02_red()
    assert red.status == CheckStatus.FAIL
    codes = {f.code for f in red.findings}
    assert "MASKED_TOKEN_GRADIENT_LEAK" in codes
    assert "MASKED_TOKEN_LOSS_LEAK" in codes

    logits, labels = _sample_batch()
    unshifted_ok = check_ignore_index_invariance(
        lambda l, y: F.cross_entropy(l.reshape(-1, l.shape[-1]), y.reshape(-1), ignore_index=-100),
        logits,
        labels,
        shifted=False,
    )
    assert unshifted_ok.status == CheckStatus.PASS
    assert not unshifted_ok.findings

    # Zero-gradient / non-differentiable constant loss fails with DEAD_LOSS_SIGNAL.
    dead = check_ignore_index_invariance(lambda l, y: torch.tensor(0.0), logits, labels)
    assert dead.status == CheckStatus.FAIL
    assert dead.findings[0].code == "DEAD_LOSS_SIGNAL"

    # Missing masked tokens fails with INVALID_LOSS_INPUT.
    no_masks = check_ignore_index_invariance(
        lambda l, y: F.cross_entropy(l[:, :-1].reshape(-1, l.shape[-1]), y[:, 1:].reshape(-1), ignore_index=-100),
        logits,
        torch.zeros_like(labels),
    )
    assert no_masks.status == CheckStatus.FAIL
    assert no_masks.findings[0].code == "INVALID_LOSS_INPUT"


def test_benchmark_loss_mask_cases_registered() -> None:
    ids = {c.case_id for c in BENCHMARK_CASES}
    assert {"LM-01", "LM-02"}.issubset(ids)
    assert len(BENCHMARK_CASES) == 25
