"""Planted-fault SFT/LM loss-shift and `ignore_index` masking benchmark cases."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.loss_mask import (
    check_ignore_index_invariance,
    check_loss_shift_parity,
)


def _sample_batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    logits = torch.randn((2, 6, 16), dtype=torch.float32) * 0.75
    labels = torch.tensor(
        [
            [-100, -100, 3, 7, 11, -100],
            [-100, 2, 5, 9, -100, -100],
        ],
        dtype=torch.long,
    )
    return logits, labels


def _clean_shifted_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    vocab = logits.shape[-1]
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, vocab),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


def _unshifted_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    vocab = logits.shape[-1]
    return F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1), ignore_index=-100)


def _clamped_label_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    vocab = logits.shape[-1]
    clean_labels = labels[:, 1:].clamp_min(0)
    return F.cross_entropy(logits[:, :-1].reshape(-1, vocab), clean_labels.reshape(-1), ignore_index=-100)


def case_lm01_red() -> CheckReport:
    """RED: Loss compares unshifted `logits[:, t]` against `labels[:, t]` instead of next-token `t + 1`."""
    logits, labels = _sample_batch()
    return check_loss_shift_parity(_unshifted_loss, logits, labels)


def case_lm01_green() -> CheckReport:
    """GREEN: Causal LM loss aligns `logits[:, :-1]` with `labels[:, 1:]`."""
    logits, labels = _sample_batch()
    return check_loss_shift_parity(_clean_shifted_loss, logits, labels)


def case_lm02_red() -> CheckReport:
    """RED: `labels.clamp_min(0)` replaces `-100` prompt/pad masks with token `0`, leaking loss & grads."""
    logits, labels = _sample_batch()
    return check_ignore_index_invariance(_clamped_label_loss, logits, labels, shifted=True)


def case_lm02_green() -> CheckReport:
    """GREEN: Loss respects `ignore_index=-100` so masked positions receive zero gradient and zero loss weight."""
    logits, labels = _sample_batch()
    return check_ignore_index_invariance(_clean_shifted_loss, logits, labels, shifted=True)
