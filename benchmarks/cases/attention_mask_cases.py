"""Planted-fault causal attention mask and padding-invariance benchmark cases."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.attention_mask import (
    check_causal_leak,
    check_padding_invariance,
)


class _TinyCausalSelfAttn(nn.Module):
    """Minimal pure-CPU causal self-attention block with toggleable mask & position faults."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embed = nn.Embedding(64, hidden_dim)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=False)
        self.out = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        is_causal: bool = True,
        mask_padding: bool = True,
        shift_left_pad_positions: bool = True,
    ) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        if attention_mask is None or not shift_left_pad_positions:
            pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch, seq_len)
        else:
            pos = (attention_mask.long().cumsum(dim=1) - 1).clamp_min(0)
        x = self.embed(input_ids) + self.pos_embed(pos)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        if is_causal:
            causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
        if attention_mask is not None and mask_padding:
            key_pad = attention_mask == 0
            # Keep self-query valid so an all-masked pad row stays finite without affecting real rows.
            attn_block = key_pad.unsqueeze(1) & torch.eye(seq_len, dtype=torch.bool, device=input_ids.device).logical_not().unsqueeze(0)
            scores = scores.masked_fill(attn_block, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        return self.out(probs @ v)


def _build_model_and_tokens() -> tuple[_TinyCausalSelfAttn, torch.Tensor]:
    torch.manual_seed(0)
    model = _TinyCausalSelfAttn(vocab_size=32, hidden_dim=16)
    model.eval()
    tokens = torch.tensor([[3, 7, 11, 15, 19, 23]], dtype=torch.long)
    return model, tokens


def case_am01_red() -> CheckReport:
    """RED: Bidirectional attention (`is_causal=False`) leaks future suffix tokens into prefix outputs."""
    model, tokens = _build_model_and_tokens()
    return check_causal_leak(lambda ids: model(ids, is_causal=False), tokens, vocab_size=32)


def case_am01_green() -> CheckReport:
    """GREEN: Causal mask blocks future suffix tokens from altering prefix positions."""
    model, tokens = _build_model_and_tokens()
    return check_causal_leak(lambda ids: model(ids, is_causal=True), tokens, vocab_size=32)


def case_am02_red() -> CheckReport:
    """RED: Left-padding fails to shift positions / mask pad keys, corrupting real token outputs."""
    model, tokens = _build_model_and_tokens()
    return check_padding_invariance(
        lambda ids, mask: model(ids, mask, is_causal=True, mask_padding=False, shift_left_pad_positions=False),
        tokens,
        pad_token_id=0,
        side="left",
    )


def case_am02_green() -> CheckReport:
    """GREEN: Left-padding masks pad keys and offsets positions by `cumsum(attention_mask) - 1`."""
    model, tokens = _build_model_and_tokens()
    return check_padding_invariance(
        lambda ids, mask: model(ids, mask, is_causal=True, mask_padding=True, shift_left_pad_positions=True),
        tokens,
        pad_token_id=0,
        side="left",
    )
