"""Planted-fault KV-cache prefill-vs-incremental-decode parity benchmark cases."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.kv_cache import check_kv_cache_parity


def _apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to [B, H, S, D] tensor."""
    half = x.shape[-1] // 2
    inv_freq = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, dtype=torch.float32, device=x.device) / float(half)
    )
    angles = positions[:, None].float() * inv_freq[None, :]
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    x_even = x[..., :half]
    x_odd = x[..., half:]
    return torch.cat([x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1)


class _TinyRoPEDecoder(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 32,
        d_model: int = 16,
        n_heads: int = 2,
        rope_ignores_past: bool = False,
        reuse_stale_cache: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.rope_ignores_past = rope_ignores_past
        self.reuse_stale_cache = reuse_stale_cache
        self.embed = nn.Embedding(vocab_size, d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self._sticky_kv: tuple[torch.Tensor, torch.Tensor] | None = None

    def _project_qkv(
        self, token_ids: torch.Tensor, past_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = token_ids.shape
        x = self.embed(token_ids)
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        pos_start = 0 if self.rope_ignores_past else past_len
        positions = torch.arange(pos_start, pos_start + seq_len, device=token_ids.device)
        return _apply_rope(q, positions), _apply_rope(k, positions), v

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        past_len: int,
    ) -> torch.Tensor:
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        q_len = q.shape[-2]
        k_len = k.shape[-2]
        q_pos = torch.arange(past_len, past_len + q_len, device=q.device)[:, None]
        k_pos = torch.arange(k_len, device=q.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(q.shape[0], q_len, self.d_model)
        return self.out(ctx)

    def full_forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        q, k, v = self._project_qkv(token_ids, past_len=0)
        return self._attend(q, k, v, past_len=0)

    def step_forward(
        self, chunk_ids: torch.Tensor, past_kv: tuple[torch.Tensor, torch.Tensor] | None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        active_kv = self._sticky_kv if (past_kv is None and self.reuse_stale_cache) else past_kv
        past_len = 0 if active_kv is None else int(active_kv[0].shape[-2])
        q, k_new, v_new = self._project_qkv(chunk_ids, past_len=past_len)
        if active_kv is not None:
            k_all = torch.cat([active_kv[0], k_new], dim=-2)
            v_all = torch.cat([active_kv[1], v_new], dim=-2)
        else:
            k_all, v_all = k_new, v_new
        next_kv = (k_all, v_all)
        if self.reuse_stale_cache:
            self._sticky_kv = next_kv
        logits = self._attend(q, k_all, v_all, past_len=past_len)
        return logits, next_kv


def _run_kv_case(*, rope_ignores_past: bool = False, reuse_stale_cache: bool = False) -> CheckReport:
    torch.manual_seed(0)
    decoder = _TinyRoPEDecoder(
        rope_ignores_past=rope_ignores_past,
        reuse_stale_cache=reuse_stale_cache,
    )
    tokens = torch.tensor([[1, 7, 13, 4, 19, 25]], dtype=torch.long)
    return check_kv_cache_parity(decoder.full_forward, decoder.step_forward, tokens)


def case_kv01_red() -> CheckReport:
    """RED: Cached decode computes RoPE from position 0 instead of past_len offset."""
    return _run_kv_case(rope_ignores_past=True)


def case_kv01_green() -> CheckReport:
    """GREEN: Cached decode offsets RoPE positions by past_len, matching full prefill."""
    return _run_kv_case(rope_ignores_past=False)


def case_kv02_red() -> CheckReport:
    """RED: Decoder reuses stale instance KV cache when caller passes past_kv=None."""
    return _run_kv_case(reuse_stale_cache=True)


def case_kv02_green() -> CheckReport:
    """GREEN: Decoder resets KV cache cleanly whenever past_kv is None."""
    return _run_kv_case(reuse_stale_cache=False)
