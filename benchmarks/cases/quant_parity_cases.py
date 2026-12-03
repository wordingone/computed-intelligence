"""Planted-fault cases for quant_parity: special-token split drift and broken quantization scale."""

from __future__ import annotations

import numpy as np

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.quant_parity import (
    check_quant_logit_parity,
    check_tokenizer_parity,
)


def _make_toy_vocab() -> tuple[dict[str, int], dict[int, str]]:
    specials = ["<|im_start|>", "<|im_end|>"]
    vocab = {s: idx for idx, s in enumerate(specials)}
    # ASCII printable bytes
    for c in range(32, 127):
        vocab[chr(c)] = len(vocab)
    inv = {v: k for k, v in vocab.items()}
    return vocab, inv


def _encode_atomic(text: str, vocab: dict[str, int]) -> list[int]:
    ids: list[int] = []
    i = 0
    while i < len(text):
        matched = False
        for sp in ("<|im_start|>", "<|im_end|>"):
            if text.startswith(sp, i):
                ids.append(vocab[sp])
                i += len(sp)
                matched = True
                break
        if not matched:
            ids.append(vocab.get(text[i], vocab[" "]))
            i += 1
    return ids


def _encode_broken_specials(text: str, vocab: dict[str, int]) -> list[int]:
    # Fails to recognize special tokens atomically — splits them into raw characters.
    return [vocab.get(ch, vocab[" "]) for ch in text]


def _decode(ids: list[int], inv: dict[int, str]) -> str:
    return "".join(inv[i] for i in ids)


def case_qp01_red() -> CheckReport:
    """RED: candidate tokenizer splits chat special tokens into character IDs."""
    vocab, inv = _make_toy_vocab()
    prompts = ["<|im_start|>user\nhello<|im_end|>", "plain ASCII check 123"]
    return check_tokenizer_parity(
        lambda s: _encode_atomic(s, vocab),
        lambda s: _encode_broken_specials(s, vocab),
        lambda ids: _decode(list(ids), inv),
        lambda ids: _decode(list(ids), inv),
        prompts,
        special_tokens=("<|im_start|>", "<|im_end|>"),
    )


def case_qp01_green() -> CheckReport:
    """GREEN: exact token-ID, round-trip, and atomic special-token parity."""
    vocab, inv = _make_toy_vocab()
    prompts = ["<|im_start|>user\nhello<|im_end|>", "plain ASCII check 123"]
    return check_tokenizer_parity(
        lambda s: _encode_atomic(s, vocab),
        lambda s: _encode_atomic(s, vocab),
        lambda ids: _decode(list(ids), inv),
        lambda ids: _decode(list(ids), inv),
        prompts,
        special_tokens=("<|im_start|>", "<|im_end|>"),
    )


def case_qp02_red() -> CheckReport:
    """RED: broken quantization scale corrupts logits, spiking KL and dropping top-1 agreement."""
    rng = np.random.default_rng(42)
    ref = rng.standard_normal((64, 128)) * 3.0
    targets = np.argmax(ref, axis=-1)
    # Corrupted quantization: aggressive clipping + scale distortion + noise.
    broken = np.clip(np.round(ref / 2.5), -1, 1) * 2.5 + rng.standard_normal(ref.shape) * 1.2
    return check_quant_logit_parity(ref, broken, targets=targets, max_mean_kl=0.05, min_top1_agreement=0.95)


def case_qp02_green() -> CheckReport:
    """GREEN: clean symmetric int8 quantization preserves logit distribution closely."""
    rng = np.random.default_rng(42)
    ref = rng.standard_normal((64, 128)) * 3.0
    targets = np.argmax(ref, axis=-1)
    scale = np.max(np.abs(ref), axis=-1, keepdims=True) / 127.0
    q = np.round(ref / scale) * scale
    return check_quant_logit_parity(ref, q, targets=targets, max_mean_kl=0.05, min_top1_agreement=0.95)
