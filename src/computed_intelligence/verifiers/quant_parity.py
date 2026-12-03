"""Tokenizer round-trip / special-token parity and quantized-vs-reference logit fidelity verifiers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import time
from typing import Any

import numpy as np

from computed_intelligence.types import CheckReport, CheckStatus, Finding


def check_tokenizer_parity(
    ref_encode: Callable[[str], Sequence[int]],
    cand_encode: Callable[[str], Sequence[int]],
    ref_decode: Callable[[Sequence[int]], str],
    cand_decode: Callable[[Sequence[int]], str],
    prompts: Sequence[str],
    *,
    special_tokens: Sequence[str] = (),
) -> CheckReport:
    """Verify exact token-ID parity, decode round-trip parity, and atomic special-token encoding.

    Catches silent export mismatches (e.g. HuggingFace vs GGUF/runtime tokenizers) where
    special tokens split into subwords or whitespace/Unicode normalizes differently.
    """
    t0 = time.perf_counter()
    findings: list[Finding] = []
    exact_id_matches = 0
    roundtrip_matches = 0

    for idx, prompt in enumerate(prompts):
        ref_ids = list(ref_encode(prompt))
        cand_ids = list(cand_encode(prompt))
        if ref_ids == cand_ids:
            exact_id_matches += 1
        else:
            findings.append(
                Finding(
                    code="TOKEN_ID_MISMATCH",
                    severity="P0",
                    message=(
                        f"Prompt #{idx} encoded differently: ref len={len(ref_ids)} vs cand len={len(cand_ids)}."
                    ),
                    location=f"prompt[{idx}]",
                    evidence={"ref_ids": ref_ids[:16], "cand_ids": cand_ids[:16]},
                )
            )

        ref_text = ref_decode(ref_ids)
        cand_text = cand_decode(cand_ids)
        if ref_text == cand_text:
            roundtrip_matches += 1
        else:
            findings.append(
                Finding(
                    code="TOKEN_DECODE_MISMATCH",
                    severity="P0",
                    message=f"Prompt #{idx} decoded text diverged between reference and candidate.",
                    location=f"prompt[{idx}]",
                    evidence={"ref_text": ref_text[:80], "cand_text": cand_text[:80]},
                )
            )

    special_failures = 0
    for tok in special_tokens:
        ref_ids = list(ref_encode(tok))
        cand_ids = list(cand_encode(tok))
        if len(cand_ids) != 1 or cand_ids != ref_ids:
            special_failures += 1
            findings.append(
                Finding(
                    code="SPECIAL_TOKEN_SPLIT_OR_DRIFT",
                    severity="P0",
                    message=(
                        f"Special token `{tok}` did not encode as matching single ID: "
                        f"ref={ref_ids}, cand={cand_ids}."
                    ),
                    location=tok,
                    evidence={"ref_ids": ref_ids, "cand_ids": cand_ids},
                )
            )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="quant_parity.tokenizer",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "prompts_checked": len(prompts),
            "exact_id_matches": exact_id_matches,
            "roundtrip_matches": roundtrip_matches,
            "special_tokens_checked": len(special_tokens),
            "special_token_failures": special_failures,
        },
        findings=findings,
        duration_ms=duration_ms,
    )


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def check_quant_logit_parity(
    ref_logits: Any,
    quant_logits: Any,
    *,
    targets: Any | None = None,
    max_mean_kl: float = 0.05,
    min_top1_agreement: float = 0.95,
    min_top5_overlap: float = 0.90,
    max_ppl_ratio: float = 1.05,
) -> CheckReport:
    """Compare FP32/FP16 reference logits against quantized logits on exact distributional metrics.

    Computes forward KL(P_ref || P_quant), top-1 argmax agreement, top-5 set overlap,
    cosine similarity, and (when `targets` is supplied) perplexity ratio PPL_quant / PPL_ref.
    """
    t0 = time.perf_counter()
    ref = np.asarray(ref_logits, dtype=np.float64)
    qnt = np.asarray(quant_logits, dtype=np.float64)
    findings: list[Finding] = []

    if ref.shape != qnt.shape or ref.ndim < 1:
        findings.append(
            Finding(
                code="LOGIT_SHAPE_MISMATCH",
                severity="P0",
                message=f"Shape mismatch: ref {ref.shape} vs quant {qnt.shape}.",
            )
        )
        return CheckReport(
            name="quant_parity.logits",
            status=CheckStatus.FAIL,
            metrics={},
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if not np.isfinite(ref).all() or not np.isfinite(qnt).all():
        findings.append(
            Finding(
                code="NON_FINITE_LOGITS",
                severity="P0",
                message="Reference or quantized logits contain NaN or Inf.",
            )
        )
        return CheckReport(
            name="quant_parity.logits",
            status=CheckStatus.FAIL,
            metrics={},
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    vocab = ref.shape[-1]
    ref_2d = ref.reshape(-1, vocab)
    qnt_2d = qnt.reshape(-1, vocab)
    n_pos = ref_2d.shape[0]

    log_p = _log_softmax(ref_2d)
    log_q = _log_softmax(qnt_2d)
    p = np.exp(log_p)
    kl_per_pos = np.sum(p * (log_p - log_q), axis=-1)
    kl_per_pos = np.maximum(0.0, kl_per_pos)
    mean_kl = float(np.mean(kl_per_pos))
    p99_kl = float(np.percentile(kl_per_pos, 99))

    top1_ref = np.argmax(ref_2d, axis=-1)
    top1_qnt = np.argmax(qnt_2d, axis=-1)
    top1_agree = float(np.mean(top1_ref == top1_qnt))

    k = min(5, vocab)
    ref_topk = np.argpartition(ref_2d, -k, axis=-1)[:, -k:]
    qnt_topk = np.argpartition(qnt_2d, -k, axis=-1)[:, -k:]
    overlaps = [len(set(ref_topk[i].tolist()) & set(qnt_topk[i].tolist())) / k for i in range(n_pos)]
    top5_overlap = float(np.mean(overlaps))

    # Row-wise cosine similarity
    ref_norm = np.linalg.norm(ref_2d, axis=-1)
    qnt_norm = np.linalg.norm(qnt_2d, axis=-1)
    denom = np.maximum(ref_norm * qnt_norm, 1e-12)
    mean_cos = float(np.mean(np.sum(ref_2d * qnt_2d, axis=-1) / denom))

    ppl_ratio: float | None = None
    ref_ppl: float | None = None
    qnt_ppl: float | None = None
    if targets is not None:
        tgt = np.asarray(targets, dtype=np.int64).reshape(-1)
        if tgt.shape[0] != n_pos:
            findings.append(
                Finding(
                    code="TARGET_LENGTH_MISMATCH",
                    severity="P0",
                    message=f"Targets length {tgt.shape[0]} != flattened logit positions {n_pos}.",
                )
            )
        else:
            rows = np.arange(n_pos)
            ref_nll = float(-np.mean(log_p[rows, tgt]))
            qnt_nll = float(-np.mean(log_q[rows, tgt]))
            ref_ppl = math.exp(min(ref_nll, 80.0))
            qnt_ppl = math.exp(min(qnt_nll, 80.0))
            ppl_ratio = qnt_ppl / max(ref_ppl, 1e-12)
            if ppl_ratio > max_ppl_ratio:
                findings.append(
                    Finding(
                        code="QUANT_PPL_DRIFT",
                        severity="P0",
                        message=(
                            f"Quantized perplexity degraded by {ppl_ratio:.4f}x "
                            f"(ref={ref_ppl:.3f}, quant={qnt_ppl:.3f}, max_ratio={max_ppl_ratio:.3f})."
                        ),
                        evidence={"ref_ppl": round(ref_ppl, 4), "quant_ppl": round(qnt_ppl, 4), "ppl_ratio": round(ppl_ratio, 4)},
                    )
                )

    if mean_kl > max_mean_kl:
        findings.append(
            Finding(
                code="QUANT_KL_DRIFT",
                severity="P0",
                message=f"Mean forward KL(ref || quant) = {mean_kl:.5f} exceeds {max_mean_kl:.5f} (p99={p99_kl:.5f}).",
                evidence={"mean_kl": round(mean_kl, 6), "p99_kl": round(p99_kl, 6)},
            )
        )
    if top1_agree < min_top1_agreement:
        findings.append(
            Finding(
                code="QUANT_TOP1_DRIFT",
                severity="P0",
                message=f"Top-1 argmax agreement {top1_agree:.3%} < {min_top1_agreement:.3%}.",
                evidence={"top1_agreement": round(top1_agree, 4)},
            )
        )
    if top5_overlap < min_top5_overlap:
        findings.append(
            Finding(
                code="QUANT_TOP5_DRIFT",
                severity="P1",
                message=f"Top-{k} token overlap {top5_overlap:.3%} < {min_top5_overlap:.3%}.",
                evidence={"top5_overlap": round(top5_overlap, 4)},
            )
        )

    metrics: dict[str, Any] = {
        "positions": n_pos,
        "vocab": vocab,
        "mean_kl": round(mean_kl, 6),
        "p99_kl": round(p99_kl, 6),
        "top1_agreement": round(top1_agree, 4),
        "top5_overlap": round(top5_overlap, 4),
        "mean_cosine": round(mean_cos, 6),
    }
    if ppl_ratio is not None:
        metrics["ref_ppl"] = round(ref_ppl, 4)  # type: ignore[arg-type]
        metrics["quant_ppl"] = round(qnt_ppl, 4)  # type: ignore[arg-type]
        metrics["ppl_ratio"] = round(ppl_ratio, 4)

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="quant_parity.logits",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics=metrics,
        findings=findings,
        duration_ms=duration_ms,
    )
