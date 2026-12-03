---
name: code-first-ml-audit
description: Code-first ML and scientific verification protocol. Read executable training, model, quantization, and evaluation code before trusting docstrings, markdown specs, or run receipts.
---

# Code-First ML Audit

Use this skill before approving a long GPU run, merging training/model/quantization/evaluation changes, or accepting a negative experimental verdict.

## Core Rule

**Executable code is the only ground truth.** Docstrings, READMEs, PR summaries, and JSON receipts describe intent, not execution. Read the code path that actually runs on tensors first, then compare it to the claim.

## 5-Step Audit Procedure

1. **Trace the forward and backward tensor path:**
   - Verify every registered trainable submodule is called in `forward` (no dead/bypassed quantized wrappers or unused heads).
   - Verify every trainable parameter receives non-`None`, finite, non-zero gradients and updates under the real optimizer precision (check pure BF16/FP16 parameter freeze without FP32 master weights).
   - Run `computed_intelligence.verifiers.grad_flow.check_grad_flow(...)`.
2. **Inspect initializers, shapes, and kernel strides:**
   - Compute SVD numerical and effective rank on every non-trivial weight/projection initializer (`check_matrix_rank`).
   - Test custom kernels and FFI/Triton ops on contiguous, Fortran-ordered, transposed, and strided views (`check_stride_parity`).
3. **Verify causal alignment and evaluation integrity:**
   - Check lag predictability of `(features, targets)` to rule out $a_{t-1}$ off-by-one shifts and future leakage (`check_causal_alignment`).
   - Hash-check train vs. eval/test splits for verbatim and n-gram leakage (`check_split_leakage`).
   - Confirm the evaluation arm is deterministic and actually changes output when trained weights are swapped for untrained reference weights (`check_eval_uses_trained_weights`).
4. **Verify export, tokenizer, and quantization parity:**
   - Verify exact token-ID match, decode round-trip, and single-ID special-token integrity between reference and runtime tokenizers (`check_tokenizer_parity`).
   - Compare FP32/FP16 logits against quantized logits on KL divergence, top-1 agreement, top-5 overlap, and perplexity ratio (`check_quant_logit_parity`).
5. **Report concrete defects only:**
   - Output `VERDICT: MERGE`, `VERDICT: FIX`, or `VERDICT: BLOCK`.
   - Cite every defect as `path:line - minimal input or numerical measurement that reproduces it`.
   - Explicitly list what was **not** executed (e.g., CUDA kernel hardware run, full-scale convergence).
