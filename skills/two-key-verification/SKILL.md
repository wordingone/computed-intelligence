---
name: two-key-verification
description: Two-Key verification gate required before killing an ML hypothesis, retiring an architecture, or disqualifying a model candidate. Separates scientific negative results from bug-confounded runs.
---

# Two-Key Verification

Never accept a hypothesis kill, architecture retirement, or model disqualification on a single author's run log. An implementation defect can make a valid hypothesis look dead; Two-Key verification separates genuine scientific failure from confounded code.

## Gate Requirements (All 6 Must Hold)

1. **Gradient & Master-Weight Integrity (`grad_flow`):** Every intended trainable parameter receives non-zero finite gradients and moves under the actual optimizer dtype and learning rate (no pure-BF16/FP16 ULP freeze, no bypassed submodules, no in-place backward traps).
2. **Numerical Rank & Stride Parity (`tensor_math`):** Every weight/projection initializer has full expected SVD rank (no collapsed outer-product or trigonometric sum init), and custom kernels match reference math on non-contiguous/transposed strides.
3. **Causal Alignment & Eval Integrity (`causal_eval`):** Inputs, actions, and targets are causally aligned at the intended lag, train/eval splits have zero leakage, and evaluation arms deterministically use the trained weights.
4. **Export & Quantization Fidelity (`quant_parity`):** Exported tokenizers preserve exact IDs and atomic special tokens; quantized logits stay within pre-registered KL, top-1, and perplexity tolerances against the FP32/FP16 reference.
5. **Judge Independence & Calibration (`judge_audit`):** No single model family (and never the builder's family) holds >= 50% of judge seats; pairwise judges pass order-swap position-bias tests and reject known-corrupted gold items.
6. **Ground-Truth Toy Task (`toy_task`):** The training loop measurably solves a deterministic CPU synthetic task (`ci-verify toy-task`) in seconds before or alongside the full run.

## Ruling Taxonomy

- **`PASS`:** All 6 gates verified on the exact commit SHA; the experimental verdict stands.
- **`CONFOUNDED`:** One or more gates failed; reclassify the prior negative result as `CONFOUNDED / UNTESTED` until fixed and re-run.
- **`BLOCKED`:** Required code, weights, or judge logs are missing; do not retire the hypothesis until supplied.

## Quick Verification Command

```bash
ci-verify bench --format markdown
ci-verify toy-task --format markdown
```
