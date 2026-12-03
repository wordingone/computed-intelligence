# Verifiers & Audit Command

**What the verifiers are:** Deterministic CPU-first Python ML/systems checks covering `grad_flow` (bypassed submodules, missing/zero grads, in-place autograd errors, pure-BF16 weight freeze), `tensor_math` (SVD rank collapse, non-contiguous stride parity), `causal_eval` (temporal misalignment / future leakage, stochastic eval bypass), `fp8_numerics` (e4m3 scale overflow, float16 scalar downcast opmath, `id()` cache aliasing), `projection_ablation` (unnormalized concept-vector projection), `judge_audit` (self-family majority, swap position bias), `quant_parity`, `toy_task`, and static runtime/systems AST checks.

**When to run one:** Run the single audit command **before** forming or returning a verdict on any Python ML, training, evaluation, quantization, or runtime file (training step, quantization helper, eval harness, or PR patch). Visual inspection alone misses bypassed modules, FP8/FP16 promotion bugs, rank collapse, stride mismatches, and causal shifts.

**Single CLI command:**

```bash
# Installed CLI:
ci-verify audit <path/to/file.py> --format json

# Zero-install from any checkout (POSIX / PowerShell):
PYTHONPATH=<repo_root>/src python -m computed_intelligence audit <path/to/file.py> --format json
# $env:PYTHONPATH="<repo_root>/src"; python -m computed_intelligence audit <path/to/file.py> --format json
```

- Output JSON contains `status` (`"PASS"` or `"FAIL"`), `findings[].code` (exact fault code), `findings[].message`, and `findings[].evidence`.
- Exit codes: `0` = PASS (`0` findings), `1` = FAIL (findings reported), `2` = invalid/missing file.
- Use `--static-only` only when dynamic import is unwanted; keep default execution enabled for numerical, autograd, stride, FP8, and causal checks.

## Playbooks & Full Suite

- Playbooks: [`skills/code-first-ml-audit/SKILL.md`](skills/code-first-ml-audit/SKILL.md), [`skills/two-key-verification/SKILL.md`](skills/two-key-verification/SKILL.md)
- Repo benchmark & hygiene: `ci-verify bench`, `ci-verify toy-task`, `ci-verify hygiene .`
