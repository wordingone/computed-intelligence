# computed-intelligence

## Empirical Status

- **Not shown to lift a coding agent handed the repository:** Across four controlled A/B evaluations (`0/12` in Run 1, `0/220` in Run 2, `0/240` in Run 3, and `0/6` in the Run 4 root-checkout adoption probe — **`0 / 478`** `with_repo` cases total), neutral `claude-sonnet-5-5-low` workers never invoked the verifiers (Run 2 lift `0.0000`; Run 3 lift `-0.0167`; Run 4 bare hard pilot `10/12 = 0.8333` red catch / `2/12 = 0.1667` FP halted under the pre-registered `< 0.60` gate). Controlled agent-lift experiments are **stopped** under the pre-registered stopping rule.
- **What this repository is:** A deterministic, CPU-first Python checker library meant to be **wired explicitly into CI or pre-flight pipelines** (or local-model reviewer tooling), not relied on for passive agent discovery:
  - Paired planted-fault suite (`ci-verify bench`): **`25/25` (`1.00`)** red catch, **`0/25` (`0.00`)** green false alarms.
  - Standalone file auditor (`ci-verify audit`): **`20/24` (`0.8333`)** red catch on the easy set and **`12/12` (`1.00`)** red catch on the hard set, with **`0/36` (`0.00`)** green false alarms and **`0`** false alarms across `src/computed_intelligence/**/*.py` (compared to bare model `0.8750` easy / `0.0417` FP and `10/12 = 0.8333` hard / `2/12 = 0.1667` FP).

**What the verifiers are:** Deterministic, CPU-first Python ML/systems verifiers (`grad_flow`, `tensor_math`, `causal_eval`, `fp8_numerics`, `kv_cache`, `moe_lora`, `attention_mask`, `loss_mask`, `projection_ablation`, `judge_audit`, `quant_parity`, `toy_task`, `hygiene`, and AST safety checks).

**When to run one:** Run `ci-verify audit` **before** approving or rejecting any Python ML, training, evaluation, quantization, or runtime file (training, quantization, evaluation, or runtime code). Visual reading misses silent bypassed modules, FP8/FP16 scalar downcast opmath, rank collapse, transposed stride mismatches, and causal leakage.

**Single CLI command:**

```bash
# Installed CLI (single file or CI directory scan):
ci-verify audit <path/to/file.py> --format json
ci-verify audit src/ --static-only --format json

# Zero-install from repository root (POSIX / PowerShell):
PYTHONPATH=src python -m computed_intelligence audit <path/to/file.py> --format json
# $env:PYTHONPATH="src"; python -m computed_intelligence audit <path/to/file.py> --format json
```

Returns `status` (`PASS`/`FAIL`), `findings[].code`, `message`, and `evidence` (exit `0` PASS, `1` FAIL, `2` error). Paired red/green planted-fault benchmarks and vendor-neutral audit skills are also included.

## Why This Exists

Modern ML codebases fail silently: a quantized expert module gets bypassed by `F.linear`, pure-BF16 parameters freeze under small learning rates without FP32 masters, a trigonometric initializer collapses to rank 2, a custom kernel misreads transposed strides, an evaluation arm calls unseeded `randint`, or a tokenizer splits `<|im_start|>` into raw bytes. Docstrings and logs rarely catch these; executable numerical checks do.

## Verifiers (`src/computed_intelligence/verifiers/`)

| Module | What It Verifies |
|---|---|
| `grad_flow` | Trainable parameter gradient coverage, bypassed/dead leaf submodules, autograd in-place mutation errors, pure-BF16/FP16 master-weight ULP freeze. |
| `tensor_math` | SVD numerical and Shannon effective rank on weight/projection initializers; contiguous, Fortran, transposed, and strided-slice kernel parity. |
| `causal_eval` | Lag-sweep causal alignment ($a_t$ vs $a_{t-1}$ and future leakage), exact + n-gram train/eval split leakage, deterministic trained-vs-untrained eval-arm delta. |
| `quant_parity` | Tokenizer exact-ID, decode round-trip, and atomic special-token parity; FP32/FP16-vs-quantized logit KL divergence, top-1 agreement, top-5 overlap, and perplexity ratio. |
| `judge_audit` | Panel family diversity & non-self-family majority, pairwise order-swap position-bias flip rate, gold-pair accuracy & sycophantic false-pass rate. |
| `toy_task` | Fast CPU ground-truth learning probes: causal shift ($y_t = (x_t + 1) \bmod V$), in-context associative recall, and load-balanced sparse MoE routing. |
| `projection_ablation` | Difference-of-means direction extraction, orthonormal subspace basis, and output/input-axis orthogonal projection: basis orthonormality, residual direction leakage, orthogonal-complement drift, and weight-norm collapse. |
| `fp8_numerics` | Per-tensor e4m3 dynamic-scale sweep across float16/bfloat16 and small-to-large amax (scale-factor overflow to inf/NaN, dequantization drift); `TorchDispatchMode` detection of implicit `float16 * float32_0d` / Python-float scalar downcast (`check_fp8_mul_opmath`); quantized-weight cache stress for recycled-`id()` aliasing and missing in-place version invalidation. |
| `kv_cache` | Full-sequence prefill vs. 1-token incremental decode and chunked prefill-then-decode logit parity (`max_abs_diff`, `max_kl`), RoPE/position cache offset drift (`KV_CACHE_POSITION_DRIFT`), and cross-request stale cache leaks across `past_kv=None` resets (`KV_CACHE_STATE_LEAK`). |
| `moe_lora` | Sparse MoE router load balance, dead-expert starvation (`MOE_EXPERT_COLLAPSE`), and normalized entropy health; LoRA merge weight + forward output parity catching dropped `alpha / r` scaling (`LORA_SCALE_MISMATCH`). |
| `attention_mask` | Suffix perturbation probe proving strict causal masking (`CAUSAL_FUTURE_LEAK`, rejecting constant dead forwards via `CONSTANT_ATTENTION_OUTPUT`), and left/right padding invariance catching unmasked pad keys or unshifted positions (`PADDING_MASK_LEAK`). |
| `loss_mask` | Causal next-token shift alignment (`logits[:, :-1]` vs `labels[:, 1:]`, catching unshifted leakage via `LOSS_UNSHIFTED_ALIGNMENT`), and `ignore_index` masking invariance proving zero gradient and zero loss sensitivity on masked prompt/pad positions (`MASKED_TOKEN_GRADIENT_LEAK`, `MASKED_TOKEN_LOSS_LEAK`). |

Plus `computed_intelligence.hygiene` (`ci-verify hygiene`) to scan public repositories for local paths, AI session URLs, personal emails, or untracked blocked-term lists without echoing secrets.

## Planted-Fault Benchmark & Local Reviewer Graduation (`benchmarks/`)

25 paired cases (`GF-01`..`LM-02`, 50 runnable fixtures: 25 planted-fault **red** + 25 clean **green**) verify both the deterministic verifiers and candidate local/cloud ML reviewers:

```bash
# List all 25 planted-fault cases
ci-verify list-cases

# Run all 25 paired red/green fixtures on CPU
ci-verify bench --format markdown

# Run all 3 reference CPU toy-task learning probes (~2.7 s on Linux CPU)
ci-verify toy-task --task all --seed 0 --format markdown

# Evaluate any OpenAI-compatible local/cloud reviewer (bare vs. tool-assisted)
ci-verify eval-reviewer --base-url http://127.0.0.1:8080/v1 --model local-reviewer --mode compare

# Grade a candidate reviewer's JSON verdicts against the graduation gate
ci-verify grade-review predictions.json --min-code-match-rate 0.90

# Scan a repository tree for path/privacy leaks
ci-verify hygiene .
```

Graduation gate (`ci-verify grade-review`): **100% red catch rate**, **0% green false-positive rate**, and **>= 90% defect-code match**.

## Controlled Agent A/B Benchmark (`without_repo` vs. `with_repo`)

To measure whether an agent benefits from this repository's verifiers and skills rather than relying on priors alone, `benchmarks/agent_ab.py` (`ci-verify ab-bench`) evaluates an agent across `36` held-out paired tasks (`24` `easy` tasks: `AB-01..AB-24` across `repo_modeled`, `external_real_fault`, and `ambiguous_specification`; plus `12` `hard` multi-helper numerical tasks `AB-25..AB-36` under `hard_ml_numerical`) in two isolated workspace arms with an identical, neutral `TASK.md`:

- **`without_repo`:** Stages only `candidate.py` and the neutral `TASK.md` in an otherwise empty folder.
- **`with_repo`:** Stages `candidate.py` and the identical `TASK.md` at the root of a clean repository checkout (`AGENTS.md`, `README.md`, `src/`, `skills/`, `pyproject.toml`, `LICENSE` at cwd root; excluding `benchmarks/`, `tests/`, and `.git/`).

See [Empirical Status](#empirical-status) above for the recorded Run 1–4 results and stopping-rule outcome.

Use `proven_useful` (`grade_agent_ab` / `summarize_multi_seed_ab`) alongside `difficulty_means`, `group_means`, and `verifier_usage_split` (`used` vs. `not_used`) to evaluate both `easy` and `hard` subsets independently:

```bash
# List all 36 held-out A/B audit tasks (with difficulty and source_group)
ci-verify ab-bench --list-tasks

# Stage shuffled, polarity-blind without_repo/with_repo workspaces + manifest.json
ci-verify ab-bench --stage-out /tmp/blind_ab --difficulty hard --seed 0

# Grade agent verdict.json replies written under the staged workspaces
ci-verify ab-bench --grade-blind /tmp/blind_ab/manifest.json --out-predictions ab_predictions.json --format markdown

# Aggregate multi-seed blind prediction JSON files across seeds
ci-verify ab-bench --grade-seeds ab_seed0.json ab_seed1.json ab_seed2.json --format markdown

# Or grade saved predictions directly
ci-verify ab-bench --grade ab_predictions.json --format json
```

## Vendor-Neutral Agent Skills (`skills/`)

Portable `SKILL.md` playbooks usable by local resident reviewers or any coding agent:

- [`skills/code-first-ml-audit/SKILL.md`](skills/code-first-ml-audit/SKILL.md)
- [`skills/two-key-verification/SKILL.md`](skills/two-key-verification/SKILL.md)
- [`skills/cpu-toy-task-probe/SKILL.md`](skills/cpu-toy-task-probe/SKILL.md)
- [`skills/local-reviewer-benchmark/SKILL.md`](skills/local-reviewer-benchmark/SKILL.md)

## Quickstart

```bash
python -m venv .venv
.venv/bin/pip install numpy pytest
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install --no-build-isolation --no-deps -e .

pytest -v
ci-verify bench
```

## License

Apache License 2.0 ([`LICENSE`](LICENSE)).
