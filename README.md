# computed-intelligence

Deterministic, CPU-first ML/AI verification tools, paired red/green planted-fault benchmarks, and vendor-neutral audit skills.

Built to catch silent ML implementation bugs in seconds on CPU before long GPU runs—and to give local resident ML reviewers a deterministic toolset and graduation benchmark.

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

Plus `computed_intelligence.hygiene` (`ci-verify hygiene`) to scan public repositories for local paths, AI session URLs, personal emails, or untracked blocked-term lists without echoing secrets.

## Planted-Fault Benchmark & Local Reviewer Graduation (`benchmarks/`)

12 paired cases (`GF-01`..`TT-01`, 24 runnable fixtures: 12 planted-fault **red** + 12 clean **green**) verify both the deterministic verifiers and candidate local/cloud ML reviewers:

```bash
# List all 12 planted-fault cases
ci-verify list-cases

# Run all 12 paired red/green fixtures on CPU (~2.3 s on Linux CPU)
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
