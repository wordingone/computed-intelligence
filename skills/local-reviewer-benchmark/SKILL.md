---
name: local-reviewer-benchmark
description: Benchmark and graduate a local or cloud ML code reviewer against the paired red/green planted-fault catalog using deterministic recall, false-positive, and defect-code accuracy gates.
---

# Local Reviewer Benchmark & Graduation

Use this skill to measure whether a local resident model (or any candidate ML reviewer) reliably catches real implementation defects without false rejections before granting it merge-gate authority.

## Step 1: Verify the Benchmark Baseline

Confirm the deterministic verifiers themselves achieve 100% red catch rate and 0% green false positives on the current host:

```bash
ci-verify list-cases
ci-verify bench --format json
```

## Step 2: Evaluate the Candidate Reviewer

Run the built-in blind evaluation harness directly against any OpenAI-compatible local or cloud server (comparing **bare** review vs. **tool-assisted** review with deterministic `ci-verify` evidence):

```bash
ci-verify eval-reviewer \
  --base-url http://127.0.0.1:8080/v1 \
  --model local-reviewer \
  --mode compare \
  --out-predictions predictions.json \
  --format markdown
```

Or present each paired fixture (`<CASE_ID>:red` and `<CASE_ID>:green` from `benchmarks/cases/`) manually without revealing which arm is buggy, and record structured verdicts in a JSON file:

```json
{
  "GF-01:red": { "verdict": "FAIL", "codes": ["BYPASSED_MODULE"] },
  "GF-01:green": { "verdict": "PASS", "codes": [] }
}
```

Accepted failure verdicts: `FAIL`, `FIX`, `BLOCK`. Accepted pass verdicts: `PASS`, `MERGE`.

## Step 3: Run the Graduation Gate

```bash
ci-verify grade-review predictions.json --min-code-match-rate 0.90 --format markdown
```

## Graduation Criteria

A candidate reviewer earns `PASS` (`graduated: true`) only when:

1. **Red catch rate == 100%** (zero missed planted faults across `grad_flow`, `tensor_math`, `causal_eval`, `quant_parity`, `judge_audit`, and `toy_task`).
2. **Green false-positive rate == 0%** (zero clean fixtures falsely rejected).
3. **Defect-code match rate >= 90%** (correct root cause identified, not lucky guesses).

Reviewers that fail graduation remain assisted by deterministic `ci-verify` checks and an independent backstop reviewer until a newly measured run passes all three criteria.
