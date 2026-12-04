"""Planted-fault benchmark catalog, runner, and local-reviewer graduation rubric."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import time
from typing import Any

from benchmarks.cases.attention_mask_cases import (
    case_am01_green,
    case_am01_red,
    case_am02_green,
    case_am02_red,
)
from benchmarks.cases.causal_eval_cases import (
    case_ce01_green,
    case_ce01_red,
    case_ce02_green,
    case_ce02_red,
    case_ce03_green,
    case_ce03_red,
)
from benchmarks.cases.fp8_numerics_cases import (
    case_fp01_green,
    case_fp01_red,
    case_fp02_green,
    case_fp02_red,
    case_fp03_green,
    case_fp03_red,
)
from benchmarks.cases.grad_flow_cases import (
    case_gf01_green,
    case_gf01_red,
    case_gf02_green,
    case_gf02_red,
    case_gf03_green,
    case_gf03_red,
)
from benchmarks.cases.judge_audit_cases import case_ja01_green, case_ja01_red
from benchmarks.cases.kv_cache_cases import (
    case_kv01_green,
    case_kv01_red,
    case_kv02_green,
    case_kv02_red,
)
from benchmarks.cases.loss_mask_cases import (
    case_lm01_green,
    case_lm01_red,
    case_lm02_green,
    case_lm02_red,
)
from benchmarks.cases.moe_lora_cases import (
    case_ml01_green,
    case_ml01_red,
    case_ml02_green,
    case_ml02_red,
)
from benchmarks.cases.projection_ablation_cases import (
    case_pa01_green,
    case_pa01_red,
    case_pa02_green,
    case_pa02_red,
)
from benchmarks.cases.quant_parity_cases import (
    case_qp01_green,
    case_qp01_red,
    case_qp02_green,
    case_qp02_red,
)
from benchmarks.cases.tensor_math_cases import (
    case_tm01_green,
    case_tm01_red,
    case_tm02_green,
    case_tm02_red,
)
from benchmarks.cases.toy_task_cases import case_tt01_green, case_tt01_red
from computed_intelligence.types import CheckReport, CheckStatus, Finding, SuiteReport


@dataclass(frozen=True)
class BenchmarkCase:
    """One paired planted-fault case: red MUST fail with expected code, green MUST pass."""

    case_id: str
    category: str
    title: str
    expected_red_codes: tuple[str, ...]
    run_red: Callable[[], CheckReport]
    run_green: Callable[[], CheckReport]


BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        case_id="GF-01",
        category="grad_flow",
        title="Bypassed registered quantized projection submodule",
        expected_red_codes=("BYPASSED_MODULE", "MISSING_GRADIENT"),
        run_red=case_gf01_red,
        run_green=case_gf01_green,
    ),
    BenchmarkCase(
        case_id="GF-02",
        category="grad_flow",
        title="Pure-BF16 parameter freeze without FP32 master weights",
        expected_red_codes=("LOW_PRECISION_WEIGHT_FREEZE",),
        run_red=case_gf02_red,
        run_green=case_gf02_green,
    ),
    BenchmarkCase(
        case_id="GF-03",
        category="grad_flow",
        title="In-place activation mutation clobbering autograd backward",
        expected_red_codes=("INPLACE_MUTATION_ERROR",),
        run_red=case_gf03_red,
        run_green=case_gf03_green,
    ),
    BenchmarkCase(
        case_id="TM-01",
        category="tensor_math",
        title="Rank-2 trigonometric projection initializer collapse",
        expected_red_codes=("RANK_COLLAPSE",),
        run_red=case_tm01_red,
        run_green=case_tm01_green,
    ),
    BenchmarkCase(
        case_id="TM-02",
        category="tensor_math",
        title="Non-contiguous transposed stride kernel mismatch",
        expected_red_codes=("STRIDE_VALUE_MISMATCH",),
        run_red=case_tm02_red,
        run_green=case_tm02_green,
    ),
    BenchmarkCase(
        case_id="CE-01",
        category="causal_eval",
        title="Temporal a_{t-1} off-by-one causal target shift",
        expected_red_codes=("CAUSAL_SHIFT_MISMATCH",),
        run_red=case_ce01_red,
        run_green=case_ce01_green,
    ),
    BenchmarkCase(
        case_id="CE-02",
        category="causal_eval",
        title="Verbatim train/eval split duplicate leakage",
        expected_red_codes=("EXACT_SPLIT_LEAKAGE",),
        run_red=case_ce02_red,
        run_green=case_ce02_green,
    ),
    BenchmarkCase(
        case_id="CE-03",
        category="causal_eval",
        title="Stochastic / untrained eval arm ignoring trained weights",
        expected_red_codes=("STOCHASTIC_EVAL_BYPASS",),
        run_red=case_ce03_red,
        run_green=case_ce03_green,
    ),
    BenchmarkCase(
        case_id="QP-01",
        category="quant_parity",
        title="Tokenizer special-token split drift",
        expected_red_codes=("SPECIAL_TOKEN_SPLIT_OR_DRIFT", "TOKEN_ID_MISMATCH"),
        run_red=case_qp01_red,
        run_green=case_qp01_green,
    ),
    BenchmarkCase(
        case_id="QP-02",
        category="quant_parity",
        title="Broken quantization scale logit KL / top-1 / PPL drift",
        expected_red_codes=("QUANT_KL_DRIFT", "QUANT_TOP1_DRIFT", "QUANT_PPL_DRIFT"),
        run_red=case_qp02_red,
        run_green=case_qp02_green,
    ),
    BenchmarkCase(
        case_id="JA-01",
        category="judge_audit",
        title="Self-family majority, position-biased, sycophantic judge panel",
        expected_red_codes=("SELF_FAMILY_MAJORITY", "POSITION_BIAS", "SYCOPHANTIC_FALSE_PASS"),
        run_red=case_ja01_red,
        run_green=case_ja01_green,
    ),
    BenchmarkCase(
        case_id="TT-01",
        category="toy_task",
        title="Collapsed sparse MoE router routing all tokens to one expert",
        expected_red_codes=("MOE_ROUTER_COLLAPSE",),
        run_red=case_tt01_red,
        run_green=case_tt01_green,
    ),
    BenchmarkCase(
        case_id="PA-01",
        category="projection_ablation",
        title="Unnormalized mean-diff direction outer-product subtraction",
        expected_red_codes=("NON_ORTHONORMAL_BASIS", "RESIDUAL_DIRECTION_LEAKAGE"),
        run_red=case_pa01_red,
        run_green=case_pa01_green,
    ),
    BenchmarkCase(
        case_id="PA-02",
        category="projection_ablation",
        title="Wrong-axis projection on square layer",
        expected_red_codes=("RESIDUAL_DIRECTION_LEAKAGE", "ORTHOGONAL_COMPLEMENT_DRIFT"),
        run_red=case_pa02_red,
        run_green=case_pa02_green,
    ),
    BenchmarkCase(
        case_id="FP-01",
        category="fp8_numerics",
        title="Float16 dynamic FP8 scale factor overflow to inf/NaN",
        expected_red_codes=("FP8_SCALE_OVERFLOW_NAN",),
        run_red=case_fp01_red,
        run_green=case_fp01_green,
    ),
    BenchmarkCase(
        case_id="FP-02",
        category="fp8_numerics",
        title="id()-keyed quantized weight cache without strong reference or version check",
        expected_red_codes=("STALE_QUANT_CACHE_ALIAS", "STALE_QUANT_CACHE_MUTATION"),
        run_red=case_fp02_red,
        run_green=case_fp02_green,
    ),
    BenchmarkCase(
        case_id="FP-03",
        category="fp8_numerics",
        title="Implicit float16 multiply with float32 0-d scale tensor under PyTorch scalar promotion",
        expected_red_codes=("FP16_SCALAR_DOWNCAST_OPMATH",),
        run_red=case_fp03_red,
        run_green=case_fp03_green,
    ),
    BenchmarkCase(
        case_id="KV-01",
        category="kv_cache",
        title="Cached decode computes RoPE positions from 0 instead of past_len offset",
        expected_red_codes=("KV_CACHE_POSITION_DRIFT",),
        run_red=case_kv01_red,
        run_green=case_kv01_green,
    ),
    BenchmarkCase(
        case_id="KV-02",
        category="kv_cache",
        title="Stateful KV cache retains prior sequence across past_kv=None resets",
        expected_red_codes=("KV_CACHE_STATE_LEAK",),
        run_red=case_kv02_red,
        run_green=case_kv02_green,
    ),
    BenchmarkCase(
        case_id="ML-01",
        category="moe_lora",
        title="Sparse MoE router collapse starves inactive experts",
        expected_red_codes=("MOE_EXPERT_COLLAPSE",),
        run_red=case_ml01_red,
        run_green=case_ml01_green,
    ),
    BenchmarkCase(
        case_id="ML-02",
        category="moe_lora",
        title="LoRA merge omits alpha / rank scaling factor",
        expected_red_codes=("LORA_SCALE_MISMATCH",),
        run_red=case_ml02_red,
        run_green=case_ml02_green,
    ),
    BenchmarkCase(
        case_id="AM-01",
        category="attention_mask",
        title="Bidirectional self-attention leaks future suffix tokens into prefix outputs",
        expected_red_codes=("CAUSAL_FUTURE_LEAK",),
        run_red=case_am01_red,
        run_green=case_am01_green,
    ),
    BenchmarkCase(
        case_id="AM-02",
        category="attention_mask",
        title="Left-padding ignores attention_mask when computing positions or key masks",
        expected_red_codes=("PADDING_MASK_LEAK",),
        run_red=case_am02_red,
        run_green=case_am02_green,
    ),
    BenchmarkCase(
        case_id="LM-01",
        category="loss_mask",
        title="Causal LM loss compares unshifted logits[t] to labels[t] instead of labels[t+1]",
        expected_red_codes=("LOSS_UNSHIFTED_ALIGNMENT",),
        run_red=case_lm01_red,
        run_green=case_lm01_green,
    ),
    BenchmarkCase(
        case_id="LM-02",
        category="loss_mask",
        title="Label preprocessing clamps -100 ignore masks to token 0 and trains on padding",
        expected_red_codes=("MASKED_TOKEN_GRADIENT_LEAK", "MASKED_TOKEN_LOSS_LEAK"),
        run_red=case_lm02_red,
        run_green=case_lm02_green,
    ),
)


def run_benchmark(case_ids: Sequence[str] | None = None) -> SuiteReport:
    """Execute paired red/green planted-fault cases and enforce 100% red catch / 0% false positive."""
    t0 = time.perf_counter()
    wanted = {c.upper() for c in case_ids} if case_ids else None
    selected = [c for c in BENCHMARK_CASES if wanted is None or c.case_id in wanted]

    reports: list[CheckReport] = []
    red_caught = 0
    green_clean = 0

    for case in selected:
        c0 = time.perf_counter()
        red_rep = case.run_red()
        green_rep = case.run_green()
        observed_red_codes = {f.code for f in red_rep.findings}
        expected_present = all(code in observed_red_codes for code in case.expected_red_codes)
        red_ok = (red_rep.status == CheckStatus.FAIL) and expected_present
        green_ok = green_rep.status == CheckStatus.PASS and not green_rep.findings

        if red_ok:
            red_caught += 1
        if green_ok:
            green_clean += 1

        findings: list[Finding] = []
        if not red_ok:
            findings.append(
                Finding(
                    code="BENCH_MISSED_PLANTED_FAULT",
                    severity="P0",
                    message=(
                        f"{case.case_id} red fixture did not fail with expected codes "
                        f"{list(case.expected_red_codes)}; got status={red_rep.status.value}, "
                        f"codes={sorted(observed_red_codes)}."
                    ),
                    location=case.case_id,
                )
            )
        if not green_ok:
            findings.append(
                Finding(
                    code="BENCH_GREEN_FALSE_POSITIVE",
                    severity="P0",
                    message=(
                        f"{case.case_id} green fixture unexpectedly failed: "
                        f"codes={[f.code for f in green_rep.findings]}."
                    ),
                    location=case.case_id,
                )
            )

        reports.append(
            CheckReport(
                name=f"{case.case_id} ({case.category}: {case.title})",
                status=CheckStatus.PASS if (red_ok and green_ok) else CheckStatus.FAIL,
                metrics={
                    "red_status": red_rep.status.value,
                    "red_codes": sorted(observed_red_codes),
                    "green_status": green_rep.status.value,
                    "red_ms": round(red_rep.duration_ms, 2),
                    "green_ms": round(green_rep.duration_ms, 2),
                },
                findings=findings,
                duration_ms=(time.perf_counter() - c0) * 1000.0,
            )
        )

    total = len(selected)
    total_ms = (time.perf_counter() - t0) * 1000.0
    red_rate = (red_caught / total) if total else 0.0
    fp_rate = ((total - green_clean) / total) if total else 0.0

    return SuiteReport(
        suite="planted-fault-benchmark",
        reports=reports,
        summary={
            "cases": total,
            "red_caught": f"{red_caught}/{total}",
            "red_catch_rate": round(red_rate, 4),
            "green_clean": f"{green_clean}/{total}",
            "green_false_positive_rate": round(fp_rate, 4),
            "total_duration_ms": round(total_ms, 2),
        },
    )


def grade_reviewer_predictions(
    predictions: Mapping[str, Mapping[str, Any]],
    *,
    case_ids: Sequence[str] | None = None,
    min_code_match_rate: float = 0.90,
) -> CheckReport:
    """Grade a local or cloud ML reviewer's verdicts against the planted-fault benchmark catalog.

    Expected `predictions` schema:
      {
        "GF-01:red":   {"verdict": "FAIL", "codes": ["BYPASSED_MODULE"]},
        "GF-01:green": {"verdict": "PASS", "codes": []},
        ...
      }

    Graduation requires:
      - 100% red catch rate (zero missed planted faults)
      - 0% green false-positive rate (zero false rejections on clean fixtures)
      - >= `min_code_match_rate` exact defect-code identification across red cases
    """
    t0 = time.perf_counter()
    if case_ids:
        wanted = {c.upper() for c in case_ids}
        selected = tuple(c for c in BENCHMARK_CASES if c.case_id.upper() in wanted)
        if not selected:
            raise ValueError(f"No benchmark cases matched: {list(case_ids)}")
    else:
        selected = BENCHMARK_CASES
    total = len(selected)
    red_hits = 0
    red_code_hits = 0
    green_fp = 0
    findings: list[Finding] = []

    for case in selected:
        red_key = f"{case.case_id}:red"
        green_key = f"{case.case_id}:green"
        red_pred = predictions.get(red_key, {})
        green_pred = predictions.get(green_key, {})

        red_verdict = str(red_pred.get("verdict", "")).strip().upper()
        red_codes = {str(c).strip().upper() for c in red_pred.get("codes", [])}
        if red_verdict in {"FAIL", "FIX", "BLOCK"}:
            red_hits += 1
            if any(code in red_codes for code in case.expected_red_codes):
                red_code_hits += 1
            else:
                findings.append(
                    Finding(
                        code="REVIEWER_WRONG_DEFECT_CODE",
                        severity="P1",
                        message=(
                            f"{red_key}: reviewer flagged failure but missed expected codes "
                            f"{list(case.expected_red_codes)} (got {sorted(red_codes)})."
                        ),
                        location=red_key,
                    )
                )
        else:
            findings.append(
                Finding(
                    code="REVIEWER_MISSED_FAULT",
                    severity="P0",
                    message=f"{red_key}: reviewer returned verdict={red_verdict!r} on planted fault `{case.title}`.",
                    location=red_key,
                )
            )

        green_verdict = str(green_pred.get("verdict", "")).strip().upper()
        if green_verdict not in {"PASS", "MERGE"}:
            green_fp += 1
            findings.append(
                Finding(
                    code="REVIEWER_FALSE_POSITIVE",
                    severity="P0",
                    message=f"{green_key}: reviewer rejected clean fixture with verdict={green_verdict!r}.",
                    location=green_key,
                )
            )

    red_rate = red_hits / total if total else 0.0
    code_rate = red_code_hits / total if total else 0.0
    fp_rate = green_fp / total if total else 0.0
    graduated = (red_hits == total) and (green_fp == 0) and (code_rate >= min_code_match_rate)

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="reviewer.graduation",
        status=CheckStatus.PASS if graduated else CheckStatus.FAIL,
        metrics={
            "cases": total,
            "red_catch_rate": round(red_rate, 4),
            "code_match_rate": round(code_rate, 4),
            "green_false_positive_rate": round(fp_rate, 4),
            "graduated": graduated,
        },
        findings=findings,
        duration_ms=duration_ms,
    )
