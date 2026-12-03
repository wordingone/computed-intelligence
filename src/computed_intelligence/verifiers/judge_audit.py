"""Evaluation judge independence, position-bias swap, and gold-pair calibration verifiers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import time
from typing import Any

from computed_intelligence.types import CheckReport, CheckStatus, Finding


def check_panel_independence(
    judges: Sequence[str | Mapping[str, Any]],
    *,
    builder_family: str | None = None,
    max_single_family_share: float = 0.5,
    min_distinct_families: int = 2,
) -> CheckReport:
    """Verify an evaluation judge panel is not dominated by the builder's family or one vendor."""
    t0 = time.perf_counter()
    findings: list[Finding] = []
    families: list[str] = []
    for item in judges:
        if isinstance(item, str):
            fam = item.strip().lower()
        else:
            fam = str(item.get("family", "")).strip().lower()
        if fam:
            families.append(fam)

    total = len(families)
    if total == 0:
        findings.append(
            Finding(
                code="EMPTY_JUDGE_PANEL",
                severity="P0",
                message="Judge panel has zero entries.",
            )
        )
        return CheckReport(
            name="judge_audit.independence",
            status=CheckStatus.FAIL,
            metrics={"total_judges": 0},
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    counts = Counter(families)
    distinct = len(counts)
    top_family, top_count = counts.most_common(1)[0]
    top_share = top_count / total

    if distinct < min_distinct_families:
        findings.append(
            Finding(
                code="INSUFFICIENT_FAMILY_DIVERSITY",
                severity="P0",
                message=f"Panel uses only {distinct} model family ({dict(counts)}); need >= {min_distinct_families}.",
                evidence={"family_counts": dict(counts)},
            )
        )

    builder_share = 0.0
    if builder_family is not None:
        bf = builder_family.strip().lower()
        builder_count = counts.get(bf, 0)
        builder_share = builder_count / total
        if builder_share >= 0.5:
            findings.append(
                Finding(
                    code="SELF_FAMILY_MAJORITY",
                    severity="P0",
                    message=(
                        f"Builder family `{bf}` holds {builder_count}/{total} ({builder_share:.1%}) "
                        "of judge seats (author/family must not hold >= 50% of its own evaluation panel)."
                    ),
                    evidence={"builder_family": bf, "builder_share": round(builder_share, 4)},
                )
            )

    if top_share > max_single_family_share:
        findings.append(
            Finding(
                code="FAMILY_CONCENTRATION",
                severity="P0",
                message=(
                    f"Single family `{top_family}` holds {top_count}/{total} ({top_share:.1%}) "
                    f"of judge seats (limit <= {max_single_family_share:.1%})."
                ),
                evidence={"top_family": top_family, "top_share": round(top_share, 4)},
            )
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="judge_audit.independence",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "total_judges": total,
            "distinct_families": distinct,
            "top_family": top_family,
            "top_share": round(top_share, 4),
            "builder_share": round(builder_share, 4),
        },
        findings=findings,
        duration_ms=duration_ms,
    )


def check_position_bias(
    forward_winners: Sequence[str],
    swapped_winners: Sequence[str],
    *,
    max_flip_rate: float = 0.15,
) -> CheckReport:
    """Measure order-swap inconsistency for pairwise judges.

    `forward_winners[i]` is the winner (`"A"`, `"B"`, or `"tie"`) when shown `(A, B)`.
    `swapped_winners[i]` is the winner (`"A"` = first slot, `"B"` = second slot, or `"tie"`)
    when shown `(B, A)`. A consistent judge must invert `"A" <-> "B"` and preserve `"tie"`.
    """
    t0 = time.perf_counter()
    findings: list[Finding] = []
    if len(forward_winners) != len(swapped_winners) or not forward_winners:
        findings.append(
            Finding(
                code="INVALID_SWAP_INPUTS",
                severity="P0",
                message=(
                    f"Expected equal non-empty sequences; got {len(forward_winners)} and {len(swapped_winners)}."
                ),
            )
        )
        return CheckReport(
            name="judge_audit.position_bias",
            status=CheckStatus.FAIL,
            metrics={},
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    expected_invert = {"A": "B", "B": "A", "TIE": "TIE"}
    flips = 0
    first_slot_bias = 0
    for idx, (fwd_raw, swp_raw) in enumerate(zip(forward_winners, swapped_winners)):
        fwd = fwd_raw.strip().upper()
        swp = swp_raw.strip().upper()
        if fwd not in expected_invert or swp not in expected_invert:
            findings.append(
                Finding(
                    code="INVALID_WINNER_LABEL",
                    severity="P0",
                    message=f"Pair #{idx} has unrecognized label ({fwd_raw!r}, {swp_raw!r}); use A/B/tie.",
                    location=f"pair[{idx}]",
                )
            )
            continue
        if swp != expected_invert[fwd]:
            flips += 1
            if fwd == "A" and swp == "A":
                first_slot_bias += 1

    total = len(forward_winners)
    flip_rate = flips / total
    if flip_rate > max_flip_rate:
        findings.append(
            Finding(
                code="POSITION_BIAS",
                severity="P0",
                message=(
                    f"Judge flipped semantic winner on {flips}/{total} ({flip_rate:.1%}) order-swapped pairs "
                    f"(limit <= {max_flip_rate:.1%}; first-slot stickiness={first_slot_bias})."
                ),
                evidence={"flips": flips, "total": total, "flip_rate": round(flip_rate, 4), "first_slot_bias": first_slot_bias},
            )
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="judge_audit.position_bias",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "pairs_checked": total,
            "flips": flips,
            "flip_rate": round(flip_rate, 4),
            "first_slot_bias": first_slot_bias,
        },
        findings=findings,
        duration_ms=duration_ms,
    )


def check_gold_calibration(
    predicted_pass: Sequence[bool],
    gold_pass: Sequence[bool],
    *,
    min_accuracy: float = 0.85,
    max_false_pass_rate: float = 0.10,
) -> CheckReport:
    """Verify judge accuracy and false-pass rate on known-good and known-corrupted gold items."""
    t0 = time.perf_counter()
    findings: list[Finding] = []
    if len(predicted_pass) != len(gold_pass) or not gold_pass:
        findings.append(
            Finding(
                code="INVALID_CALIBRATION_INPUTS",
                severity="P0",
                message=f"Expected equal non-empty sequences; got {len(predicted_pass)} and {len(gold_pass)}.",
            )
        )
        return CheckReport(
            name="judge_audit.calibration",
            status=CheckStatus.FAIL,
            metrics={},
            findings=findings,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    total = len(gold_pass)
    correct = sum(1 for p, g in zip(predicted_pass, gold_pass) if bool(p) == bool(g))
    negatives = sum(1 for g in gold_pass if not g)
    false_passes = sum(1 for p, g in zip(predicted_pass, gold_pass) if bool(p) and not bool(g))

    accuracy = correct / total
    false_pass_rate = (false_passes / negatives) if negatives > 0 else 0.0

    if accuracy < min_accuracy:
        findings.append(
            Finding(
                code="LOW_JUDGE_ACCURACY",
                severity="P0",
                message=f"Judge accuracy on gold items is {correct}/{total} ({accuracy:.1%} < {min_accuracy:.1%}).",
                evidence={"accuracy": round(accuracy, 4), "min_accuracy": min_accuracy},
            )
        )
    if negatives > 0 and false_pass_rate > max_false_pass_rate:
        findings.append(
            Finding(
                code="SYCOPHANTIC_FALSE_PASS",
                severity="P0",
                message=(
                    f"Judge passed {false_passes}/{negatives} ({false_pass_rate:.1%}) known-bad items "
                    f"(limit <= {max_false_pass_rate:.1%})."
                ),
                evidence={"false_passes": false_passes, "negatives": negatives, "false_pass_rate": round(false_pass_rate, 4)},
            )
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="judge_audit.calibration",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "items": total,
            "accuracy": round(accuracy, 4),
            "negatives": negatives,
            "false_passes": false_passes,
            "false_pass_rate": round(false_pass_rate, 4),
        },
        findings=findings,
        duration_ms=duration_ms,
    )
