"""Red-before-green tests for CPU toy-task ground-truth learning probes."""

from __future__ import annotations

from typing import Any

from benchmarks.cases.toy_task_cases import case_tt01_green, case_tt01_red
from computed_intelligence.types import CheckStatus
from computed_intelligence.verifiers.toy_task import (
    run_associative_recall_toy,
    run_causal_shift_toy,
    run_sparse_moe_toy,
)


def test_causal_shift_toy_red_and_green() -> None:
    # Broken trainer that never learns (returns constant chance accuracy & flat loss).
    def broken_factory(_v: int, _seed: int):
        def step(_x: Any, _y: Any) -> tuple[float, float]:
            return 2.77, 1.0 / 16.0

        return step

    red = run_causal_shift_toy(broken_factory, steps=10, seed=0)
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "TOY_TASK_FAILED_TO_LEARN" for f in red.findings)

    green = run_causal_shift_toy(seed=0)
    assert green.passed
    assert green.metrics["final_accuracy"] >= 0.90


def test_associative_recall_toy_red_and_green() -> None:
    def broken_factory(_v: int, _p: int, _seed: int):
        def step(_seq: Any, _tgt: Any) -> tuple[float, float]:
            return 2.77, 0.0625

        return step

    red = run_associative_recall_toy(broken_factory, steps=10, seed=0)
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "TOY_RECALL_FAILED" for f in red.findings)

    green = run_associative_recall_toy(seed=0)
    assert green.passed
    assert green.metrics["final_accuracy"] >= 0.85


def test_sparse_moe_toy_red_and_green() -> None:
    red = case_tt01_red()
    assert red.status == CheckStatus.FAIL
    assert any(f.code == "MOE_ROUTER_COLLAPSE" for f in red.findings)

    green = case_tt01_green()
    assert green.passed
    assert green.metrics["active_experts"] >= 3

    # Verify stability on a second seed.
    green2 = run_sparse_moe_toy(seed=1)
    assert green2.passed
