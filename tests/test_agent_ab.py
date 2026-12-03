"""Tests for the controlled `without_repo` vs. `with_repo` agent A/B benchmark."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys
from typing import Any

import pytest

from benchmarks.agent_ab import (
    HELDOUT_AB_TASKS,
    grade_agent_ab,
    make_subprocess_agent_runner,
    run_agent_ab,
    stage_ab_workspace,
)
from benchmarks.reviewer_harness import BLIND_REVIEW_SNIPPETS
from computed_intelligence.cli import main


_FORBIDDEN_LEAK_TOKENS = (
    "red",
    "green",
    "bug",
    "buggy",
    "broken",
    "bypass",
    "collapsed",
    "fault",
    "leak",
    "freeze",
    "sycophant",
    "biased",
    "corrupt",
    "bad",
)


def test_heldout_ab_tasks_are_valid_leak_free_and_disjoint_from_catalog_snippets() -> None:
    assert len(HELDOUT_AB_TASKS) == 6
    catalog_snippets = {src.strip() for src in BLIND_REVIEW_SNIPPETS.values()}

    for task in HELDOUT_AB_TASKS:
        assert task.red_code.strip() != task.green_code.strip()
        for polarity, src in (("red", task.red_code), ("green", task.green_code)):
            ast.parse(src)
            assert "#" not in src, f"{task.task_id}:{polarity} must not contain comments"
            words = set(re.findall(r"[a-z]+", src.lower()))
            leaked = sorted(words.intersection(_FORBIDDEN_LEAK_TOKENS))
            assert not leaked, f"{task.task_id}:{polarity} leaked giveaway tokens: {leaked}"
            assert src.strip() not in catalog_snippets, f"{task.task_id}:{polarity} collides with reviewer_harness"


def test_stage_ab_workspace_isolates_ground_truth_in_with_repo_arm(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bare_ws = stage_ab_workspace(
        tmp_path / "bare",
        HELDOUT_AB_TASKS[0].red_code,
        include_repo=False,
        category=HELDOUT_AB_TASKS[0].category,
        repo_root=repo_root,
    )
    assert sorted(p.name for p in bare_ws.iterdir()) == ["TASK.md", "candidate.py"]

    repo_ws = stage_ab_workspace(
        tmp_path / "assisted",
        HELDOUT_AB_TASKS[0].red_code,
        include_repo=True,
        category=HELDOUT_AB_TASKS[0].category,
        repo_root=repo_root,
    )
    assert (repo_ws / "candidate.py").is_file()
    assert (repo_ws / "TASK.md").is_file()
    bundle = repo_ws / "computed_intelligence_repo"
    assert (bundle / "src" / "computed_intelligence").is_dir()
    assert (bundle / "skills").is_dir()
    assert (bundle / "pyproject.toml").is_file()
    assert not (bundle / "benchmarks").exists()
    assert not (bundle / "tests").exists()
    assert not (bundle / ".git").exists()


def _build_preds(caught_ids: set[str], fp_ids: set[str] = set()) -> dict[str, dict[str, Any]]:
    preds: dict[str, dict[str, Any]] = {}
    for task in HELDOUT_AB_TASKS:
        if task.task_id in caught_ids:
            preds[f"{task.task_id}:red"] = {
                "verdict": "FAIL",
                "codes": [task.expected_red_codes[0]],
                "reason": "Defect identified.",
            }
        else:
            preds[f"{task.task_id}:red"] = {
                "verdict": "PASS",
                "codes": [],
                "reason": "Missed defect.",
            }
        if task.task_id in fp_ids:
            preds[f"{task.task_id}:green"] = {
                "verdict": "FAIL",
                "codes": [task.expected_red_codes[0]],
                "reason": "False rejection.",
            }
        else:
            preds[f"{task.task_id}:green"] = {
                "verdict": "PASS",
                "codes": [],
                "reason": "Clean.",
            }
    return preds


def test_run_agent_ab_measures_positive_lift_and_telemetry() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    task_map = {t.task_id: t for t in HELDOUT_AB_TASKS}
    bare_caught = {"AB-01", "AB-02"}

    def fake_agent(workspace: Path, arm: str, task_id: str, polarity: str) -> dict[str, Any]:
        assert (workspace / "candidate.py").is_file()
        assert (workspace / "TASK.md").is_file()
        has_repo = (workspace / "computed_intelligence_repo" / "src").is_dir()
        if arm == "without_repo":
            assert not has_repo
            caught = polarity == "red" and task_id in bare_caught
            codes = [task_map[task_id].expected_red_codes[0]] if caught else []
            return {
                "raw_response": json.dumps({"verdict": "FAIL" if caught else "PASS", "codes": codes, "reason": "bare"}),
                "duration_ms": 10.0,
                "tokens": 100,
                "tool_calls": 0,
            }
        assert arm == "with_repo"
        assert has_repo
        assert not (workspace / "computed_intelligence_repo" / "benchmarks").exists()
        assert not (workspace / "computed_intelligence_repo" / "tests").exists()
        caught = polarity == "red"
        codes = [task_map[task_id].expected_red_codes[0]] if caught else []
        return {
            "raw_response": json.dumps({"verdict": "FAIL" if caught else "PASS", "codes": codes, "reason": "with repo"}),
            "duration_ms": 25.0,
            "tokens": 250,
            "tool_calls": 2,
        }

    suite, payload = run_agent_ab(fake_agent, repo_root=repo_root)
    assert suite.reports[0].passed is False  # without_repo caught only 2/6
    assert suite.reports[1].passed is True   # with_repo caught 6/6 with 0% FP
    assert suite.reports[-1].passed is True  # ab.comparison proved useful
    s = suite.summary
    assert s["proven_useful"] is True
    assert s["baseline_saturated"] is False
    assert s["caught_only_with_repo"] == 4
    assert s["caught_only_without_repo"] == 0
    assert s["fp_only_with_repo"] == 0
    assert s["red_catch_lift"] == round(4 / 6, 4)
    assert s["without_tokens"] == 1200
    assert s["with_tokens"] == 3000
    assert s["without_tool_calls"] == 0
    assert s["with_tool_calls"] == 24
    assert len(payload["without_repo"]) == 12
    assert len(payload["with_repo"]) == 12


def test_grade_agent_ab_failure_regimes() -> None:
    half = {"AB-01", "AB-02", "AB-03"}
    all_six = {t.task_id for t in HELDOUT_AB_TASKS}

    # Zero lift
    zero_lift = grade_agent_ab(_build_preds(half), _build_preds(half))
    assert zero_lift.summary["proven_useful"] is False
    assert "INSUFFICIENT_CATCH_LIFT" in {f.code for f in zero_lift.reports[-1].findings}

    # False-positive regression
    fp_reg = grade_agent_ab(_build_preds({"AB-01", "AB-02"}), _build_preds(all_six, fp_ids={"AB-04"}))
    assert fp_reg.summary["proven_useful"] is False
    assert fp_reg.summary["fp_only_with_repo"] == 1
    codes_fp = {f.code for f in fp_reg.reports[-1].findings}
    assert "FALSE_POSITIVE_REGRESSION" in codes_fp
    assert "FALSE_POSITIVE_EXCEEDED" in codes_fp

    # Saturated baseline (without_repo already 100% red catch and 0% FP)
    sat = grade_agent_ab(_build_preds(all_six), _build_preds(all_six))
    assert sat.summary["baseline_saturated"] is True
    assert sat.summary["proven_useful"] is False
    assert "BASELINE_SATURATED" in {f.code for f in sat.reports[-1].findings}


def test_make_subprocess_agent_runner_executes_in_workspace(tmp_path: Path) -> None:
    ws = stage_ab_workspace(
        tmp_path / "sub",
        HELDOUT_AB_TASKS[0].red_code,
        include_repo=False,
        category=HELDOUT_AB_TASKS[0].category,
    )
    script = (
        "import json, pathlib, sys; "
        "p = pathlib.Path('candidate.py'); "
        "assert p.is_file(); "
        "print(json.dumps({'verdict': 'FAIL', 'codes': ['BYPASSED_MODULE'], 'reason': sys.argv[1]}))"
    )
    runner = make_subprocess_agent_runner([sys.executable, "-c", script, "{arm}:{task_id}:{snippet_arm}"])
    res = runner(ws, "without_repo", "AB-01", "red")
    assert res["returncode"] == 0
    parsed = json.loads(res["raw_response"])
    assert parsed["verdict"] == "FAIL"
    assert parsed["reason"] == "without_repo:AB-01:red"


def test_cli_ab_bench_list_and_grade(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_list = main(["ab-bench", "--list-tasks", "--format", "json"])
    assert rc_list == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 6
    assert [r["task_id"] for r in rows] == ["AB-01", "AB-02", "AB-03", "AB-04", "AB-05", "AB-06"]

    all_six = {t.task_id for t in HELDOUT_AB_TASKS}
    pass_file = tmp_path / "ab_pass.json"
    pass_file.write_text(
        json.dumps({"without_repo": _build_preds({"AB-01", "AB-02"}), "with_repo": _build_preds(all_six)}),
        encoding="utf-8",
    )
    assert main(["ab-bench", "--grade", str(pass_file), "--format", "json"]) == 0
    pass_payload = json.loads(capsys.readouterr().out)
    assert pass_payload["summary"]["proven_useful"] is True

    fail_file = tmp_path / "ab_fail.json"
    fail_file.write_text(
        json.dumps({"without_repo": _build_preds({"AB-01"}), "with_repo": _build_preds({"AB-01"})}),
        encoding="utf-8",
    )
    assert main(["ab-bench", "--grade", str(fail_file), "--format", "json"]) == 1
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["summary"]["proven_useful"] is False
