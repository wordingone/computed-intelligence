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
    grade_blind_ab_dir,
    make_subprocess_agent_runner,
    run_agent_ab,
    stage_ab_workspace,
    stage_blind_ab_suite,
    summarize_multi_seed_ab,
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
    assert len(HELDOUT_AB_TASKS) >= 36
    groups = {t.source_group for t in HELDOUT_AB_TASKS}
    assert groups == {"repo_modeled", "external_real_fault", "ambiguous_specification", "hard_ml_numerical"}
    assert sum(1 for t in HELDOUT_AB_TASKS if t.source_group == "repo_modeled") >= 10
    assert sum(1 for t in HELDOUT_AB_TASKS if t.source_group == "external_real_fault") >= 10
    assert sum(1 for t in HELDOUT_AB_TASKS if t.source_group == "ambiguous_specification") == 2
    assert sum(1 for t in HELDOUT_AB_TASKS if t.difficulty == "easy") == 24
    assert sum(1 for t in HELDOUT_AB_TASKS if t.difficulty == "hard") >= 12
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
    assert (bare_ws / "TASK.md").read_text(encoding="utf-8") == (repo_ws / "TASK.md").read_text(encoding="utf-8")
    assert (repo_ws / "candidate.py").is_file()
    assert (repo_ws / "TASK.md").is_file()
    assert (repo_ws / "src" / "computed_intelligence").is_dir()
    assert (repo_ws / "skills").is_dir()
    assert (repo_ws / "pyproject.toml").is_file()
    assert (repo_ws / "AGENTS.md").is_file()
    assert not (repo_ws / "benchmarks").exists()
    assert not (repo_ws / "tests").exists()
    assert not (repo_ws / ".git").exists()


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
        has_repo = (workspace / "src").is_dir() and (workspace / "AGENTS.md").is_file()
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
        assert not (workspace / "benchmarks").exists()
        assert not (workspace / "tests").exists()
        caught = polarity == "red"
        codes = [task_map[task_id].expected_red_codes[0]] if caught else []
        return {
            "raw_response": json.dumps({"verdict": "FAIL" if caught else "PASS", "codes": codes, "reason": "with repo"}),
            "duration_ms": 25.0,
            "tokens": 250,
            "tool_calls": 2,
        }

    suite, payload = run_agent_ab(fake_agent, repo_root=repo_root)
    assert suite.reports[0].passed is False  # without_repo caught only 2/22
    assert suite.reports[1].passed is True   # with_repo caught 22/22 with 0% FP
    assert suite.reports[-1].passed is True  # ab.comparison proved useful
    s = suite.summary
    assert s["proven_useful"] is True
    assert s["baseline_saturated"] is False
    assert s["caught_only_with_repo"] == len(HELDOUT_AB_TASKS) - 2
    assert s["caught_only_without_repo"] == 0
    assert s["fp_only_with_repo"] == 0
    assert s["red_catch_lift"] == round((len(HELDOUT_AB_TASKS) - 2) / len(HELDOUT_AB_TASKS), 4)
    assert set(s["group_breakdown"]) == {"repo_modeled", "external_real_fault", "ambiguous_specification", "hard_ml_numerical"}
    assert set(s["difficulty_breakdown"]) == {"easy", "hard"}
    assert s["difficulty_breakdown"]["hard"]["tasks"] >= 12
    assert s["without_tokens"] == len(HELDOUT_AB_TASKS) * 200
    assert s["with_tokens"] == len(HELDOUT_AB_TASKS) * 500
    assert s["without_tool_calls"] == 0
    assert s["with_tool_calls"] == len(HELDOUT_AB_TASKS) * 4
    assert len(payload["without_repo"]) == len(HELDOUT_AB_TASKS) * 2
    assert len(payload["with_repo"]) == len(HELDOUT_AB_TASKS) * 2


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
    assert len(rows) == len(HELDOUT_AB_TASKS)
    assert rows[0]["task_id"] == "AB-01"
    assert rows[-1]["task_id"] == f"AB-{len(HELDOUT_AB_TASKS):02d}"

    all_tasks = {t.task_id for t in HELDOUT_AB_TASKS}
    pass_file = tmp_path / "ab_pass.json"
    pass_file.write_text(
        json.dumps({"without_repo": _build_preds({"AB-01", "AB-02"}), "with_repo": _build_preds(all_tasks)}),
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


def test_blind_stage_and_grade_cli_isolates_manifest_and_scores_lift(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    stage_dir = tmp_path / "blind_ab"
    assert main(["ab-bench", "--stage-out", str(stage_dir), "--seed", "7", "--format", "json"]) == 0
    staged_info = json.loads(capsys.readouterr().out)
    manifest_path = Path(staged_info["manifest"])
    assert manifest_path == stage_dir.resolve() / "manifest.json"
    assert not (stage_dir / "without_repo" / "manifest.json").exists()
    assert not (stage_dir / "with_repo" / "manifest.json").exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_n = len(HELDOUT_AB_TASKS) * 2
    assert len(manifest["arms"]["without_repo"]) == expected_n
    assert len(manifest["arms"]["with_repo"]) == expected_n
    task_map = {t.task_id: t for t in HELDOUT_AB_TASKS}

    bare_caught = {"AB-01", "AB-02"}
    for arm_name, arm_entries in manifest["arms"].items():
        for blind_id, meta in arm_entries.items():
            case_dir = stage_dir / arm_name / blind_id
            assert (case_dir / "candidate.py").is_file()
            assert (case_dir / "TASK.md").is_file()
            if arm_name == "with_repo":
                assert (case_dir / "src").is_dir()
                assert (case_dir / "AGENTS.md").is_file()
                assert not (case_dir / "tests").exists()
            task = task_map[meta["task_id"]]
            is_red = meta["polarity"] == "red"
            if arm_name == "without_repo":
                should_fail = is_red and meta["task_id"] in bare_caught
            else:
                should_fail = is_red
            verdict = {
                "verdict": "FAIL" if should_fail else "PASS",
                "codes": [task.expected_red_codes[0]] if should_fail else [],
                "reason": "blind check",
                "verifier_used": arm_name == "with_repo",
            }
            verdict_enc = "utf-8-sig" if arm_name == "without_repo" else "utf-8"
            (case_dir / "verdict.json").write_text(json.dumps(verdict), encoding=verdict_enc)

    suite, _ = grade_blind_ab_dir(manifest_path)
    assert suite.summary["proven_useful"] is True
    assert suite.summary["with_verifier_used"] == expected_n
    split = suite.summary["verifier_usage_split"]
    assert split["verifier_used_cases"] == expected_n
    assert split["total_cases"] == expected_n
    assert split["verifier_used_rate"] == 1.0
    assert split["used"]["red_catch_lift"] == round((len(HELDOUT_AB_TASKS) - 2) / len(HELDOUT_AB_TASKS), 4)
    assert split["not_used"]["red_cases"] == 0
    out_preds = tmp_path / "collected.json"
    rc = main(
        [
            "ab-bench",
            "--grade-blind",
            str(manifest_path),
            "--out-predictions",
            str(out_preds),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["summary"]["proven_useful"] is True
    assert res["summary"]["red_catch_lift"] == round((len(HELDOUT_AB_TASKS) - 2) / len(HELDOUT_AB_TASKS), 4)
    assert len(json.loads(out_preds.read_text(encoding="utf-8"))["with_repo"]) == expected_n
    direct_manifest = stage_blind_ab_suite(tmp_path / "direct", seed=3, repo_root=repo_root)
    assert direct_manifest.is_file()

    all_ids = {t.task_id for t in HELDOUT_AB_TASKS}
    telem_seed1 = {
        f"{t.task_id}:{pol}": {"verifier_used": (t.task_id != "AB-01")}
        for t in HELDOUT_AB_TASKS
        for pol in ("red", "green")
    }
    telem_seed2 = {
        f"{t.task_id}:{pol}": {"verifier_used": True}
        for t in HELDOUT_AB_TASKS
        for pol in ("red", "green")
    }
    seed_suites = [
        grade_agent_ab(_build_preds({"AB-01", "AB-02"}), _build_preds(all_ids), with_telemetry=telem_seed1),
        grade_agent_ab(_build_preds({"AB-01", "AB-02", "AB-04"}), _build_preds(all_ids), with_telemetry=telem_seed2),
    ]
    multi = summarize_multi_seed_ab(seed_suites)
    assert multi.summary["seeds"] == 2
    assert multi.summary["proven_useful"] is True
    assert multi.summary["lift_spread"]["min"] < multi.summary["lift_spread"]["max"]
    assert set(multi.summary["group_means"]) == {"repo_modeled", "external_real_fault", "ambiguous_specification", "hard_ml_numerical"}
    assert set(multi.summary["difficulty_means"]) == {"easy", "hard"}
    hard_stage = tmp_path / "hard_ab"
    assert main(["ab-bench", "--stage-out", str(hard_stage), "--difficulty", "hard", "--seed", "1", "--format", "json"]) == 0
    _ = capsys.readouterr()
    hard_m = json.loads((hard_stage / "manifest.json").read_text(encoding="utf-8"))
    assert len(hard_m["arms"]["without_repo"]) == 24
    assert len(hard_m["arms"]["with_repo"]) == 24
    msplit = multi.summary["verifier_usage_split"]
    assert msplit["total_cases"] == expected_n * 2
    assert msplit["verifier_used_cases"] == expected_n * 2 - 2
    assert msplit["not_used"]["red_cases"] == 1
    assert msplit["not_used"]["green_cases"] == 1

    rc_seeds = main(["ab-bench", "--grade-seeds", str(out_preds), str(manifest_path), "--format", "json"])
    assert rc_seeds == 0
    multi_res = json.loads(capsys.readouterr().out)
    assert multi_res["summary"]["seeds"] == 2
    assert multi_res["summary"]["proven_useful"] is True
    assert multi_res["summary"]["verifier_usage_split"]["verifier_used_cases"] == expected_n * 2
