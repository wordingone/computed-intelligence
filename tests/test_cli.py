"""End-to-end CLI tests for `ci-verify`."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.catalog import BENCHMARK_CASES
from computed_intelligence.cli import main


def test_cli_list_cases_and_bench_json(capsys) -> None:
    rc = main(["list-cases", "--format", "json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == len(BENCHMARK_CASES)

    rc2 = main(["bench", "--cases", "TM-01", "QP-01", "--format", "json"])
    assert rc2 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["summary"]["red_catch_rate"] == 1.0


def test_cli_hygiene_and_grade_review(tmp_path: Path, capsys) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    rc = main(["hygiene", str(repo_root), "--allow", "tests/test_hygiene.py", "--format", "json"])
    assert rc == 0
    hyg = json.loads(capsys.readouterr().out)
    assert hyg["status"] == "PASS"

    preds = {}
    for c in BENCHMARK_CASES:
        preds[f"{c.case_id}:red"] = {"verdict": "BLOCK", "codes": [c.expected_red_codes[0]]}
        preds[f"{c.case_id}:green"] = {"verdict": "MERGE", "codes": []}
    pred_file = tmp_path / "preds.json"
    pred_file.write_text(json.dumps(preds), encoding="utf-8")

    rc_grade = main(["grade-review", str(pred_file), "--format", "json"])
    assert rc_grade == 0
    graded = json.loads(capsys.readouterr().out)
    assert graded["metrics"]["graduated"] is True

    # Failing graduation returns exit code 1.
    preds["GF-02:red"] = {"verdict": "MERGE", "codes": []}
    pred_file.write_text(json.dumps(preds), encoding="utf-8")
    rc_fail = main(["grade-review", str(pred_file), "--format", "json"])
    assert rc_fail == 1


def test_cli_audit_single_file_and_directory(tmp_path: Path, capsys) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    rc_src = main(["audit", str(repo_root / "src"), "--static-only", "--format", "json"])
    assert rc_src == 0
    src_payload = json.loads(capsys.readouterr().out)
    assert src_payload["suite"] == "file-audit"
    assert src_payload["summary"]["files_scanned"] >= 15
    assert src_payload["summary"]["files_failed"] == 0

    bad_file = tmp_path / "bad_spawn.py"
    bad_file.write_text(
        """\
import subprocess

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008

def launch_proc(args: list[str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(args, creationflags=CREATE_NO_WINDOW | DETACHED_PROCESS)
""",
        encoding="utf-8",
    )
    rc_bad = main(["audit", str(bad_file), "--static-only", "--format", "json"])
    assert rc_bad == 1
    bad_payload = json.loads(capsys.readouterr().out)
    assert bad_payload["status"] == "FAIL"

    rc_ignored = main(["audit", str(bad_file), "--static-only", "--ignore-code", "WINDOW_DETACHED_FLAG", "--format", "json"])
    assert rc_ignored == 0
    ign_payload = json.loads(capsys.readouterr().out)
    assert ign_payload["status"] == "PASS"
    assert ign_payload["metrics"]["ignored_count"] == 1

    rc_missing = main(["audit", str(tmp_path / "does_not_exist.py")])
    assert rc_missing == 2
