"""Tests for `computed_intelligence.file_audit` and `ci-verify audit`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.agent_ab import HELDOUT_AB_TASKS
from computed_intelligence import audit_python_file, audit_python_paths
from computed_intelligence.cli import main


def _write_py(tmp_path: Path, name: str, source: str) -> Path:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return path


def test_audit_python_file_catches_real_defects_and_passes_clean_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad_nn = _write_py(
        tmp_path,
        "bad_mlp.py",
        """\
import torch
import torch.nn as nn
import torch.nn.functional as F

class TwoLayerNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)
        self.head = nn.Linear(8, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(F.linear(x, self.proj.weight))
""",
    )
    rep_nn = audit_python_file(bad_nn)
    assert rep_nn.passed is False
    assert "BYPASSED_MODULE" in {f.code for f in rep_nn.findings}

    clean_nn = _write_py(
        tmp_path,
        "clean_mlp.py",
        """\
import torch
import torch.nn as nn

class TwoLayerNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)
        self.head = nn.Linear(8, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.proj(x))
""",
    )
    assert audit_python_file(clean_nn).passed is True

    bad_fp8 = _write_py(
        tmp_path,
        "bad_opmath.py",
        """\
import torch

def quant_half(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.detach().abs().amax().float().clamp_min(1e-12)
    scale = 448.0 / amax
    q = (x * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, (1.0 / scale).to(torch.float32)
""",
    )
    rep_fp8 = audit_python_file(bad_fp8)
    assert rep_fp8.passed is False
    assert "FP16_SCALAR_DOWNCAST_OPMATH" in {f.code for f in rep_fp8.findings}

    bad_static = _write_py(
        tmp_path,
        "bad_spawn.py",
        """\
import subprocess

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008

def launch_proc(args: list[str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(args, creationflags=CREATE_NO_WINDOW | DETACHED_PROCESS)
""",
    )
    rc_fail = main(["audit", str(bad_static), "--static-only", "--format", "json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "FAIL"
    assert "WINDOW_DETACHED_FLAG" in {f["code"] for f in payload["findings"]}

    rc_ok = main(["audit", str(clean_nn), "--format", "json"])
    assert rc_ok == 0
    _ = capsys.readouterr()

    rc_missing = main(["audit", str(tmp_path / "missing.py")])
    assert rc_missing == 2


def test_audit_python_file_has_zero_false_positives_on_repo_src_and_green_tasks(tmp_path: Path) -> None:
    repo_src = Path(__file__).resolve().parents[1] / "src" / "computed_intelligence"
    for py_file in sorted(repo_src.rglob("*.py")):
        rep = audit_python_file(py_file)
        assert rep.passed is True, f"False positive on {py_file.name}: {[f.code for f in rep.findings]}"

    for task in HELDOUT_AB_TASKS:
        green_path = _write_py(tmp_path, f"{task.task_id.lower()}_green.py", task.green_code)
        rep = audit_python_file(green_path)
        assert rep.passed is True, f"False positive on {task.task_id}:green: {[(f.code, f.message) for f in rep.findings]}"
        if task.difficulty == "hard":
            red_path = _write_py(tmp_path, f"{task.task_id.lower()}_red.py", task.red_code)
            rrep = audit_python_file(red_path)
            assert rrep.passed is False, f"Missed hard task {task.task_id}:red"
            assert set(task.expected_red_codes).issubset({f.code for f in rrep.findings}), (
                f"Wrong code on {task.task_id}: expected {task.expected_red_codes}, got {[f.code for f in rrep.findings]}"
            )


def test_audit_python_paths_directory_exclude_and_ignore_codes(tmp_path: Path) -> None:
    sub = tmp_path / "pkg"
    sub.mkdir()
    _write_py(sub, "clean.py", "def add(a: int, b: int) -> int:\n    return a + b\n")
    _write_py(
        sub,
        "bad_spawn.py",
        """\
import subprocess

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008

def launch_proc(args: list[str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(args, creationflags=CREATE_NO_WINDOW | DETACHED_PROCESS)
""",
    )
    _write_py(
        sub,
        "ignored_file.py",
        """\
import subprocess

def run_wait(cmd: list[str]) -> int:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    proc.wait()
    return proc.returncode
""",
    )
    skip_venv = sub / ".venv"
    skip_venv.mkdir()
    _write_py(skip_venv, "bad_venv.py", "def _x() -> None:\n    pass\n")
    skip_cache = sub / "__pycache__"
    skip_cache.mkdir()
    _write_py(skip_cache, "cached.py", "def _y() -> None:\n    pass\n")

    suite_fail = audit_python_paths([sub], allow_exec=False, exclude_globs=["ignored_file.py"])
    assert suite_fail.passed is False
    assert suite_fail.summary["files_scanned"] == 2
    assert suite_fail.summary["files_passed"] == 1
    assert suite_fail.summary["files_failed"] == 1

    suite_suppressed = audit_python_paths(
        [sub],
        allow_exec=False,
        exclude_globs=["ignored_file.py"],
        ignore_codes=["WINDOW_DETACHED_FLAG"],
    )
    assert suite_suppressed.passed is True
    assert suite_suppressed.summary["files_scanned"] == 2
    assert suite_suppressed.summary["total_findings"] == 0
