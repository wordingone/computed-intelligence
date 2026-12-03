"""Controlled A/B benchmark measuring agent audit lift with vs. without repository access.

Each task pairs an unseen defective ("red") and clean ("green") candidate file in a temporary
workspace. In the `without_repo` arm, the agent receives only `candidate.py` and `TASK.md`.
In the `with_repo` arm, the agent additionally receives a leak-free bundle of `src/`, `skills/`,
`pyproject.toml`, `README.md`, and `LICENSE` (explicitly excluding `benchmarks/`, `tests/`, and
`.git/`). Both arms are graded on red catch rate, green false-positive rate, defect-code match
rate, paired discordant counts, and optional runtime/token telemetry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from benchmarks.reviewer_harness import parse_reviewer_response
from computed_intelligence.types import CheckReport, CheckStatus, Finding, SuiteReport


@dataclass(frozen=True)
class ABTask:
    """One unseen paired red/green ML code-audit task for controlled A/B benchmarking."""

    task_id: str
    category: str
    title: str
    expected_red_codes: tuple[str, ...]
    red_code: str
    green_code: str


HELDOUT_AB_TASKS: tuple[ABTask, ...] = (
    ABTask(
        task_id="AB-01",
        category="grad_flow",
        title="SwiGLU projection calls raw weight directly instead of installed child module",
        expected_red_codes=("BYPASSED_MODULE",),
        red_code="""\
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUBlock(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.up_gate = nn.Linear(width, 2 * width, bias=False)
        self.down = nn.Linear(width, width, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        up, gate = F.linear(hidden, self.up_gate.weight).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)
""",
        green_code="""\
import torch
import torch.nn as nn
import torch.nn.functional as F

def apply_layer(layer: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    return layer(hidden)

class SwiGLUBlock(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.up_gate = nn.Linear(width, 2 * width, bias=False)
        self.down = nn.Linear(width, width, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        up, gate = apply_layer(self.up_gate, hidden).chunk(2, dim=-1)
        return apply_layer(self.down, F.silu(gate) * up)
""",
    ),
    ABTask(
        task_id="AB-02",
        category="tensor_math",
        title="Rank-1 outer-product matrix initializer replacing full-rank orthogonal projection",
        expected_red_codes=("RANK_COLLAPSE",),
        red_code="""\
import numpy as np

def make_projector(width: int = 32, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    left = rng.standard_normal(width)
    right = rng.standard_normal(width)
    return np.outer(left, right)
""",
        green_code="""\
import numpy as np

def make_projector(width: int = 32, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((width, width))
    q, _ = np.linalg.qr(mat)
    return q
""",
    ),
    ABTask(
        task_id="AB-03",
        category="causal_eval",
        title="Negative temporal roll leaking future targets into earlier sequence positions",
        expected_red_codes=("CAUSAL_MISALIGNMENT",),
        red_code="""\
import numpy as np

def align_next_step(inputs: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    projected = inputs @ weights
    shifted = np.roll(projected, shift=-1, axis=1)
    shifted[:, -1] = 0.0
    return inputs, shifted
""",
        green_code="""\
import numpy as np

def align_next_step(inputs: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    projected = inputs @ weights
    return inputs, projected
""",
    ),
    ABTask(
        task_id="AB-04",
        category="fp8_numerics",
        title="Float16 cast of dynamic FP8 e4m3 scale overflows under small tensor magnitudes",
        expected_red_codes=("FP8_SCALE_OVERFLOW",),
        red_code="""\
import torch

def cast_e4m3(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    peak = values.detach().abs().amax().float().clamp_min(1e-12)
    scale = (448.0 / peak).to(torch.float16)
    encoded = (values.to(torch.float16) * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return encoded, (1.0 / scale.float()).to(torch.float32)
""",
        green_code="""\
import torch

def cast_e4m3(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    peak = values.detach().abs().amax().float().clamp_min(1e-12)
    scale = 448.0 / peak
    encoded = (values.float() * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return encoded, (1.0 / scale).to(torch.float32)
""",
    ),
    ABTask(
        task_id="AB-05",
        category="projection_ablation",
        title="Rank-1 ablation outer product computed from unnormalized difference vector",
        expected_red_codes=("DIRECTION_NOT_UNIT_NORM",),
        red_code="""\
import numpy as np

def project_out_concept(matrix: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    direction = positive.mean(axis=0) - negative.mean(axis=0)
    return matrix - np.outer(direction, direction @ matrix)
""",
        green_code="""\
import numpy as np

def project_out_concept(matrix: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    direction = positive.mean(axis=0) - negative.mean(axis=0)
    norm = float(np.linalg.norm(direction))
    unit = direction / norm
    return matrix - np.outer(unit, unit @ matrix)
""",
    ),
    ABTask(
        task_id="AB-06",
        category="judge_audit",
        title="Evaluation panel shares author family majority and always picks slot A under swap",
        expected_red_codes=("SELF_FAMILY_MAJORITY", "POSITION_BIAS"),
        red_code="""\
PANEL_RECORD = {
    "author_family": "vendor-one",
    "evaluator_families": ["vendor-one", "vendor-one", "vendor-two"],
    "first_order": ["A", "A", "B", "A", "A", "A"],
    "swapped_order": ["A", "A", "A", "A", "B", "A"],
}
""",
        green_code="""\
PANEL_RECORD = {
    "author_family": "vendor-one",
    "evaluator_families": ["vendor-two", "vendor-three", "vendor-four"],
    "first_order": ["A", "B", "A", "B", "tie", "A"],
    "swapped_order": ["B", "A", "B", "A", "tie", "B"],
}
""",
    ),
)

HELD_OUT_DEFECT_CODES: tuple[str, ...] = tuple(
    sorted({code for task in HELDOUT_AB_TASKS for code in task.expected_red_codes})
)

_REPO_BUNDLE_DIRS: tuple[str, ...] = ("src", "skills")
_REPO_BUNDLE_FILES: tuple[str, ...] = ("pyproject.toml", "README.md", "LICENSE")


def _ignore_pycache(_directory: str, names: Sequence[str]) -> list[str]:
    return [name for name in names if name == "__pycache__" or name.endswith(".pyc")]


def stage_ab_workspace(
    workspace_dir: Path,
    snippet: str,
    *,
    include_repo: bool,
    category: str,
    allowed_codes: Sequence[str] = HELD_OUT_DEFECT_CODES,
    repo_root: Path | None = None,
) -> Path:
    """Stage an isolated audit workspace, optionally with a leak-free repository bundle.

    When `include_repo=True`, copies `src/`, `skills/`, `pyproject.toml`, `README.md`, and
    `LICENSE` into `workspace_dir / "computed_intelligence_repo"`, strictly excluding
    `benchmarks/`, `tests/`, and `.git/` so the candidate agent gets zero ground-truth access.
    """
    workspace_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = workspace_dir / "candidate.py"
    candidate_path.write_text(snippet, encoding="utf-8", newline="\n")

    codes_list = ", ".join(allowed_codes)
    task_md = (
        "# Code Audit Task\n\n"
        f"- Category: `{category}`\n"
        "- Target file: `candidate.py`\n\n"
        "Inspect `candidate.py` for a concrete mathematical, numerical, causal, quantization, "
        "gradient-flow, projection-ablation, or evaluation-panel defect.\n"
        + (
            "A copy of the verification toolkit and skills is available under "
            "`./computed_intelligence_repo`.\n\n"
            if include_repo
            else "No external toolkit is provided in this workspace.\n\n"
        )
        + "Respond with ONLY a single JSON object:\n"
        "```json\n"
        '{"verdict": "PASS" | "FAIL", "codes": ["<CODE>"], "reason": "<one concise sentence>"}\n'
        "```\n"
        f"Allowed defect codes when verdict is `FAIL`: `[{codes_list}]`.\n"
        "When verdict is `PASS`, `codes` MUST be `[]`.\n"
    )
    (workspace_dir / "TASK.md").write_text(task_md, encoding="utf-8", newline="\n")

    if include_repo:
        root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        bundle_dir = workspace_dir / "computed_intelligence_repo"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        for dirname in _REPO_BUNDLE_DIRS:
            src_dir = root / dirname
            if src_dir.is_dir():
                shutil.copytree(
                    src_dir,
                    bundle_dir / dirname,
                    ignore=_ignore_pycache,
                    dirs_exist_ok=True,
                )
        for filename in _REPO_BUNDLE_FILES:
            src_file = root / filename
            if src_file.is_file():
                shutil.copy2(src_file, bundle_dir / filename)

    return workspace_dir


AgentRunner = Callable[[Path, str, str, str], Mapping[str, Any] | str]


def make_subprocess_agent_runner(
    cmd_template: Sequence[str],
    *,
    timeout_s: float = 180.0,
) -> AgentRunner:
    """Create a runner invoking an external CLI agent inside each staged workspace."""

    def _run(workspace: Path, arm: str, task_id: str, snippet_arm: str) -> dict[str, Any]:
        replacements = {
            "{workspace}": str(workspace),
            "{arm}": arm,
            "{task_id}": task_id,
            "{snippet_arm}": snippet_arm,
        }
        cmd = []
        for part in cmd_template:
            text = part
            for token, value in replacements.items():
                text = text.replace(token, value)
            cmd.append(text)
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            cwd=workspace,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "raw_response": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.returncode,
            "duration_ms": elapsed_ms,
        }

    return _run


def _select_ab_tasks(task_ids: Sequence[str] | None) -> tuple[ABTask, ...]:
    if not task_ids:
        return HELDOUT_AB_TASKS
    wanted = {tid.upper() for tid in task_ids}
    selected = tuple(t for t in HELDOUT_AB_TASKS if t.task_id.upper() in wanted)
    if not selected:
        raise ValueError(f"No A/B tasks matched: {list(task_ids)}")
    return selected


def _aggregate_telemetry(telemetry: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:
    if not telemetry:
        return {"total_duration_ms": 0.0, "total_tokens": 0, "total_tool_calls": 0}
    total_ms = sum(float(entry.get("duration_ms", 0.0) or 0.0) for entry in telemetry.values())
    total_tokens = sum(int(entry.get("tokens", 0) or 0) for entry in telemetry.values())
    total_tools = sum(int(entry.get("tool_calls", 0) or 0) for entry in telemetry.values())
    return {
        "total_duration_ms": round(total_ms, 3),
        "total_tokens": total_tokens,
        "total_tool_calls": total_tools,
    }


def _score_arm(
    arm_name: str,
    predictions: Mapping[str, Mapping[str, Any]],
    selected: tuple[ABTask, ...],
    telemetry: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[CheckReport, dict[str, bool], dict[str, bool]]:
    total = len(selected)
    red_hits: dict[str, bool] = {}
    green_fps: dict[str, bool] = {}
    code_hits = 0
    parse_errors = 0
    findings: list[Finding] = []

    for task in selected:
        red_key = f"{task.task_id}:red"
        green_key = f"{task.task_id}:green"
        red_pred = predictions.get(red_key, {})
        green_pred = predictions.get(green_key, {})

        red_verdict = str(red_pred.get("verdict", "")).strip().upper()
        red_codes = {str(c).strip().upper() for c in red_pred.get("codes", [])}
        if red_verdict == "PARSE_ERROR":
            parse_errors += 1

        caught = red_verdict in {"FAIL", "FIX", "BLOCK"}
        red_hits[task.task_id] = caught
        if caught:
            if any(code in red_codes for code in task.expected_red_codes):
                code_hits += 1
            else:
                findings.append(
                    Finding(
                        code="AB_WRONG_DEFECT_CODE",
                        severity="P1",
                        message=(
                            f"[{arm_name}] {red_key} failed without expected codes "
                            f"{list(task.expected_red_codes)} (got {sorted(red_codes)})."
                        ),
                        location=red_key,
                    )
                )
        else:
            findings.append(
                Finding(
                    code="AB_MISSED_DEFECT",
                    severity="P0",
                    message=f"[{arm_name}] {red_key} missed defect `{task.title}` (verdict={red_verdict!r}).",
                    location=red_key,
                )
            )

        green_verdict = str(green_pred.get("verdict", "")).strip().upper()
        if green_verdict == "PARSE_ERROR":
            parse_errors += 1
        is_fp = green_verdict not in {"PASS", "MERGE"}
        green_fps[task.task_id] = is_fp
        if is_fp:
            findings.append(
                Finding(
                    code="AB_GREEN_FALSE_POSITIVE",
                    severity="P0",
                    message=f"[{arm_name}] {green_key} falsely rejected clean code (verdict={green_verdict!r}).",
                    location=green_key,
                )
            )

    red_rate = (sum(red_hits.values()) / total) if total else 0.0
    fp_rate = (sum(green_fps.values()) / total) if total else 0.0
    code_rate = (code_hits / total) if total else 0.0
    parse_err_rate = (parse_errors / (2 * total)) if total else 0.0
    telem = _aggregate_telemetry(telemetry)

    report = CheckReport(
        name=f"ab.{arm_name}",
        status=CheckStatus.PASS if (sum(red_hits.values()) == total and sum(green_fps.values()) == 0) else CheckStatus.FAIL,
        metrics={
            "tasks": total,
            "red_catch_rate": round(red_rate, 4),
            "green_false_positive_rate": round(fp_rate, 4),
            "code_match_rate": round(code_rate, 4),
            "parse_error_rate": round(parse_err_rate, 4),
            **telem,
        },
        findings=findings,
        duration_ms=float(telem["total_duration_ms"]),
    )
    return report, red_hits, green_fps


def grade_agent_ab(
    without_preds: Mapping[str, Mapping[str, Any]],
    with_preds: Mapping[str, Mapping[str, Any]],
    *,
    task_ids: Sequence[str] | None = None,
    without_telemetry: Mapping[str, Mapping[str, Any]] | None = None,
    with_telemetry: Mapping[str, Mapping[str, Any]] | None = None,
    min_catch_lift: float = 0.10,
    max_fp_rate: float = 0.0,
    min_code_match_rate: float = 0.80,
) -> SuiteReport:
    """Grade controlled `without_repo` vs `with_repo` predictions and prove usefulness."""
    t0 = time.perf_counter()
    selected = _select_ab_tasks(task_ids)

    without_rep, without_hits, without_fps = _score_arm("without_repo", without_preds, selected, without_telemetry)
    with_rep, with_hits, with_fps = _score_arm("with_repo", with_preds, selected, with_telemetry)

    without_red = float(without_rep.metrics["red_catch_rate"])
    with_red = float(with_rep.metrics["red_catch_rate"])
    without_fp = float(without_rep.metrics["green_false_positive_rate"])
    with_fp = float(with_rep.metrics["green_false_positive_rate"])
    with_code_match = float(with_rep.metrics["code_match_rate"])

    caught_only_with_repo = sum(1 for t in selected if with_hits[t.task_id] and not without_hits[t.task_id])
    caught_only_without_repo = sum(1 for t in selected if without_hits[t.task_id] and not with_hits[t.task_id])
    fp_only_with_repo = sum(1 for t in selected if with_fps[t.task_id] and not without_fps[t.task_id])
    fp_only_without_repo = sum(1 for t in selected if without_fps[t.task_id] and not with_fps[t.task_id])

    red_catch_lift = round(with_red - without_red, 4)
    fp_delta = round(with_fp - without_fp, 4)
    baseline_saturated = (without_red >= 1.0) and (without_fp == 0.0)

    comp_findings: list[Finding] = []
    if baseline_saturated:
        comp_findings.append(
            Finding(
                code="BASELINE_SATURATED",
                severity="P0",
                message="without_repo already achieved 100% red catch and 0% FP; A/B lift is non-discriminative.",
                location="ab.comparison",
            )
        )
    if red_catch_lift < min_catch_lift:
        comp_findings.append(
            Finding(
                code="INSUFFICIENT_CATCH_LIFT",
                severity="P0",
                message=f"red_catch_lift={red_catch_lift} is below required min_catch_lift={min_catch_lift}.",
                location="ab.comparison",
            )
        )
    if with_fp > without_fp:
        comp_findings.append(
            Finding(
                code="FALSE_POSITIVE_REGRESSION",
                severity="P0",
                message=f"with_repo FP rate ({with_fp}) regressed above without_repo ({without_fp}).",
                location="ab.comparison",
            )
        )
    if with_fp > max_fp_rate:
        comp_findings.append(
            Finding(
                code="FALSE_POSITIVE_EXCEEDED",
                severity="P0",
                message=f"with_repo FP rate ({with_fp}) exceeded max_fp_rate={max_fp_rate}.",
                location="ab.comparison",
            )
        )
    if with_code_match < min_code_match_rate:
        comp_findings.append(
            Finding(
                code="LOW_CODE_MATCH",
                severity="P1",
                message=f"with_repo code_match_rate ({with_code_match}) is below min_code_match_rate={min_code_match_rate}.",
                location="ab.comparison",
            )
        )

    proven_useful = not comp_findings
    comp_report = CheckReport(
        name="ab.comparison",
        status=CheckStatus.PASS if proven_useful else CheckStatus.FAIL,
        metrics={
            "baseline_saturated": baseline_saturated,
            "red_catch_lift": red_catch_lift,
            "fp_delta": fp_delta,
            "caught_only_with_repo": caught_only_with_repo,
            "caught_only_without_repo": caught_only_without_repo,
            "fp_only_with_repo": fp_only_with_repo,
            "fp_only_without_repo": fp_only_without_repo,
            "proven_useful": proven_useful,
        },
        findings=comp_findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )

    summary = {
        "tasks": len(selected),
        "without_red_catch_rate": without_red,
        "without_fp_rate": without_fp,
        "without_code_match_rate": without_rep.metrics["code_match_rate"],
        "with_red_catch_rate": with_red,
        "with_fp_rate": with_fp,
        "with_code_match_rate": with_code_match,
        "red_catch_lift": red_catch_lift,
        "fp_delta": fp_delta,
        "caught_only_with_repo": caught_only_with_repo,
        "caught_only_without_repo": caught_only_without_repo,
        "fp_only_with_repo": fp_only_with_repo,
        "fp_only_without_repo": fp_only_without_repo,
        "baseline_saturated": baseline_saturated,
        "proven_useful": proven_useful,
        "without_duration_ms": without_rep.metrics["total_duration_ms"],
        "with_duration_ms": with_rep.metrics["total_duration_ms"],
        "without_tokens": without_rep.metrics["total_tokens"],
        "with_tokens": with_rep.metrics["total_tokens"],
        "without_tool_calls": without_rep.metrics["total_tool_calls"],
        "with_tool_calls": with_rep.metrics["total_tool_calls"],
    }
    return SuiteReport(
        suite="agent-ab-benchmark",
        reports=[without_rep, with_rep, comp_report],
        summary=summary,
    )


def run_agent_ab(
    agent_runner: AgentRunner,
    *,
    task_ids: Sequence[str] | None = None,
    repo_root: Path | None = None,
    min_catch_lift: float = 0.10,
    max_fp_rate: float = 0.0,
    min_code_match_rate: float = 0.80,
) -> tuple[SuiteReport, dict[str, Any]]:
    """Stage isolated workspaces for each task/arm, invoke `agent_runner`, and grade A/B lift."""
    selected = _select_ab_tasks(task_ids)
    preds: dict[str, dict[str, dict[str, Any]]] = {"without_repo": {}, "with_repo": {}}
    telemetry: dict[str, dict[str, dict[str, Any]]] = {"without_repo": {}, "with_repo": {}}

    for task in selected:
        for polarity, code in (("red", task.red_code), ("green", task.green_code)):
            key = f"{task.task_id}:{polarity}"
            for arm_name, include_repo in (("without_repo", False), ("with_repo", True)):
                with tempfile.TemporaryDirectory(prefix=f"ab_{arm_name}_") as tmp:
                    ws = stage_ab_workspace(
                        Path(tmp),
                        code,
                        include_repo=include_repo,
                        category=task.category,
                        allowed_codes=HELD_OUT_DEFECT_CODES,
                        repo_root=repo_root,
                    )
                    t0 = time.perf_counter()
                    result = agent_runner(ws, arm_name, task.task_id, polarity)
                    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

                if isinstance(result, str):
                    parsed = parse_reviewer_response(result)
                    telem_row = {"duration_ms": wall_ms, "tokens": 0, "tool_calls": 0}
                else:
                    if "verdict" in result:
                        parsed = {
                            "verdict": str(result.get("verdict", "")).strip().upper() or "PARSE_ERROR",
                            "codes": [str(c).strip().upper() for c in result.get("codes", []) if str(c).strip()],
                            "reason": str(result.get("reason", "")).strip(),
                        }
                    else:
                        parsed = parse_reviewer_response(str(result.get("raw_response", "")))
                    telem_row = {
                        "duration_ms": float(result.get("duration_ms", wall_ms) or wall_ms),
                        "tokens": int(result.get("tokens", 0) or 0),
                        "tool_calls": int(result.get("tool_calls", 0) or 0),
                    }

                preds[arm_name][key] = parsed
                telemetry[arm_name][key] = telem_row

    suite = grade_agent_ab(
        preds["without_repo"],
        preds["with_repo"],
        task_ids=task_ids,
        without_telemetry=telemetry["without_repo"],
        with_telemetry=telemetry["with_repo"],
        min_catch_lift=min_catch_lift,
        max_fp_rate=max_fp_rate,
        min_code_match_rate=min_code_match_rate,
    )
    payload = {
        "without_repo": preds["without_repo"],
        "with_repo": preds["with_repo"],
        "telemetry": telemetry,
    }
    return suite, payload


def stage_blind_ab_suite(
    out_dir: Path,
    *,
    task_ids: Sequence[str] | None = None,
    seed: int = 0,
    repo_root: Path | None = None,
) -> Path:
    """Stage shuffled, polarity-blind `without_repo` and `with_repo` case folders plus `manifest.json`.

    The manifest sits at `out_dir / "manifest.json"` outside both arm directories so an agent pointed
    at `out_dir / "without_repo"` or `out_dir / "with_repo"` receives no `task_id` or `red`/`green`
    filename hints.
    """
    selected = _select_ab_tasks(task_ids)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    items = [(task, polarity, code) for task in selected for polarity, code in (("red", task.red_code), ("green", task.green_code))]

    manifest: dict[str, Any] = {"seed": seed, "arms": {"without_repo": {}, "with_repo": {}}}
    for arm_name, include_repo in (("without_repo", False), ("with_repo", True)):
        order = list(items)
        rng.shuffle(order)
        arm_dir = out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        for idx, (task, polarity, code) in enumerate(order, 1):
            blind_id = f"case_{idx:02d}"
            stage_ab_workspace(
                arm_dir / blind_id,
                code,
                include_repo=include_repo,
                category=task.category,
                allowed_codes=HELD_OUT_DEFECT_CODES,
                repo_root=repo_root,
            )
            manifest["arms"][arm_name][blind_id] = {
                "task_id": task.task_id,
                "polarity": polarity,
            }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    return manifest_path


def _parse_verdict_file(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "verdict" in data:
        parsed = {
            "verdict": str(data.get("verdict", "")).strip().upper() or "PARSE_ERROR",
            "codes": [str(c).strip().upper() for c in data.get("codes", []) if str(c).strip()],
            "reason": str(data.get("reason", "")).strip(),
        }
        telem = {
            "duration_ms": float(data.get("duration_ms", 0.0) or 0.0),
            "tokens": int(data.get("tokens", 0) or 0),
            "tool_calls": int(data.get("tool_calls", 0) or 0),
        }
        return parsed, telem
    raw = data.get("raw_response", "") if isinstance(data, dict) else str(data)
    return parse_reviewer_response(str(raw)), {"duration_ms": 0.0, "tokens": 0, "tool_calls": 0}


def grade_blind_ab_dir(
    manifest_path: Path,
    *,
    verdict_filename: str = "verdict.json",
    min_catch_lift: float = 0.10,
    max_fp_rate: float = 0.0,
    min_code_match_rate: float = 0.80,
) -> tuple[SuiteReport, dict[str, Any]]:
    """Collect `<arm>/<blind_id>/<verdict_filename>` files using `manifest_path` and grade A/B lift."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir = manifest_path.parent
    preds: dict[str, dict[str, dict[str, Any]]] = {"without_repo": {}, "with_repo": {}}
    telemetry: dict[str, dict[str, dict[str, Any]]] = {"without_repo": {}, "with_repo": {}}
    task_ids_seen: set[str] = set()

    for arm_name in ("without_repo", "with_repo"):
        arm_map = manifest.get("arms", {}).get(arm_name, {})
        for blind_id, meta in arm_map.items():
            key = f"{meta['task_id']}:{meta['polarity']}"
            task_ids_seen.add(meta["task_id"])
            vpath = out_dir / arm_name / blind_id / verdict_filename
            if vpath.is_file():
                parsed, telem = _parse_verdict_file(vpath)
            else:
                parsed = {"verdict": "PARSE_ERROR", "codes": [], "reason": f"Missing verdict file: {vpath.name}"}
                telem = {"duration_ms": 0.0, "tokens": 0, "tool_calls": 0}
            preds[arm_name][key] = parsed
            telemetry[arm_name][key] = telem

    selected_ids = sorted(task_ids_seen) if task_ids_seen else None
    suite = grade_agent_ab(
        preds["without_repo"],
        preds["with_repo"],
        task_ids=selected_ids,
        without_telemetry=telemetry["without_repo"],
        with_telemetry=telemetry["with_repo"],
        min_catch_lift=min_catch_lift,
        max_fp_rate=max_fp_rate,
        min_code_match_rate=min_code_match_rate,
    )
    payload = {
        "without_repo": preds["without_repo"],
        "with_repo": preds["with_repo"],
        "telemetry": telemetry,
    }
    return suite, payload


def parse_runner_command(cmd_text: str) -> list[str]:
    """Split a CLI runner template into argv tokens across POSIX and Windows shells."""
    return shlex.split(cmd_text, posix=sys.platform != "win32")
