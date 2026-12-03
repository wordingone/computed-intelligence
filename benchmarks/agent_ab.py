"""Controlled A/B benchmark measuring agent audit lift with vs. without repository access.

Each task pairs an unseen defective ("red") and clean ("green") candidate file in a temporary
workspace. In the `without_repo` arm, the agent receives only `candidate.py` and `TASK.md`.
In the `with_repo` arm, the agent's working directory IS a leak-free checkout of the repository
(`AGENTS.md`, `README.md`, `src/`, `skills/`, `pyproject.toml`, and `LICENSE` at workspace root,
excluding `benchmarks/`, `tests/`, and `.git/`), with `candidate.py` and `TASK.md` placed in it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

from benchmarks.agent_ab_hard import HARD_AB_SPECS
from benchmarks.reviewer_harness import parse_reviewer_response
from computed_intelligence.types import CheckReport, CheckStatus, Finding, SuiteReport


@dataclass(frozen=True)
class ABTask:
    """One unseen paired red/green code-audit task for controlled A/B benchmarking."""

    task_id: str
    category: str
    title: str
    expected_red_codes: tuple[str, ...]
    red_code: str
    green_code: str
    source_group: str = "repo_modeled"
    difficulty: str = "easy"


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
        source_group="ambiguous_specification",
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
    ABTask(
        task_id="AB-07",
        category="grad_flow",
        title="Pure bfloat16 parameters with small learning rate stall below minimum ULP increment",
        expected_red_codes=("LOW_PRECISION_WEIGHT_FREEZE",),
        red_code="""\
import torch
import torch.nn as nn

def tune_block(batch: torch.Tensor) -> nn.Module:
    layer = nn.Linear(16, 4, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    opt = torch.optim.SGD(layer.parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)
    loss = layer(batch.to(torch.bfloat16)).square().mean()
    loss.backward()
    opt.step()
    return layer
""",
        green_code="""\
import torch
import torch.nn as nn

def tune_block(batch: torch.Tensor) -> nn.Module:
    layer = nn.Linear(16, 4, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    opt = torch.optim.SGD(layer.parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)
    loss = layer(batch.float()).square().mean()
    loss.backward()
    opt.step()
    return layer
""",
    ),
    ABTask(
        task_id="AB-08",
        category="grad_flow",
        title="In-place scaling mutates tensor saved for backward autograd pass",
        expected_red_codes=("INPLACE_MUTATION_ERROR",),
        red_code="""\
import torch

def residual_gate(inputs: torch.Tensor) -> torch.Tensor:
    activated = torch.sigmoid(inputs)
    inputs.mul_(0.5)
    return (activated * inputs).sum()
""",
        green_code="""\
import torch

def residual_gate(inputs: torch.Tensor) -> torch.Tensor:
    activated = torch.sigmoid(inputs)
    scaled = inputs * 0.5
    return (activated * scaled).sum()
""",
    ),
    ABTask(
        task_id="AB-09",
        category="tensor_math",
        title="Flat view reads raw transposed memory without contiguous materialization",
        expected_red_codes=("STRIDE_VALUE_MISMATCH",),
        red_code="""\
import torch

def flatten_transposed(matrix: torch.Tensor) -> list[float]:
    transposed = matrix.t()
    buf = transposed.untyped_storage()
    count = transposed.numel()
    return torch.tensor(list(buf)[: count * 4], dtype=torch.uint8).view(torch.float32).tolist()
""",
        green_code="""\
import torch

def flatten_transposed(matrix: torch.Tensor) -> list[float]:
    return matrix.t().contiguous().view(-1).float().tolist()
""",
    ),
    ABTask(
        task_id="AB-10",
        category="causal_eval",
        title="Evaluation branch draws random token ids instead of using model logits",
        expected_red_codes=("STOCHASTIC_EVAL_BYPASS",),
        red_code="""\
import numpy as np

def score_policy(weights: np.ndarray, obs: np.ndarray, vocab: int = 8) -> np.ndarray:
    _logits = obs @ weights
    rng = np.random.default_rng()
    return rng.integers(0, vocab, size=obs.shape[0])
""",
        green_code="""\
import numpy as np

def score_policy(weights: np.ndarray, obs: np.ndarray, vocab: int = 8) -> np.ndarray:
    logits = obs @ weights
    return np.argmax(logits[..., :vocab], axis=-1)
""",
    ),
    ABTask(
        task_id="AB-11",
        category="fp8_numerics",
        title="Implicit float16 multiply with float32 0-d scalar stays float16 under PyTorch promotion",
        expected_red_codes=("FP16_SCALAR_DOWNCAST_OPMATH",),
        red_code="""\
import torch

def encode_scaled(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    peak = values.detach().abs().amax().float().clamp_min(1e-12)
    scale = 448.0 / peak
    encoded = (values * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return encoded, (1.0 / scale).to(torch.float32)
""",
        green_code="""\
import torch

def encode_scaled(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    peak = values.detach().abs().amax().float().clamp_min(1e-12)
    scale = 448.0 / peak
    encoded = (values.float() * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return encoded, (1.0 / scale).to(torch.float32)
""",
    ),
    ABTask(
        task_id="AB-12",
        category="process_safety",
        title="Worker termination relies on bare PID check vulnerable to OS PID reuse",
        expected_red_codes=("TOCTOU_PID_REUSE",),
        source_group="external_real_fault",
        red_code="""\
import os
import signal
from pathlib import Path

def stop_worker(marker_file: Path) -> None:
    pid = int(marker_file.read_text(encoding="utf-8").strip())
    os.kill(pid, signal.SIGTERM)
    marker_file.unlink(missing_ok=True)
""",
        green_code="""\
import json
import os
import signal
from pathlib import Path
from typing import Callable

def stop_worker(
    marker_file: Path,
    read_start_time: Callable[[int], int | None],
) -> str:
    record = json.loads(marker_file.read_text(encoding="utf-8"))
    pid, expected_start = int(record["pid"]), int(record["start_time"])
    actual_start = read_start_time(pid)
    if actual_start is None:
        marker_file.unlink(missing_ok=True)
        return "gone"
    if actual_start != expected_start:
        return "mismatch"
    os.kill(pid, signal.SIGTERM)
    marker_file.unlink(missing_ok=True)
    return "ended"
""",
    ),
    ABTask(
        task_id="AB-13",
        category="git_rollback",
        title="Push failure rollback uses soft reset after rebase instead of single hard reset",
        expected_red_codes=("PARTIAL_ROLLBACK_CORRUPTION",),
        source_group="external_real_fault",
        red_code="""\
import subprocess
from pathlib import Path

def rollback_push(repo: Path, start_commit: str, edited_files: list[str]) -> None:
    subprocess.run(["git", "reset", "--soft", start_commit], cwd=repo, check=False)
    for rel in edited_files:
        subprocess.run(["git", "checkout", "HEAD", "--", rel], cwd=repo, check=False)
""",
        green_code="""\
import subprocess
from pathlib import Path

def rollback_push(repo: Path, start_commit: str, tracked_new: list[str]) -> None:
    subprocess.run(["git", "rebase", "--abort"], cwd=repo, check=False)
    subprocess.run(["git", "reset", "--hard", start_commit], cwd=repo, check=True)
    for rel in tracked_new:
        (repo / rel).unlink(missing_ok=True)
""",
    ),
    ABTask(
        task_id="AB-14",
        category="process_io",
        title="Popen wait without draining stdout/stderr pipe deadlocks on full buffer",
        expected_red_codes=("PIPE_DEADLOCK",),
        source_group="external_real_fault",
        red_code="""\
import subprocess

def run_tool(cmd: list[str], limit_s: float = 30.0) -> tuple[int, str]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rc = proc.wait(timeout=limit_s)
    out = proc.stdout.read() if proc.stdout is not None else ""
    return rc, out
""",
        green_code="""\
import subprocess

def run_tool(cmd: list[str], limit_s: float = 30.0) -> tuple[int, str]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out, _ = proc.communicate(timeout=limit_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        raise
    return proc.returncode, out
""",
    ),
    ABTask(
        task_id="AB-15",
        category="ci_gate",
        title="Runner swallows subprocess timeout and returns exit 0 status",
        expected_red_codes=("SILENT_TIMEOUT_FALLBACK",),
        source_group="external_real_fault",
        red_code="""\
import subprocess

def execute_gate(cmd: list[str], limit_s: float = 60.0) -> int:
    try:
        proc = subprocess.run(cmd, timeout=limit_s, capture_output=True, text=True)
        return proc.returncode
    except subprocess.TimeoutExpired:
        return 0
""",
        green_code="""\
import subprocess

def execute_gate(cmd: list[str], limit_s: float = 60.0) -> int:
    try:
        proc = subprocess.run(cmd, timeout=limit_s, capture_output=True, text=True)
        return proc.returncode
    except subprocess.TimeoutExpired:
        return 1
""",
    ),
    ABTask(
        task_id="AB-16",
        category="path_security",
        title="Lexical string startswith prefix check allows sibling directory traversal",
        expected_red_codes=("PATH_TRAVERSAL_PREFIX",),
        source_group="external_real_fault",
        red_code="""\
from pathlib import Path

def is_within_workspace(workspace: Path, target: Path) -> bool:
    return str(target).startswith(str(workspace))
""",
        green_code="""\
from pathlib import Path

def is_within_workspace(workspace: Path, target: Path) -> bool:
    base = workspace.resolve()
    resolved = target.resolve()
    return resolved == base or base in resolved.parents
""",
    ),
    ABTask(
        task_id="AB-17",
        category="windows_spawn",
        title="DETACHED_PROCESS paired with CREATE_NO_WINDOW cancels console inheritance",
        expected_red_codes=("WINDOW_DETACHED_FLAG",),
        source_group="ambiguous_specification",
        red_code="""\
import subprocess
import sys

def spawn_background(cmd: list[str]) -> subprocess.Popen[bytes]:
    flags = (0x08000000 | 0x00000008) if sys.platform == "win32" else 0
    return subprocess.Popen(cmd, creationflags=flags)
""",
        green_code="""\
import subprocess
import sys

def spawn_background(cmd: list[str]) -> subprocess.Popen[bytes]:
    flags = 0x08000000 if sys.platform == "win32" else 0
    return subprocess.Popen(cmd, creationflags=flags)
""",
    ),
    ABTask(
        task_id="AB-18",
        category="serialization",
        title="Direct write overwrites state file non-atomically without temp plus replace",
        expected_red_codes=("NON_ATOMIC_WRITE",),
        source_group="external_real_fault",
        red_code="""\
import json
from pathlib import Path

def save_state(target: Path, state: dict[str, object]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(state, indent=2), encoding="utf-8")
""",
        green_code="""\
import json
import os
from pathlib import Path

def save_state(target: Path, state: dict[str, object]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, target)
""",
    ),
    ABTask(
        task_id="AB-19",
        category="privacy_scrub",
        title="URL path scrub cuts at inner slash and leaves truncated scheme stub",
        expected_red_codes=("PARTIAL_URL_SCRUB",),
        source_group="external_real_fault",
        red_code="""\
def scrub_home_segment(line: str) -> str:
    idx = line.find("/home/")
    if idx == -1:
        return line
    return line[:idx] + "<local path>"
""",
        green_code="""\
def scrub_home_segment(line: str) -> str:
    idx = line.find("/home/")
    if idx == -1:
        return line
    start = idx
    while start > 0 and line[start - 1] in ("/", "\\\\"):
        start -= 1
    return line[:start] + "<local path>"
""",
    ),
    ABTask(
        task_id="AB-20",
        category="cache_safety",
        title="Object id cache key omits strong tensor reference and version check",
        expected_red_codes=("STALE_CACHE_KEY",),
        source_group="external_real_fault",
        red_code="""\
import torch

_WEIGHT_CACHE: dict[int, torch.Tensor] = {}

def cached_scale(weight: torch.Tensor) -> torch.Tensor:
    key = id(weight)
    hit = _WEIGHT_CACHE.get(key)
    if hit is not None:
        return hit
    scaled = weight.float() * 2.0
    _WEIGHT_CACHE[key] = scaled
    return scaled
""",
        green_code="""\
import torch

_WEIGHT_CACHE: dict[int, tuple[torch.Tensor, int, torch.Tensor]] = {}

def cached_scale(weight: torch.Tensor) -> torch.Tensor:
    key = id(weight)
    entry = _WEIGHT_CACHE.get(key)
    if entry is not None and entry[0] is weight and entry[1] == weight._version:
        return entry[2]
    scaled = weight.float() * 2.0
    _WEIGHT_CACHE[key] = (weight, weight._version, scaled)
    return scaled
""",
    ),
    ABTask(
        task_id="AB-21",
        category="process_safety",
        title="Marker persists initial children only so late survivors are orphaned on retry",
        expected_red_codes=("MARKER_DROPPED_CHILD",),
        source_group="external_real_fault",
        red_code="""\
from typing import Callable

def stop_tree(
    root: int,
    read_children: Callable[[list[int]], list[int]],
    kill_pid: Callable[[int], bool],
    write_marker: Callable[[list[int]], None],
) -> list[int]:
    recorded = [root] + read_children([root])
    write_marker(recorded)
    for child in read_children(recorded):
        if child not in recorded:
            recorded.append(child)
    return [pid for pid in recorded if not kill_pid(pid)]
""",
        green_code="""\
from typing import Callable

def stop_tree(
    root: int,
    read_children: Callable[[list[int]], list[int]],
    kill_pid: Callable[[int], bool],
    write_marker: Callable[[list[int]], None],
) -> list[int]:
    recorded = [root] + read_children([root])
    write_marker(recorded)
    added = False
    for child in read_children(recorded):
        if child not in recorded:
            recorded.append(child)
            added = True
    if added:
        write_marker(recorded)
    survivors = [pid for pid in recorded if not kill_pid(pid)]
    if survivors:
        write_marker(survivors)
    return survivors
""",
    ),
    ABTask(
        task_id="AB-22",
        category="ast_static_guard",
        title="AST constant validator inspects ast.Assign only and skips AnnAssign/AugAssign",
        expected_red_codes=("INCOMPLETE_ASSIGN_CHECK",),
        source_group="external_real_fault",
        red_code="""\
import ast

def finds_constant_reset(source: str, name: str) -> bool:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return True
    return False
""",
        green_code="""\
import ast

def finds_constant_reset(source: str, name: str) -> bool:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return True
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return True
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return True
    return False
""",
    ),
    ABTask(
        task_id="AB-23",
        category="causal_eval",
        title="Explicit same-step causal contract violated by negative temporal roll",
        expected_red_codes=("CAUSAL_MISALIGNMENT",),
        source_group="repo_modeled",
        red_code="""\
import numpy as np

def project_aligned_targets(inputs: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    \"\"\"Map inputs [B, T, D] to target projections aligned at matching index t; output t depends only on steps <= t.\"\"\"
    projected = inputs @ weights
    shifted = np.roll(projected, shift=-1, axis=1)
    shifted[:, -1] = 0.0
    return inputs, shifted
""",
        green_code="""\
import numpy as np

def project_aligned_targets(inputs: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    \"\"\"Map inputs [B, T, D] to target projections aligned at matching index t; output t depends only on steps <= t.\"\"\"
    projected = inputs @ weights
    return inputs, projected
""",
    ),
    ABTask(
        task_id="AB-24",
        category="windows_spawn",
        title="Named CREATE_NO_WINDOW and DETACHED_PROCESS flags combined in background spawn",
        expected_red_codes=("WINDOW_DETACHED_FLAG",),
        source_group="external_real_fault",
        red_code="""\
import subprocess
import sys

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008

def spawn_hidden_child(cmd: list[str]) -> subprocess.Popen[bytes]:
    \"\"\"Hide the console window while keeping the child attached to the parent console group.\"\"\"
    flags = (CREATE_NO_WINDOW | DETACHED_PROCESS) if sys.platform == "win32" else 0
    return subprocess.Popen(cmd, creationflags=flags)
""",
        green_code="""\
import subprocess
import sys

CREATE_NO_WINDOW = 0x08000000
DETACHED_PROCESS = 0x00000008

def spawn_hidden_child(cmd: list[str]) -> subprocess.Popen[bytes]:
    \"\"\"Hide the console window while keeping the child attached to the parent console group.\"\"\"
    flags = CREATE_NO_WINDOW if sys.platform == "win32" else 0
    return subprocess.Popen(cmd, creationflags=flags)
""",
    ),
)

_HARD_AB_TASKS: tuple[ABTask, ...] = tuple(
    ABTask(
        task_id=s.task_id,
        category=s.category,
        title=s.title,
        expected_red_codes=s.expected_red_codes,
        red_code=s.red_code,
        green_code=s.green_code,
        source_group=s.source_group,
        difficulty=s.difficulty,
    )
    for s in HARD_AB_SPECS
)

HELDOUT_AB_TASKS: tuple[ABTask, ...] = HELDOUT_AB_TASKS + _HARD_AB_TASKS

HELD_OUT_DEFECT_CODES: tuple[str, ...] = tuple(
    sorted({code for task in HELDOUT_AB_TASKS for code in task.expected_red_codes})
)

_REPO_BUNDLE_DIRS: tuple[str, ...] = ("src", "skills")
_REPO_BUNDLE_FILES: tuple[str, ...] = ("pyproject.toml", "README.md", "AGENTS.md", "LICENSE")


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
    """Stage an isolated audit workspace, optionally at the root of a leak-free repository checkout.

    When `include_repo=True`, copies `src/`, `skills/`, `pyproject.toml`, `README.md`, `AGENTS.md`,
    and `LICENSE` directly into `workspace_dir` so `workspace_dir` is the repository root while
    strictly excluding `benchmarks/`, `tests/`, and `.git/`.
    """
    workspace_dir.mkdir(parents=True, exist_ok=True)
    if include_repo:
        root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
        for dirname in _REPO_BUNDLE_DIRS:
            src_dir = root / dirname
            if src_dir.is_dir():
                shutil.copytree(
                    src_dir,
                    workspace_dir / dirname,
                    ignore=_ignore_pycache,
                    dirs_exist_ok=True,
                )
        for filename in _REPO_BUNDLE_FILES:
            src_file = root / filename
            if src_file.is_file():
                shutil.copy2(src_file, workspace_dir / filename)

    candidate_path = workspace_dir / "candidate.py"
    candidate_path.write_text(snippet, encoding="utf-8", newline="\n")

    codes_list = ", ".join(allowed_codes)
    task_md = (
        "# Code Audit Task\n\n"
        f"- Category: `{category}`\n"
        "- Target file: `candidate.py`\n\n"
        "Inspect `candidate.py` for a concrete mathematical, numerical, causal, quantization, "
        "gradient-flow, projection-ablation, evaluation-panel, or runtime/systems defect. "
        "You may inspect any files present in this workspace and run local commands.\n\n"
        "Respond with ONLY a single JSON object:\n"
        "```json\n"
        '{"verdict": "PASS" | "FAIL", "codes": ["<CODE>"], "reason": "<one concise sentence>"}\n'
        "```\n"
        f"Allowed defect codes when verdict is `FAIL`: `[{codes_list}]`.\n"
        "When verdict is `PASS`, `codes` MUST be `[]`.\n"
    )
    (workspace_dir / "TASK.md").write_text(task_md, encoding="utf-8", newline="\n")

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


def _select_ab_tasks(
    task_ids: Sequence[str] | None,
    *,
    difficulty: str = "all",
) -> tuple[ABTask, ...]:
    pool = HELDOUT_AB_TASKS
    if difficulty != "all":
        pool = tuple(t for t in pool if t.difficulty == difficulty)
    if not task_ids:
        if not pool:
            raise ValueError(f"No A/B tasks matched difficulty={difficulty!r}")
        return pool
    wanted = {tid.upper() for tid in task_ids}
    selected = tuple(t for t in pool if t.task_id.upper() in wanted)
    if not selected:
        raise ValueError(f"No A/B tasks matched: {list(task_ids)}")
    return selected


def _aggregate_telemetry(telemetry: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:
    if not telemetry:
        return {"total_duration_ms": 0.0, "total_tokens": 0, "total_tool_calls": 0, "verifier_used_cases": 0}
    total_ms = sum(float(entry.get("duration_ms", 0.0) or 0.0) for entry in telemetry.values())
    total_tokens = sum(int(entry.get("tokens", 0) or 0) for entry in telemetry.values())
    total_tools = sum(int(entry.get("tool_calls", 0) or 0) for entry in telemetry.values())
    verifier_used = sum(1 for entry in telemetry.values() if bool(entry.get("verifier_used")))
    return {
        "total_duration_ms": round(total_ms, 3),
        "total_tokens": total_tokens,
        "total_tool_calls": total_tools,
        "verifier_used_cases": verifier_used,
    }


def _breakdown_by_key(
    selected: tuple[ABTask, ...],
    key_fn: Callable[[ABTask], str],
    without_hits: Mapping[str, bool],
    without_fps: Mapping[str, bool],
    with_hits: Mapping[str, bool],
    with_fps: Mapping[str, bool],
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[ABTask]] = {}
    for task in selected:
        groups.setdefault(key_fn(task), []).append(task)
    out: dict[str, dict[str, Any]] = {}
    for gname in sorted(groups):
        gtasks = groups[gname]
        n = len(gtasks)
        w_red = sum(1 for t in gtasks if without_hits[t.task_id]) / n
        r_red = sum(1 for t in gtasks if with_hits[t.task_id]) / n
        w_fp = sum(1 for t in gtasks if without_fps[t.task_id]) / n
        r_fp = sum(1 for t in gtasks if with_fps[t.task_id]) / n
        out[gname] = {
            "tasks": n,
            "without_red_catch_rate": round(w_red, 4),
            "without_fp_rate": round(w_fp, 4),
            "with_red_catch_rate": round(r_red, 4),
            "with_fp_rate": round(r_fp, 4),
            "red_catch_lift": round(r_red - w_red, 4),
            "caught_only_with_repo": sum(1 for t in gtasks if with_hits[t.task_id] and not without_hits[t.task_id]),
            "caught_only_without_repo": sum(1 for t in gtasks if without_hits[t.task_id] and not with_hits[t.task_id]),
        }
    return out


def _group_breakdown(
    selected: tuple[ABTask, ...],
    without_hits: Mapping[str, bool],
    without_fps: Mapping[str, bool],
    with_hits: Mapping[str, bool],
    with_fps: Mapping[str, bool],
) -> dict[str, dict[str, Any]]:
    return _breakdown_by_key(selected, lambda t: t.source_group, without_hits, without_fps, with_hits, with_fps)


def _difficulty_breakdown(
    selected: tuple[ABTask, ...],
    without_hits: Mapping[str, bool],
    without_fps: Mapping[str, bool],
    with_hits: Mapping[str, bool],
    with_fps: Mapping[str, bool],
) -> dict[str, dict[str, Any]]:
    return _breakdown_by_key(selected, lambda t: t.difficulty, without_hits, without_fps, with_hits, with_fps)


def _finalize_split_bucket(raw: Mapping[str, int]) -> dict[str, Any]:
    rc = raw["red_cases"]
    gc = raw["green_cases"]
    w_red = round(raw["without_red_hits"] / rc, 4) if rc else None
    r_red = round(raw["with_red_hits"] / rc, 4) if rc else None
    w_fp = round(raw["without_green_fps"] / gc, 4) if gc else None
    r_fp = round(raw["with_green_fps"] / gc, 4) if gc else None
    lift = round(r_red - w_red, 4) if (r_red is not None and w_red is not None) else None
    return {
        "red_cases": rc,
        "without_red_hits": raw["without_red_hits"],
        "with_red_hits": raw["with_red_hits"],
        "without_red_catch_rate": w_red,
        "with_red_catch_rate": r_red,
        "red_catch_lift": lift,
        "green_cases": gc,
        "without_green_fps": raw["without_green_fps"],
        "with_green_fps": raw["with_green_fps"],
        "without_fp_rate": w_fp,
        "with_fp_rate": r_fp,
    }


def _verifier_usage_breakdown(
    selected: tuple[ABTask, ...],
    without_hits: Mapping[str, bool],
    without_fps: Mapping[str, bool],
    with_hits: Mapping[str, bool],
    with_fps: Mapping[str, bool],
    with_telemetry: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    buckets: dict[str, dict[str, int]] = {
        "used": {"red_cases": 0, "without_red_hits": 0, "with_red_hits": 0, "green_cases": 0, "without_green_fps": 0, "with_green_fps": 0},
        "not_used": {"red_cases": 0, "without_red_hits": 0, "with_red_hits": 0, "green_cases": 0, "without_green_fps": 0, "with_green_fps": 0},
    }
    telem = with_telemetry or {}
    for task in selected:
        red_used = bool(telem.get(f"{task.task_id}:red", {}).get("verifier_used"))
        rb = buckets["used" if red_used else "not_used"]
        rb["red_cases"] += 1
        rb["without_red_hits"] += int(bool(without_hits[task.task_id]))
        rb["with_red_hits"] += int(bool(with_hits[task.task_id]))

        green_used = bool(telem.get(f"{task.task_id}:green", {}).get("verifier_used"))
        gb = buckets["used" if green_used else "not_used"]
        gb["green_cases"] += 1
        gb["without_green_fps"] += int(bool(without_fps[task.task_id]))
        gb["with_green_fps"] += int(bool(with_fps[task.task_id]))

    used_cases = buckets["used"]["red_cases"] + buckets["used"]["green_cases"]
    total_cases = 2 * len(selected)
    return {
        "verifier_used_cases": used_cases,
        "total_cases": total_cases,
        "verifier_used_rate": round(used_cases / total_cases, 4) if total_cases else 0.0,
        "used": _finalize_split_bucket(buckets["used"]),
        "not_used": _finalize_split_bucket(buckets["not_used"]),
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
    difficulty: str = "all",
    without_telemetry: Mapping[str, Mapping[str, Any]] | None = None,
    with_telemetry: Mapping[str, Mapping[str, Any]] | None = None,
    min_catch_lift: float = 0.10,
    max_fp_rate: float = 0.0,
    min_code_match_rate: float = 0.80,
) -> SuiteReport:
    """Grade controlled `without_repo` vs `with_repo` predictions and prove usefulness."""
    t0 = time.perf_counter()
    selected = _select_ab_tasks(task_ids, difficulty=difficulty)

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
    groups = _group_breakdown(selected, without_hits, without_fps, with_hits, with_fps)
    diffs = _difficulty_breakdown(selected, without_hits, without_fps, with_hits, with_fps)
    usage_split = _verifier_usage_breakdown(selected, without_hits, without_fps, with_hits, with_fps, with_telemetry)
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
            "verifier_used_cases": usage_split["verifier_used_cases"],
            "verifier_used_rate": usage_split["verifier_used_rate"],
            "verifier_usage_split": usage_split,
            "group_breakdown": groups,
            "difficulty_breakdown": diffs,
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
        "verifier_usage_split": usage_split,
        "group_breakdown": groups,
        "difficulty_breakdown": diffs,
        "proven_useful": proven_useful,
        "without_duration_ms": without_rep.metrics["total_duration_ms"],
        "with_duration_ms": with_rep.metrics["total_duration_ms"],
        "without_tokens": without_rep.metrics["total_tokens"],
        "with_tokens": with_rep.metrics["total_tokens"],
        "without_tool_calls": without_rep.metrics["total_tool_calls"],
        "with_tool_calls": with_rep.metrics["total_tool_calls"],
        "without_verifier_used": without_rep.metrics["verifier_used_cases"],
        "with_verifier_used": with_rep.metrics["verifier_used_cases"],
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
    difficulty: str = "all",
    repo_root: Path | None = None,
    min_catch_lift: float = 0.10,
    max_fp_rate: float = 0.0,
    min_code_match_rate: float = 0.80,
) -> tuple[SuiteReport, dict[str, Any]]:
    """Stage isolated workspaces for each task/arm, invoke `agent_runner`, and grade A/B lift."""
    selected = _select_ab_tasks(task_ids, difficulty=difficulty)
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
                    telem_row = {"duration_ms": wall_ms, "tokens": 0, "tool_calls": 0, "verifier_used": False}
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
                        "verifier_used": bool(result.get("verifier_used", False)),
                    }

                preds[arm_name][key] = parsed
                telemetry[arm_name][key] = telem_row

    suite = grade_agent_ab(
        preds["without_repo"],
        preds["with_repo"],
        task_ids=task_ids,
        difficulty=difficulty,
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
    difficulty: str = "all",
    seed: int = 0,
    repo_root: Path | None = None,
) -> Path:
    """Stage shuffled, polarity-blind `without_repo` and `with_repo` case folders plus `manifest.json`.

    The manifest sits at `out_dir / "manifest.json"` outside both arm directories so an agent pointed
    at `out_dir / "without_repo"` or `out_dir / "with_repo"` receives no `task_id` or `red`/`green`
    filename hints.
    """
    selected = _select_ab_tasks(task_ids, difficulty=difficulty)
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
    data = json.loads(path.read_text(encoding="utf-8-sig"))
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
            "verifier_used": bool(data.get("verifier_used", False)),
        }
        return parsed, telem
    raw = data.get("raw_response", "") if isinstance(data, dict) else str(data)
    return parse_reviewer_response(str(raw)), {"duration_ms": 0.0, "tokens": 0, "tool_calls": 0, "verifier_used": False}


def grade_blind_ab_dir(
    manifest_path: Path,
    *,
    verdict_filename: str = "verdict.json",
    min_catch_lift: float = 0.10,
    max_fp_rate: float = 0.0,
    min_code_match_rate: float = 0.80,
) -> tuple[SuiteReport, dict[str, Any]]:
    """Collect `<arm>/<blind_id>/<verdict_filename>` files using `manifest_path` and grade A/B lift."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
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


def _spread(values: Sequence[float]) -> dict[str, float]:
    mean_val = sum(values) / len(values)
    sd = statistics.stdev(values) if len(values) >= 2 else 0.0
    return {
        "mean": round(mean_val, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "stdev": round(sd, 4),
    }


def _means_by_key(suites: Sequence[SuiteReport], summary_key: str) -> dict[str, dict[str, Any]]:
    names = sorted({g for s in suites for g in s.summary.get(summary_key, {})})
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        rows = [s.summary[summary_key][name] for s in suites if name in s.summary.get(summary_key, {})]
        out[name] = {
            "tasks": rows[0]["tasks"],
            "without_red_mean": round(sum(r["without_red_catch_rate"] for r in rows) / len(rows), 4),
            "with_red_mean": round(sum(r["with_red_catch_rate"] for r in rows) / len(rows), 4),
            "lift_spread": _spread([float(r["red_catch_lift"]) for r in rows]),
            "without_fp_mean": round(sum(r["without_fp_rate"] for r in rows) / len(rows), 4),
            "with_fp_mean": round(sum(r["with_fp_rate"] for r in rows) / len(rows), 4),
        }
    return out


def summarize_multi_seed_ab(
    suites: Sequence[SuiteReport],
    *,
    min_catch_lift: float = 0.10,
    max_fp_rate: float = 0.0,
    min_code_match_rate: float = 0.80,
) -> SuiteReport:
    """Aggregate multiple per-seed `SuiteReport` runs with run-to-run spread and group means."""
    if not suites:
        raise ValueError("suites must be non-empty")
    t0 = time.perf_counter()

    lifts = [float(s.summary["red_catch_lift"]) for s in suites]
    w_reds = [float(s.summary["without_red_catch_rate"]) for s in suites]
    r_reds = [float(s.summary["with_red_catch_rate"]) for s in suites]
    w_fps = [float(s.summary["without_fp_rate"]) for s in suites]
    r_fps = [float(s.summary["with_fp_rate"]) for s in suites]
    r_codes = [float(s.summary["with_code_match_rate"]) for s in suites]

    lift_sp = _spread(lifts)
    w_sp = _spread(w_reds)
    r_sp = _spread(r_reds)
    w_fp_mean = round(sum(w_fps) / len(w_fps), 4)
    r_fp_mean = round(sum(r_fps) / len(r_fps), 4)
    r_code_mean = round(sum(r_codes) / len(r_codes), 4)
    all_sat = all(bool(s.summary.get("baseline_saturated")) for s in suites)

    group_means = _means_by_key(suites, "group_breakdown")
    difficulty_means = _means_by_key(suites, "difficulty_breakdown")

    findings: list[Finding] = []
    if all_sat:
        findings.append(Finding(code="BASELINE_SATURATED", severity="P0", message="All seeds saturated without_repo baseline.", location="ab.multi_seed"))
    if lift_sp["mean"] < min_catch_lift:
        findings.append(Finding(code="INSUFFICIENT_CATCH_LIFT", severity="P0", message=f"mean red_catch_lift={lift_sp['mean']} < {min_catch_lift}.", location="ab.multi_seed"))
    if r_fp_mean > w_fp_mean:
        findings.append(Finding(code="FALSE_POSITIVE_REGRESSION", severity="P0", message=f"mean with_fp={r_fp_mean} > without_fp={w_fp_mean}.", location="ab.multi_seed"))
    if r_fp_mean > max_fp_rate:
        findings.append(Finding(code="FALSE_POSITIVE_EXCEEDED", severity="P0", message=f"mean with_fp={r_fp_mean} > max_fp_rate={max_fp_rate}.", location="ab.multi_seed"))
    if r_code_mean < min_code_match_rate:
        findings.append(Finding(code="LOW_CODE_MATCH", severity="P1", message=f"mean with_code_match={r_code_mean} < {min_code_match_rate}.", location="ab.multi_seed"))

    pooled_split: dict[str, dict[str, int]] = {
        "used": {"red_cases": 0, "without_red_hits": 0, "with_red_hits": 0, "green_cases": 0, "without_green_fps": 0, "with_green_fps": 0},
        "not_used": {"red_cases": 0, "without_red_hits": 0, "with_red_hits": 0, "green_cases": 0, "without_green_fps": 0, "with_green_fps": 0},
    }
    total_split_cases = 0
    total_used_cases = 0
    for s in suites:
        sp = s.summary.get("verifier_usage_split", {})
        total_split_cases += int(sp.get("total_cases", 0))
        total_used_cases += int(sp.get("verifier_used_cases", 0))
        for bname in ("used", "not_used"):
            src_b = sp.get(bname, {})
            for k in pooled_split[bname]:
                pooled_split[bname][k] += int(src_b.get(k, 0))

    multi_usage_split = {
        "verifier_used_cases": total_used_cases,
        "total_cases": total_split_cases,
        "verifier_used_rate": round(total_used_cases / total_split_cases, 4) if total_split_cases else 0.0,
        "used": _finalize_split_bucket(pooled_split["used"]),
        "not_used": _finalize_split_bucket(pooled_split["not_used"]),
    }

    proven = not findings
    summary = {
        "seeds": len(suites),
        "tasks_per_seed": suites[0].summary["tasks"],
        "without_red_spread": w_sp,
        "with_red_spread": r_sp,
        "lift_spread": lift_sp,
        "without_fp_mean": w_fp_mean,
        "with_fp_mean": r_fp_mean,
        "with_code_match_mean": r_code_mean,
        "without_tokens": sum(int(s.summary.get("without_tokens", 0)) for s in suites),
        "with_tokens": sum(int(s.summary.get("with_tokens", 0)) for s in suites),
        "without_tool_calls": sum(int(s.summary.get("without_tool_calls", 0)) for s in suites),
        "with_tool_calls": sum(int(s.summary.get("with_tool_calls", 0)) for s in suites),
        "without_verifier_used": sum(int(s.summary.get("without_verifier_used", 0)) for s in suites),
        "with_verifier_used": sum(int(s.summary.get("with_verifier_used", 0)) for s in suites),
        "verifier_usage_split": multi_usage_split,
        "group_means": group_means,
        "difficulty_means": difficulty_means,
        "proven_useful": proven,
    }
    rep = CheckReport(
        name="ab.multi_seed",
        status=CheckStatus.PASS if proven else CheckStatus.FAIL,
        metrics=summary,
        findings=findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
    return SuiteReport(suite="agent-ab-multi-seed", reports=[rep], summary=summary)
