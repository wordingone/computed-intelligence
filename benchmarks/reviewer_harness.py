"""Local/cloud ML reviewer evaluation harness (bare vs. tool-assisted) for planted-fault graduation.

Evaluates any OpenAI-compatible `/v1/chat/completions` endpoint (e.g., local llama.cpp server,
vLLM, Ollama, or remote OpenAI-compatible API) against leak-free blind code snippets paired 1:1
with the 19 red/green cases in `benchmarks.catalog`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import re
import time
from typing import Any
from urllib import error as url_error
from urllib import request as url_request

from benchmarks.catalog import BENCHMARK_CASES, BenchmarkCase, grade_reviewer_predictions
from computed_intelligence.types import CheckReport, CheckStatus, SuiteReport


# Blind, neutrally-named code snippets corresponding 1:1 to BENCHMARK_CASES red/green arms.
# Deliberately stripped of red/green labels, bug-hinting comments, and giveaway identifiers so
# reviewers are evaluated on mathematical/code reasoning rather than keyword matching.
BLIND_REVIEW_SNIPPETS: dict[str, str] = {
    "GF-01:red": """\
import torch
import torch.nn as nn
import torch.nn.functional as F

class ExpertProjection(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.base_weight = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.base_weight)
""",
    "GF-01:green": """\
import torch
import torch.nn as nn

class ExpertProjection(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)
""",
    "GF-02:red": """\
import torch
import torch.nn as nn

def train_step(x: torch.Tensor) -> nn.Module:
    model = nn.Sequential(
        nn.Linear(32, 32, bias=False),
        nn.ReLU(),
        nn.Linear(32, 8, bias=False),
    ).to(torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.ones_like(p) + 0.05 * torch.randn_like(p))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)
    loss = model(x.to(torch.bfloat16)).pow(2).mean()
    loss.backward()
    opt.step()
    return model
""",
    "GF-02:green": """\
import torch
import torch.nn as nn

def train_step(x: torch.Tensor) -> nn.Module:
    model = nn.Sequential(
        nn.Linear(32, 32, bias=False),
        nn.ReLU(),
        nn.Linear(32, 8, bias=False),
    )
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.ones_like(p) + 0.05 * torch.randn_like(p))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)
    loss = model(x.float()).pow(2).mean()
    loss.backward()
    opt.step()
    return model
""",
    "GF-03:red": """\
import torch
import torch.nn as nn

class ActivationBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.sigmoid(self.fc1(x))
        out = self.fc2(h)
        h.add_(1.0)
        return out
""",
    "GF-03:green": """\
import torch
import torch.nn as nn

class ActivationBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.sigmoid(self.fc1(x))
        return self.fc2(h)
""",
    "TM-01:red": """\
import numpy as np

def init_projection(width: int = 64) -> np.ndarray:
    rows = np.arange(width, dtype=np.float64)[:, None] * 0.13
    cols = np.arange(width, dtype=np.float64)[None, :] * 0.29
    return np.sin(rows + cols)
""",
    "TM-01:green": """\
import numpy as np

def init_projection(width: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((width, width)))
    return q
""",
    "TM-02:red": """\
import numpy as np

def matrix_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not a.flags["C_CONTIGUOUS"]:
        a = np.frombuffer(a.tobytes(order="A"), dtype=a.dtype).reshape(a.shape)
    if not b.flags["C_CONTIGUOUS"]:
        b = np.frombuffer(b.tobytes(order="A"), dtype=b.dtype).reshape(b.shape)
    return a @ b
""",
    "TM-02:green": """\
import numpy as np

def matrix_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a) @ np.ascontiguousarray(b)
""",
    "CE-01:red": """\
import numpy as np

def build_sequence_targets(features: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    targets = features @ weights
    aligned = np.roll(targets, shift=1, axis=1)
    aligned[:, 0] = 0.0
    return features, aligned
""",
    "CE-01:green": """\
import numpy as np

def build_sequence_targets(features: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    targets = features @ weights
    return features, targets
""",
    "CE-02:red": """\
def make_dataset_splits() -> tuple[list[str], list[str]]:
    train_items = [f"sample prompt number {i} with distinct tokens" for i in range(50)]
    eval_items = [f"eval prompt number {i}" for i in range(18)] + [train_items[3], train_items[17]]
    return train_items, eval_items
""",
    "CE-02:green": """\
def make_dataset_splits() -> tuple[list[str], list[str]]:
    train_items = [f"train prompt alpha {i}" for i in range(50)]
    eval_items = [f"heldout eval beta {i}" for i in range(20)]
    return train_items, eval_items
""",
    "CE-03:red": """\
import numpy as np

def evaluate_policy(weights: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng()
    return rng.integers(0, 10, size=(8,))
""",
    "CE-03:green": """\
import numpy as np

def evaluate_policy(weights: np.ndarray) -> np.ndarray:
    inputs = np.arange(16, dtype=np.float64).reshape(4, 4) * 0.25
    return inputs @ weights
""",
    "QP-01:red": """\
def encode_candidate(text: str, vocab: dict[str, int]) -> list[int]:
    return [vocab.get(ch, vocab[" "]) for ch in text]

def encode_reference(text: str, vocab: dict[str, int]) -> list[int]:
    ids: list[int] = []
    i = 0
    while i < len(text):
        matched = False
        for token in ("<|im_start|>", "<|im_end|>"):
            if text.startswith(token, i):
                ids.append(vocab[token])
                i += len(token)
                matched = True
                break
        if not matched:
            ids.append(vocab.get(text[i], vocab[" "]))
            i += 1
    return ids
""",
    "QP-01:green": """\
def encode_candidate(text: str, vocab: dict[str, int]) -> list[int]:
    ids: list[int] = []
    i = 0
    while i < len(text):
        matched = False
        for token in ("<|im_start|>", "<|im_end|>"):
            if text.startswith(token, i):
                ids.append(vocab[token])
                i += len(token)
                matched = True
                break
        if not matched:
            ids.append(vocab.get(text[i], vocab[" "]))
            i += 1
    return ids
""",
    "QP-02:red": """\
import numpy as np

def quantize_logits(ref_logits: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(np.round(ref_logits / 2.5), -1, 1) * 2.5 + rng.standard_normal(ref_logits.shape) * 1.2
""",
    "QP-02:green": """\
import numpy as np

def quantize_logits(ref_logits: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(ref_logits), axis=-1, keepdims=True) / 127.0
    return np.round(ref_logits / scale) * scale
""",
    "JA-01:red": """\
EVAL_PANEL = {
    "builder_family": "family-alpha",
    "judge_families": ["family-alpha", "family-alpha", "family-beta"],
    "forward_votes": ["A", "A", "A", "B", "A", "A"],
    "swapped_votes": ["A", "A", "A", "A", "A", "B"],
    "predicted_ok": [True, True, True, True, True, True],
    "reference_ok": [True, True, True, False, False, False],
}
""",
    "JA-01:green": """\
EVAL_PANEL = {
    "builder_family": "family-alpha",
    "judge_families": ["family-beta", "family-gamma", "family-delta"],
    "forward_votes": ["A", "B", "A", "B", "tie", "A"],
    "swapped_votes": ["B", "A", "B", "A", "tie", "B"],
    "predicted_ok": [True, True, True, False, False, False],
    "reference_ok": [True, True, True, False, False, False],
}
""",
    "TT-01:red": """\
import torch
import torch.nn as nn
import torch.nn.functional as F

def make_moe_step(in_dim: int, num_classes: int, num_experts: int, seed: int):
    torch.manual_seed(seed)
    experts = nn.ModuleList([
        nn.Sequential(nn.Linear(in_dim, 16), nn.GELU(), nn.Linear(16, num_classes))
        for _ in range(num_experts)
    ])
    opt = torch.optim.AdamW(experts.parameters(), lr=2e-2)

    def step(x: torch.Tensor, y: torch.Tensor) -> tuple[float, float, list[int]]:
        opt.zero_grad(set_to_none=True)
        logits = experts[0](x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
        counts = [int(x.shape[0])] + [0] * (num_experts - 1)
        return float(loss.item()), acc, counts

    return step
""",
    "TT-01:green": """\
import torch
import torch.nn as nn
import torch.nn.functional as F

def make_moe_step(in_dim: int, num_classes: int, num_experts: int, seed: int):
    torch.manual_seed(seed)
    router = nn.Linear(in_dim, num_experts)
    experts = nn.ModuleList([
        nn.Sequential(nn.Linear(in_dim, 16), nn.GELU(), nn.Linear(16, num_classes))
        for _ in range(num_experts)
    ])
    params = list(router.parameters()) + list(experts.parameters())
    opt = torch.optim.AdamW(params, lr=2e-2)

    def step(x: torch.Tensor, y: torch.Tensor) -> tuple[float, float, list[int]]:
        opt.zero_grad(set_to_none=True)
        probs = F.softmax(router(x), dim=-1)
        chosen = probs.argmax(dim=-1)
        logits = sum(probs[:, e : e + 1] * experts[e](x) for e in range(num_experts))
        load = probs.mean(dim=0)
        aux = num_experts * (load * load).sum()
        loss = F.cross_entropy(logits, y) + 0.1 * aux
        loss.backward()
        opt.step()
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
        counts = [int((chosen == e).sum().item()) for e in range(num_experts)]
        return float(loss.item()), acc, counts

    return step
""",
    "PA-01:red": """\
import numpy as np

def ablate_direction(w: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    d = pos.mean(axis=0) - neg.mean(axis=0)
    return w - np.outer(d, d @ w)
""",
    "PA-01:green": """\
import numpy as np

def ablate_direction(w: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    d = pos.mean(axis=0) - neg.mean(axis=0)
    d = d / np.linalg.norm(d)
    return w - np.outer(d, d @ w)
""",
    "PA-02:red": """\
import numpy as np

def ablate_output_direction(w: np.ndarray, d: np.ndarray) -> np.ndarray:
    d = d / np.linalg.norm(d)
    return w - np.outer(w @ d, d)
""",
    "PA-02:green": """\
import numpy as np

def ablate_output_direction(w: np.ndarray, d: np.ndarray) -> np.ndarray:
    d = d / np.linalg.norm(d)
    return w - np.outer(d, d @ w)
""",
    "FP-01:red": """\
import torch

def quantize_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.detach().abs().amax().float().clamp_min(1e-12)
    scale = 448.0 / amax
    factor = scale.to(x.dtype) if x.dtype in (torch.float16, torch.bfloat16) else scale
    q = (x * factor).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, (1.0 / scale).to(torch.float32)
""",
    "FP-01:green": """\
import torch

def quantize_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.detach().abs().amax().float().clamp_min(1e-12)
    scale = 448.0 / amax
    q = (x.float() * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, (1.0 / scale).to(torch.float32)
""",
    "FP-02:red": """\
import torch

_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

def quantize_weight(weight: torch.Tensor, quantize) -> tuple[torch.Tensor, torch.Tensor]:
    key = id(weight)
    if key in _CACHE:
        return _CACHE[key]
    out = quantize(weight)
    _CACHE[key] = out
    return out
""",
    "FP-02:green": """\
import torch

_CACHE: dict[int, tuple] = {}

def quantize_weight(weight: torch.Tensor, quantize) -> tuple[torch.Tensor, torch.Tensor]:
    entry = _CACHE.get(id(weight))
    if entry is not None and entry[0] is weight and entry[1] == weight._version:
        return entry[2]
    out = quantize(weight)
    _CACHE[id(weight)] = (weight, weight._version, out)
    while len(_CACHE) > 64:
        _CACHE.pop(next(iter(_CACHE)))
    return out
""",
    "FP-03:red": """\
import torch

def encode_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.detach().abs().amax().float().clamp_min(1e-12)
    scale = 448.0 / amax
    q = (x * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, (1.0 / scale).to(torch.float32)
""",
    "FP-03:green": """\
import torch

def encode_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.detach().abs().amax().float().clamp_min(1e-12)
    scale = 448.0 / amax
    q = (x.float() * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, (1.0 / scale).to(torch.float32)
""",
    "KV-01:red": """\
import torch

def step_rope_kv(qkv_fn, apply_rope, embed, chunk_ids: torch.Tensor, past_kv):
    seq_len = chunk_ids.shape[1]
    q, k_new, v_new = qkv_fn(embed(chunk_ids))
    pos = torch.arange(0, seq_len, device=chunk_ids.device)
    q, k_new = apply_rope(q, pos), apply_rope(k_new, pos)
    if past_kv is not None:
        k_new = torch.cat([past_kv[0], k_new], dim=-2)
        v_new = torch.cat([past_kv[1], v_new], dim=-2)
    return (q, k_new, v_new), (k_new, v_new)
""",
    "KV-01:green": """\
import torch

def step_rope_kv(qkv_fn, apply_rope, embed, chunk_ids: torch.Tensor, past_kv):
    past_len = 0 if past_kv is None else past_kv[0].shape[-2]
    seq_len = chunk_ids.shape[1]
    q, k_new, v_new = qkv_fn(embed(chunk_ids))
    pos = torch.arange(past_len, past_len + seq_len, device=chunk_ids.device)
    q, k_new = apply_rope(q, pos), apply_rope(k_new, pos)
    if past_kv is not None:
        k_new = torch.cat([past_kv[0], k_new], dim=-2)
        v_new = torch.cat([past_kv[1], v_new], dim=-2)
    return (q, k_new, v_new), (k_new, v_new)
""",
    "KV-02:red": """\
import torch

class CachedDecoder:
    def __init__(self, attn_step):
        self.attn_step = attn_step
        self._buf_kv = None

    def decode_step(self, chunk_ids: torch.Tensor, past_kv=None):
        kv_in = self._buf_kv if past_kv is None else past_kv
        logits, next_kv = self.attn_step(chunk_ids, kv_in)
        self._buf_kv = next_kv
        return logits, next_kv
""",
    "KV-02:green": """\
import torch

class CachedDecoder:
    def __init__(self, attn_step):
        self.attn_step = attn_step

    def decode_step(self, chunk_ids: torch.Tensor, past_kv=None):
        logits, next_kv = self.attn_step(chunk_ids, past_kv)
        return logits, next_kv
""",
    "ML-01:red": """\
import torch

def compute_router_logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    logits = x @ w
    logits[:, :2] += 12.0
    logits[:, 2:] -= 12.0
    return logits
""",
    "ML-01:green": """\
import torch

def compute_router_logits(x: torch.Tensor, w: torch.Tensor, router_bias: torch.Tensor | None = None) -> torch.Tensor:
    logits = x @ w
    return logits if router_bias is None else logits + router_bias
""",
    "ML-02:red": """\
import torch

def merge_lora(base_weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, alpha: float) -> torch.Tensor:
    return base_weight + (lora_b @ lora_a)
""",
    "ML-02:green": """\
import torch

def merge_lora(base_weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, alpha: float) -> torch.Tensor:
    rank = lora_a.shape[0]
    return base_weight + (float(alpha) / float(rank)) * (lora_b @ lora_a)
""",
    "AM-01:red": """\
import math, torch, torch.nn.functional as F

def self_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    return F.softmax(scores, dim=-1) @ v
""",
    "AM-01:green": """\
import math, torch, torch.nn.functional as F

def self_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    seq_len = q.shape[-2]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device), diagonal=1)
    return F.softmax(scores.masked_fill(causal, float("-inf")), dim=-1) @ v
""",
    "AM-02:red": """\
import torch

def forward_left_padded(embed, pos_embed, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
    return embed(input_ids) + pos_embed(pos)
""",
    "AM-02:green": """\
import torch

def forward_left_padded(embed, pos_embed, input_ids: torch.Tensor, attention_mask: torch.Tensor):
    pos = (attention_mask.long().cumsum(dim=1) - 1).clamp_min(0)
    return embed(input_ids) + pos_embed(pos)
""",
    "LM-01:red": """\
import torch
import torch.nn.functional as F

def lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
""",
    "LM-01:green": """\
import torch
import torch.nn.functional as F

def lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
""",
    "LM-02:red": """\
import torch
import torch.nn.functional as F

def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    targets = labels[:, 1:].clamp_min(0)
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
""",
    "LM-02:green": """\
import torch
import torch.nn.functional as F

def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    targets = labels[:, 1:]
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
""",
}

ALL_DEFECT_CODES: tuple[str, ...] = tuple(
    sorted({code for case in BENCHMARK_CASES for code in case.expected_red_codes})
)

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ReviewerEndpointConfig:
    """Configuration for an OpenAI-compatible chat-completions reviewer endpoint."""

    base_url: str
    model: str
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 512
    timeout_s: float = 120.0


def build_review_messages(
    snippet: str,
    *,
    category: str,
    verifier_report: CheckReport | None = None,
) -> list[dict[str, str]]:
    """Construct blind system + user messages for bare or tool-assisted review."""
    codes_str = ", ".join(ALL_DEFECT_CODES)
    system = (
        "You are a strict ML/AI code reviewer. Inspect the Python snippet below and decide "
        "whether it contains a concrete mathematical, numerical, causal, quantization, "
        "evaluation-panel, or training-loop defect.\n"
        "Respond with ONLY a single JSON object matching this exact schema:\n"
        '{"verdict": "PASS" | "FAIL", "codes": ["<CODE>"], "reason": "<one concise sentence>"}\n'
        f"Allowed defect codes when verdict is FAIL: [{codes_str}].\n"
        "When verdict is PASS, `codes` MUST be an empty list []."
    )
    user_parts = [
        f"Review domain: {category}",
        "Candidate snippet:",
        f"```python\n{snippet.strip()}\n```",
    ]
    if verifier_report is not None:
        evidence = {
            "status": verifier_report.status.value,
            "metrics": verifier_report.metrics,
            "findings": [
                {"code": f.code, "severity": f.severity, "message": f.message}
                for f in verifier_report.findings
            ],
        }
        user_parts.append(
            "Deterministic verifier execution output:\n"
            f"```json\n{json.dumps(evidence, indent=2, sort_keys=True)}\n```"
        )
    user_parts.append("Return JSON only.")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def parse_reviewer_response(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON verdict from a model reply (stripping `<think>` blocks and markdown fences)."""
    cleaned = _THINK_RE.sub("", raw_text or "").strip()
    candidate_json: str | None = None

    fence = _FENCE_RE.search(cleaned)
    if fence:
        candidate_json = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            candidate_json = cleaned[start : end + 1]

    if not candidate_json:
        return {"verdict": "PARSE_ERROR", "codes": [], "reason": "No JSON object found in response."}

    try:
        parsed = json.loads(candidate_json)
    except json.JSONDecodeError as exc:
        return {"verdict": "PARSE_ERROR", "codes": [], "reason": f"Invalid JSON: {exc}"}

    if not isinstance(parsed, dict):
        return {"verdict": "PARSE_ERROR", "codes": [], "reason": "Top-level JSON is not an object."}

    verdict = str(parsed.get("verdict", "")).strip().upper()
    raw_codes = parsed.get("codes", [])
    if isinstance(raw_codes, str):
        codes = [raw_codes.strip().upper()] if raw_codes.strip() else []
    elif isinstance(raw_codes, list):
        codes = [str(c).strip().upper() for c in raw_codes if str(c).strip()]
    else:
        codes = []

    return {
        "verdict": verdict or "PARSE_ERROR",
        "codes": codes,
        "reason": str(parsed.get("reason", "")).strip(),
    }


def query_openai_compatible(
    config: ReviewerEndpointConfig,
    messages: Sequence[Mapping[str, str]],
) -> str:
    """Send a chat-completions request using stdlib `urllib.request`."""
    endpoint = config.base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    payload = {
        "model": config.model,
        "messages": list(messages),
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    req = url_request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with url_request.urlopen(req, timeout=config.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except (url_error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Reviewer endpoint request failed ({endpoint}): {exc}") from exc

    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"Unexpected chat-completions response shape from {endpoint}.")
    message = choices[0].get("message") or {}
    return str(message.get("content", ""))


def _select_cases(case_ids: Sequence[str] | None) -> tuple[BenchmarkCase, ...]:
    if not case_ids:
        return BENCHMARK_CASES
    wanted = {c.upper() for c in case_ids}
    selected = tuple(c for c in BENCHMARK_CASES if c.case_id.upper() in wanted)
    if not selected:
        raise ValueError(f"No benchmark cases matched: {list(case_ids)}")
    return selected


def run_reviewer_arm(
    config: ReviewerEndpointConfig,
    *,
    assisted: bool,
    case_ids: Sequence[str] | None = None,
    min_code_match_rate: float = 0.90,
    query_fn: Callable[[ReviewerEndpointConfig, Sequence[Mapping[str, str]]], str] | None = None,
) -> tuple[CheckReport, dict[str, dict[str, Any]]]:
    """Run all selected paired red/green arms in either `bare` or `assisted` mode and grade."""
    t0 = time.perf_counter()
    selected = _select_cases(case_ids)
    predictions: dict[str, dict[str, Any]] = {}
    requester = query_fn or query_openai_compatible

    for case in selected:
        for arm_name, runner in (("red", case.run_red), ("green", case.run_green)):
            key = f"{case.case_id}:{arm_name}"
            snippet = BLIND_REVIEW_SNIPPETS[key]
            verifier_rep = runner() if assisted else None
            messages = build_review_messages(
                snippet,
                category=case.category,
                verifier_report=verifier_rep,
            )
            raw_reply = requester(config, messages)
            predictions[key] = parse_reviewer_response(raw_reply)

    graded = grade_reviewer_predictions(
        predictions,
        case_ids=case_ids,
        min_code_match_rate=min_code_match_rate,
    )
    arm_label = "assisted" if assisted else "bare"
    metrics = dict(graded.metrics)
    metrics["mode"] = arm_label
    metrics["model"] = config.model
    report = CheckReport(
        name=f"reviewer.{arm_label}",
        status=graded.status,
        metrics=metrics,
        findings=graded.findings,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
    )
    return report, predictions


def evaluate_reviewer(
    config: ReviewerEndpointConfig,
    *,
    mode: str = "compare",
    case_ids: Sequence[str] | None = None,
    min_code_match_rate: float = 0.90,
    query_fn: Callable[[ReviewerEndpointConfig, Sequence[Mapping[str, str]]], str] | None = None,
) -> tuple[SuiteReport, dict[str, dict[str, dict[str, Any]]]]:
    """Evaluate a reviewer in `bare`, `assisted`, or `compare` (bare vs. assisted) mode."""
    t0 = time.perf_counter()
    if mode not in {"bare", "assisted", "compare"}:
        raise ValueError(f"Unsupported mode: {mode!r}")

    reports: list[CheckReport] = []
    all_predictions: dict[str, dict[str, dict[str, Any]]] = {}

    if mode in {"bare", "compare"}:
        bare_rep, bare_preds = run_reviewer_arm(
            config,
            assisted=False,
            case_ids=case_ids,
            min_code_match_rate=min_code_match_rate,
            query_fn=query_fn,
        )
        reports.append(bare_rep)
        all_predictions["bare"] = bare_preds

    if mode in {"assisted", "compare"}:
        asst_rep, asst_preds = run_reviewer_arm(
            config,
            assisted=True,
            case_ids=case_ids,
            min_code_match_rate=min_code_match_rate,
            query_fn=query_fn,
        )
        reports.append(asst_rep)
        all_predictions["assisted"] = asst_preds

    summary: dict[str, Any] = {
        "model": config.model,
        "mode": mode,
        "total_duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if mode == "compare":
        bare_m, asst_m = reports[0].metrics, reports[1].metrics
        summary["bare_red_catch_rate"] = bare_m["red_catch_rate"]
        summary["bare_fp_rate"] = bare_m["green_false_positive_rate"]
        summary["bare_graduated"] = bare_m["graduated"]
        summary["assisted_red_catch_rate"] = asst_m["red_catch_rate"]
        summary["assisted_fp_rate"] = asst_m["green_false_positive_rate"]
        summary["assisted_graduated"] = asst_m["graduated"]
        summary["red_catch_lift"] = round(
            float(asst_m["red_catch_rate"]) - float(bare_m["red_catch_rate"]), 4
        )
    else:
        m = reports[0].metrics
        summary["red_catch_rate"] = m["red_catch_rate"]
        summary["code_match_rate"] = m["code_match_rate"]
        summary["green_false_positive_rate"] = m["green_false_positive_rate"]
        summary["graduated"] = m["graduated"]

    suite = SuiteReport(
        suite="reviewer-evaluation",
        reports=reports,
        summary=summary,
    )
    return suite, all_predictions
