"""Fast CPU ground-truth toy-task learning harnesses (causal shift, associative recall, sparse MoE).

Every training loop, optimizer change, or architecture refactor should prove it beats
random chance on a known-truth synthetic task in under a second on CPU before burning
hours of GPU compute.
"""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

from computed_intelligence.types import CheckReport, CheckStatus, Finding


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for toy_task harnesses (`pip install computed-intelligence[torch]`).") from exc
    return torch


def _default_causal_shift_trainer(vocab_size: int, seed: int) -> Callable[[Any, Any], tuple[float, float]]:
    """Reference tiny causal sequence model (PyTorch CPU) for y_t = (x_t + 1) mod V."""
    torch = _require_torch()
    torch.manual_seed(seed)
    emb = torch.nn.Embedding(vocab_size, 32)
    head = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, vocab_size))
    params = list(emb.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=3e-2)

    def step(x: Any, y: Any) -> tuple[float, float]:
        opt.zero_grad(set_to_none=True)
        logits = head(emb(x))
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        loss.backward()
        opt.step()
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
        return float(loss.item()), acc

    return step


def run_causal_shift_toy(
    trainer_factory: Callable[[int, int], Callable[[Any, Any], tuple[float, float]]] | None = None,
    *,
    vocab_size: int = 16,
    seq_len: int = 12,
    batch_size: int = 32,
    steps: int = 80,
    seed: int = 0,
    min_accuracy: float = 0.90,
) -> CheckReport:
    """Verify a training loop learns the deterministic causal shift y_t = (x_t + 1) mod V."""
    torch = _require_torch()
    t0 = time.perf_counter()
    factory = trainer_factory or _default_causal_shift_trainer
    step_fn = factory(vocab_size, seed)

    gen = torch.Generator().manual_seed(seed + 101)
    first_loss: float | None = None
    last_loss = 0.0
    last_acc = 0.0
    findings: list[Finding] = []

    for s in range(steps):
        x = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen)
        y = (x + 1) % vocab_size
        loss, acc = step_fn(x, y)
        if first_loss is None:
            first_loss = loss
        last_loss, last_acc = loss, acc
        if not (loss == loss) or loss == float("inf"):
            findings.append(
                Finding(
                    code="TOY_NON_FINITE_LOSS",
                    severity="P0",
                    message=f"Causal shift toy task hit non-finite loss at step {s}.",
                )
            )
            break

    chance = 1.0 / vocab_size
    if not findings and last_acc < min_accuracy:
        findings.append(
            Finding(
                code="TOY_TASK_FAILED_TO_LEARN",
                severity="P0",
                message=(
                    f"Causal shift accuracy {last_acc:.3f} < {min_accuracy:.3f} after {steps} steps "
                    f"(chance={chance:.3f}, loss {first_loss:.3f} -> {last_loss:.3f})."
                ),
                evidence={
                    "initial_loss": round(first_loss or 0.0, 4),
                    "final_loss": round(last_loss, 4),
                    "final_accuracy": round(last_acc, 4),
                },
            )
        )
    if not findings and first_loss is not None and last_loss >= first_loss * 0.8:
        findings.append(
            Finding(
                code="TOY_LOSS_DID_NOT_DECREASE",
                severity="P0",
                message=f"Loss barely moved: {first_loss:.4f} -> {last_loss:.4f}.",
            )
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="toy_task.causal_shift",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "steps": steps,
            "initial_loss": round(first_loss or 0.0, 4),
            "final_loss": round(last_loss, 4),
            "final_accuracy": round(last_acc, 4),
            "chance_accuracy": round(chance, 4),
        },
        findings=findings,
        duration_ms=duration_ms,
    )


def _default_associative_recall_trainer(vocab_size: int, num_pairs: int, seed: int) -> Callable[[Any, Any], tuple[float, float]]:
    """Reference tiny single-head attention model for in-context key->value recall."""
    torch = _require_torch()
    torch.manual_seed(seed)
    d = 32
    emb = torch.nn.Embedding(vocab_size, d)
    wq = torch.nn.Linear(d, d, bias=False)
    wk = torch.nn.Linear(d, d, bias=False)
    wv = torch.nn.Linear(d, d, bias=False)
    out = torch.nn.Linear(d, vocab_size)
    params = list(emb.parameters()) + list(wq.parameters()) + list(wk.parameters()) + list(wv.parameters()) + list(out.parameters())
    opt = torch.optim.AdamW(params, lr=2e-2)

    def step(seq: Any, target: Any) -> tuple[float, float]:
        # seq layout: [k0, v0, k1, v1, ..., query_key]
        opt.zero_grad(set_to_none=True)
        h = emb(seq)  # (B, 2*P + 1, D)
        keys = h[:, 0 : 2 * num_pairs : 2, :]  # (B, P, D)
        vals = h[:, 1 : 2 * num_pairs : 2, :]  # (B, P, D)
        q = wq(h[:, -1:, :])  # (B, 1, D)
        k = wk(keys)  # (B, P, D)
        v = wv(vals)  # (B, P, D)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (d ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(weights, v).squeeze(1)
        logits = out(ctx)
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()
        opt.step()
        acc = float((logits.argmax(dim=-1) == target).float().mean().item())
        return float(loss.item()), acc

    return step


def run_associative_recall_toy(
    trainer_factory: Callable[[int, int, int], Callable[[Any, Any], tuple[float, float]]] | None = None,
    *,
    vocab_size: int = 16,
    num_pairs: int = 4,
    batch_size: int = 64,
    steps: int = 120,
    seed: int = 0,
    min_accuracy: float = 0.85,
) -> CheckReport:
    """Verify an attention/sequence loop learns exact in-context key->value associative recall."""
    torch = _require_torch()
    t0 = time.perf_counter()
    factory = trainer_factory or _default_associative_recall_trainer
    step_fn = factory(vocab_size, num_pairs, seed)

    gen = torch.Generator().manual_seed(seed + 202)
    first_loss: float | None = None
    last_loss = 0.0
    last_acc = 0.0
    findings: list[Finding] = []

    for s in range(steps):
        # Distinct keys per row so lookup is unambiguous.
        keys = torch.stack([torch.randperm(vocab_size, generator=gen)[:num_pairs] for _ in range(batch_size)])
        vals = torch.randint(0, vocab_size, (batch_size, num_pairs), generator=gen)
        q_idx = torch.randint(0, num_pairs, (batch_size,), generator=gen)
        rows = torch.arange(batch_size)
        q_key = keys[rows, q_idx].unsqueeze(1)
        target = vals[rows, q_idx]
        interleaved = torch.stack([keys, vals], dim=-1).reshape(batch_size, 2 * num_pairs)
        seq = torch.cat([interleaved, q_key], dim=1)

        loss, acc = step_fn(seq, target)
        if first_loss is None:
            first_loss = loss
        last_loss, last_acc = loss, acc
        if not (loss == loss) or loss == float("inf"):
            findings.append(
                Finding(
                    code="TOY_NON_FINITE_LOSS",
                    severity="P0",
                    message=f"Associative recall toy task hit non-finite loss at step {s}.",
                )
            )
            break

    if not findings and last_acc < min_accuracy:
        findings.append(
            Finding(
                code="TOY_RECALL_FAILED",
                severity="P0",
                message=(
                    f"Associative recall accuracy {last_acc:.3f} < {min_accuracy:.3f} after {steps} steps "
                    f"(loss {first_loss:.3f} -> {last_loss:.3f})."
                ),
                evidence={"final_accuracy": round(last_acc, 4), "final_loss": round(last_loss, 4)},
            )
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="toy_task.associative_recall",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "steps": steps,
            "initial_loss": round(first_loss or 0.0, 4),
            "final_loss": round(last_loss, 4),
            "final_accuracy": round(last_acc, 4),
        },
        findings=findings,
        duration_ms=duration_ms,
    )


def _default_sparse_moe_trainer(
    in_dim: int,
    num_classes: int,
    num_experts: int,
    seed: int,
) -> Callable[[Any, Any], tuple[float, float, list[int]]]:
    """Reference top-1 sparse MoE with load-balancing auxiliary loss."""
    torch = _require_torch()
    torch.manual_seed(seed)
    router = torch.nn.Linear(in_dim, num_experts)
    experts = torch.nn.ModuleList(
        [torch.nn.Sequential(torch.nn.Linear(in_dim, 16), torch.nn.GELU(), torch.nn.Linear(16, num_classes)) for _ in range(num_experts)]
    )
    params = list(router.parameters()) + [p for e in experts for p in e.parameters()]
    opt = torch.optim.AdamW(params, lr=2e-2)

    def step(x: Any, y: Any) -> tuple[float, float, list[int]]:
        opt.zero_grad(set_to_none=True)
        gate_logits = router(x)
        probs = torch.softmax(gate_logits, dim=-1)
        top_w, top_idx = probs.max(dim=-1)
        logits = torch.zeros(x.shape[0], num_classes, dtype=x.dtype)
        counts: list[int] = []
        for e_id, expert in enumerate(experts):
            mask = top_idx == e_id
            cnt = int(mask.sum().item())
            counts.append(cnt)
            if cnt > 0:
                logits[mask] = expert(x[mask]) * top_w[mask].unsqueeze(-1)
        # Switch-style load balance auxiliary loss so all experts participate.
        f = torch.tensor([c / x.shape[0] for c in counts], dtype=x.dtype)
        p_mean = probs.mean(dim=0)
        aux_loss = num_experts * torch.sum(f * p_mean)
        task_loss = torch.nn.functional.cross_entropy(logits, y)
        loss = task_loss + 0.1 * aux_loss
        loss.backward()
        opt.step()
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
        return float(task_loss.item()), acc, counts

    return step


def run_sparse_moe_toy(
    trainer_factory: Callable[[int, int, int, int], Callable[[Any, Any], tuple[float, float, list[int]]]] | None = None,
    *,
    in_dim: int = 8,
    num_classes: int = 4,
    num_experts: int = 4,
    batch_size: int = 64,
    steps: int = 100,
    seed: int = 0,
    min_accuracy: float = 0.85,
    min_active_experts: int = 3,
) -> CheckReport:
    """Verify a sparse MoE loop learns clustered inputs AND avoids router/expert collapse."""
    torch = _require_torch()
    t0 = time.perf_counter()
    factory = trainer_factory or _default_sparse_moe_trainer
    step_fn = factory(in_dim, num_classes, num_experts, seed)

    gen = torch.Generator().manual_seed(seed + 303)
    # Four well-separated class centroids in R^{in_dim}.
    centers = torch.randn(num_classes, in_dim, generator=gen) * 2.5
    first_loss: float | None = None
    last_loss = 0.0
    last_acc = 0.0
    last_counts = [0] * num_experts
    findings: list[Finding] = []

    for s in range(steps):
        y = torch.randint(0, num_classes, (batch_size,), generator=gen)
        x = centers[y] + 0.35 * torch.randn(batch_size, in_dim, generator=gen)
        loss, acc, counts = step_fn(x, y)
        if first_loss is None:
            first_loss = loss
        last_loss, last_acc, last_counts = loss, acc, list(counts)
        if not (loss == loss) or loss == float("inf"):
            findings.append(
                Finding(
                    code="TOY_NON_FINITE_LOSS",
                    severity="P0",
                    message=f"Sparse MoE toy task hit non-finite loss at step {s}.",
                )
            )
            break

    active_experts = sum(1 for c in last_counts if c > 0)
    if not findings and last_acc < min_accuracy:
        findings.append(
            Finding(
                code="TOY_MOE_FAILED_TO_LEARN",
                severity="P0",
                message=f"Sparse MoE accuracy {last_acc:.3f} < {min_accuracy:.3f} after {steps} steps.",
                evidence={"final_accuracy": round(last_acc, 4), "expert_counts": last_counts},
            )
        )
    if not findings and active_experts < min_active_experts:
        findings.append(
            Finding(
                code="MOE_ROUTER_COLLAPSE",
                severity="P0",
                message=(
                    f"Only {active_experts}/{num_experts} experts received tokens on final batch "
                    f"(counts={last_counts}, need >= {min_active_experts})."
                ),
                evidence={"active_experts": active_experts, "expert_counts": last_counts},
            )
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="toy_task.sparse_moe",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics={
            "steps": steps,
            "initial_loss": round(first_loss or 0.0, 4),
            "final_loss": round(last_loss, 4),
            "final_accuracy": round(last_acc, 4),
            "active_experts": active_experts,
            "expert_counts": last_counts,
        },
        findings=findings,
        duration_ms=duration_ms,
    )
