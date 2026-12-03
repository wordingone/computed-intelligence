"""Gradient flow, bypassed-module, in-place mutation, and low-precision master-weight verifiers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import time
from typing import Any

from computed_intelligence.types import CheckReport, CheckStatus, Finding


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for grad_flow checks (`pip install computed-intelligence[torch]`).") from exc
    return torch


def check_gradient_coverage(
    model: Any,
    loss_fn: Callable[[Any], Any],
    *,
    allow_unused: Iterable[str] = (),
    min_grad_norm: float = 0.0,
) -> CheckReport:
    """Verify every trainable parameter and leaf submodule participates in forward and backward.

    Catches:
    - Bypassed/dead submodules (registered leaf modules with trainable weights never called in forward).
    - Missing gradients (`param.grad is None`) or exact-zero gradients.
    - Non-finite gradients (`NaN` / `Inf`).
    - Autograd in-place mutation / version-counter failures during backward.
    """
    torch = _require_torch()
    t0 = time.perf_counter()
    allow = set(allow_unused)
    findings: list[Finding] = []

    leaf_modules: dict[str, Any] = {}
    called_modules: set[str] = set()
    handles = []

    for mod_name, mod in model.named_modules():
        if not mod_name:
            continue
        has_children = any(True for _ in mod.children())
        has_trainable = any(p.requires_grad for p in mod.parameters(recurse=False))
        if not has_children and has_trainable:
            leaf_modules[mod_name] = mod

            def _make_hook(name: str) -> Callable[..., None]:
                def _hook(_m: Any, _inp: Any, _out: Any) -> None:
                    called_modules.add(name)

                return _hook

            handles.append(mod.register_forward_hook(_make_hook(mod_name)))

    model.zero_grad(set_to_none=True)
    loss_val: float | None = None
    try:
        loss = loss_fn(model)
        if not isinstance(loss, torch.Tensor):
            raise TypeError(f"loss_fn must return a torch.Tensor, got {type(loss).__name__}")
        loss_val = float(loss.detach().float().item())
        if not torch.isfinite(loss.detach()).all():
            findings.append(
                Finding(
                    code="NON_FINITE_LOSS",
                    severity="P0",
                    message=f"Forward loss is non-finite ({loss_val}).",
                    evidence={"loss": loss_val},
                )
            )
        loss.backward()
    except RuntimeError as exc:
        msg = str(exc)
        low = msg.lower()
        code = "INPLACE_MUTATION_ERROR" if ("inplace" in low or "version" in low) else "BACKWARD_RUNTIME_ERROR"
        findings.append(
            Finding(
                code=code,
                severity="P0",
                message=f"Backward pass failed: {msg}",
            )
        )
        duration_ms = (time.perf_counter() - t0) * 1000.0
        return CheckReport(
            name="grad_flow.coverage",
            status=CheckStatus.FAIL,
            metrics={"loss": loss_val, "trainable_params": sum(1 for p in model.parameters() if p.requires_grad)},
            findings=findings,
            duration_ms=duration_ms,
        )
    finally:
        for h in handles:
            h.remove()

    # Check bypassed leaf modules.
    bypassed = sorted(name for name in leaf_modules if name not in called_modules and name not in allow)
    for mod_name in bypassed:
        findings.append(
            Finding(
                code="BYPASSED_MODULE",
                severity="P0",
                message=f"Trainable leaf module `{mod_name}` was never invoked during forward.",
                location=mod_name,
            )
        )

    trainable = 0
    with_nonzero_grad = 0
    missing_grad: list[str] = []
    zero_grad: list[str] = []
    nonfinite_grad: list[str] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        trainable += 1
        if name in allow or any(name.startswith(f"{a}.") for a in allow):
            with_nonzero_grad += 1
            continue
        if param.grad is None:
            missing_grad.append(name)
            findings.append(
                Finding(
                    code="MISSING_GRADIENT",
                    severity="P0",
                    message=f"Trainable parameter `{name}` received grad=None.",
                    location=name,
                )
            )
            continue
        g = param.grad.detach().float()
        if not torch.isfinite(g).all():
            nonfinite_grad.append(name)
            findings.append(
                Finding(
                    code="NON_FINITE_GRADIENT",
                    severity="P0",
                    message=f"Trainable parameter `{name}` received non-finite gradients.",
                    location=name,
                )
            )
            continue
        gnorm = float(g.norm().item())
        if gnorm <= min_grad_norm:
            zero_grad.append(name)
            findings.append(
                Finding(
                    code="ZERO_GRADIENT",
                    severity="P0",
                    message=f"Trainable parameter `{name}` has grad norm {gnorm:.3e} <= {min_grad_norm:.3e}.",
                    location=name,
                    evidence={"grad_norm": gnorm, "threshold": min_grad_norm},
                )
            )
        else:
            with_nonzero_grad += 1

    duration_ms = (time.perf_counter() - t0) * 1000.0
    status = CheckStatus.PASS if not findings else CheckStatus.FAIL
    return CheckReport(
        name="grad_flow.coverage",
        status=status,
        metrics={
            "loss": round(loss_val, 6) if loss_val is not None else None,
            "trainable_params": trainable,
            "params_with_nonzero_grad": with_nonzero_grad,
            "bypassed_modules": len(bypassed),
            "missing_grad_params": len(missing_grad),
            "zero_grad_params": len(zero_grad),
            "nonfinite_grad_params": len(nonfinite_grad),
        },
        findings=findings,
        duration_ms=duration_ms,
    )


def check_precision_master_weights(
    model: Any,
    step_fn: Callable[[Any], None],
    *,
    min_changed_fraction: float = 0.5,
    min_delta: float = 0.0,
) -> CheckReport:
    """Detect weight stagnation caused by low-precision (pure BF16/FP16) updates without FP32 masters.

    Snapshots all trainable parameters, executes `step_fn(model)` (which should run
    forward, backward, and optimizer.step()), and measures what fraction of elements
    with non-zero gradients actually changed value.
    """
    torch = _require_torch()
    t0 = time.perf_counter()
    findings: list[Finding] = []

    before: dict[str, tuple[Any, str]] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            before[name] = (param.detach().clone(), str(param.dtype))

    step_fn(model)

    total_grad_elems = 0
    total_changed_elems = 0
    low_precision_frozen: list[str] = []
    frozen_params: list[str] = []

    for name, param in model.named_parameters():
        if name not in before:
            continue
        prev, dtype_str = before[name]
        after = param.detach()
        delta = (after.float() - prev.float()).abs()
        if param.grad is not None:
            grad_mask = param.grad.detach().float().abs() > 0.0
        else:
            grad_mask = torch.ones_like(delta, dtype=torch.bool)
        grad_elems = int(grad_mask.sum().item())
        if grad_elems == 0:
            continue
        changed_elems = int(((delta > min_delta) & grad_mask).sum().item())
        total_grad_elems += grad_elems
        total_changed_elems += changed_elems
        frac = changed_elems / grad_elems
        is_low_prec = param.dtype in (torch.bfloat16, torch.float16)
        if frac < min_changed_fraction:
            frozen_params.append(name)
            code = "LOW_PRECISION_WEIGHT_FREEZE" if is_low_prec else "STAGNANT_WEIGHT_UPDATE"
            if is_low_prec:
                low_precision_frozen.append(name)
            findings.append(
                Finding(
                    code=code,
                    severity="P0",
                    message=(
                        f"Parameter `{name}` ({dtype_str}) only updated {changed_elems}/{grad_elems} "
                        f"({frac:.1%}) elements with non-zero gradient (threshold {min_changed_fraction:.1%})."
                    ),
                    location=name,
                    evidence={
                        "dtype": dtype_str,
                        "changed_elements": changed_elems,
                        "nonzero_grad_elements": grad_elems,
                        "changed_fraction": round(frac, 4),
                    },
                )
            )

    overall_frac = (total_changed_elems / total_grad_elems) if total_grad_elems else 0.0
    if total_grad_elems == 0:
        findings.append(
            Finding(
                code="NO_GRADIENT_ELEMENTS",
                severity="P0",
                message="No trainable parameter elements had non-zero gradients during step_fn.",
            )
        )

    duration_ms = (time.perf_counter() - t0) * 1000.0
    status = CheckStatus.PASS if not findings else CheckStatus.FAIL
    return CheckReport(
        name="grad_flow.master_weights",
        status=status,
        metrics={
            "nonzero_grad_elements": total_grad_elems,
            "changed_elements": total_changed_elems,
            "changed_fraction": round(overall_frac, 4),
            "low_precision_frozen_params": len(low_precision_frozen),
            "frozen_params": len(frozen_params),
        },
        findings=findings,
        duration_ms=duration_ms,
    )


def check_grad_flow(
    model: Any,
    loss_fn: Callable[[Any], Any],
    *,
    step_fn: Callable[[Any], None] | None = None,
    allow_unused: Iterable[str] = (),
    min_grad_norm: float = 0.0,
    min_changed_fraction: float = 0.5,
) -> CheckReport:
    """Combined gradient coverage + optional optimizer master-weight check."""
    t0 = time.perf_counter()
    cov = check_gradient_coverage(model, loss_fn, allow_unused=allow_unused, min_grad_norm=min_grad_norm)
    findings = list(cov.findings)
    metrics = dict(cov.metrics)
    if step_fn is not None and cov.passed:
        mw = check_precision_master_weights(model, step_fn, min_changed_fraction=min_changed_fraction)
        findings.extend(mw.findings)
        metrics.update({f"step_{k}": v for k, v in mw.metrics.items()})
    duration_ms = (time.perf_counter() - t0) * 1000.0
    return CheckReport(
        name="grad_flow",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics=metrics,
        findings=findings,
        duration_ms=duration_ms,
    )
