"""Causal LM / SFT loss-shift alignment and `ignore_index` masking verifiers."""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

import torch
import torch.nn.functional as F

from computed_intelligence.types import CheckReport, CheckStatus, Finding

_INTEGER_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _err_report(
    name: str, code: str, message: str, location: str, metrics: dict[str, Any], t0: float
) -> CheckReport:
    return CheckReport(
        name=name,
        status=CheckStatus.FAIL,
        metrics=metrics,
        findings=[Finding(code=code, severity="P0", message=message, location=location)],
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def _validate_inputs(
    name: str,
    logits: torch.Tensor,
    labels: torch.Tensor,
    t0: float,
) -> CheckReport | None:
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or not logits.is_floating_point():
        got = (tuple(logits.shape), logits.dtype) if isinstance(logits, torch.Tensor) else type(logits).__name__
        return _err_report(
            name,
            "INVALID_LOSS_INPUT",
            f"Expected 3D floating logits (batch, seq_len, vocab), got {got}.",
            "logits",
            {},
            t0,
        )
    batch, seq_len, vocab = (int(d) for d in logits.shape)
    if batch < 1 or seq_len < 2 or vocab < 2:
        return _err_report(
            name,
            "INVALID_LOSS_INPUT",
            f"Expected batch >= 1, seq_len >= 2, vocab >= 2; got {(batch, seq_len, vocab)}.",
            "logits",
            {"shape": [batch, seq_len, vocab]},
            t0,
        )
    if not isinstance(labels, torch.Tensor) or labels.ndim != 2 or labels.dtype not in _INTEGER_DTYPES:
        got = (tuple(labels.shape), labels.dtype) if isinstance(labels, torch.Tensor) else type(labels).__name__
        return _err_report(
            name,
            "INVALID_LOSS_INPUT",
            f"Expected 2D integer labels (batch, seq_len), got {got}.",
            "labels",
            {},
            t0,
        )
    if tuple(labels.shape) != (batch, seq_len):
        return _err_report(
            name,
            "INVALID_LOSS_INPUT",
            f"Shape mismatch: logits prefix {(batch, seq_len)} != labels {tuple(labels.shape)}.",
            "labels",
            {"logits_prefix": [batch, seq_len], "labels_shape": list(labels.shape)},
            t0,
        )
    if not torch.isfinite(logits).all():
        return _err_report(
            name,
            "LOSS_NONFINITE",
            "Input logits contain NaN or Inf.",
            "logits",
            {"shape": [batch, seq_len, vocab]},
            t0,
        )
    return None


def _as_scalar(name: str, out: Any, location: str, t0: float) -> tuple[torch.Tensor | None, CheckReport | None]:
    if not isinstance(out, torch.Tensor) or out.numel() != 1 or not out.is_floating_point():
        got = (tuple(out.shape), out.dtype) if isinstance(out, torch.Tensor) else type(out).__name__
        return None, _err_report(
            name,
            "INVALID_LOSS_OUTPUT",
            f"Expected scalar floating loss tensor, got {got}.",
            location,
            {},
            t0,
        )
    scalar = out.reshape(())
    if not torch.isfinite(scalar).item():
        return None, _err_report(
            name,
            "LOSS_NONFINITE",
            f"Loss evaluation returned non-finite value {scalar.item()} at {location}.",
            location,
            {},
            t0,
        )
    return scalar, None


def check_loss_shift_parity(
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> CheckReport:
    """Verify causal LM loss shifts `logits[:, :-1]` against `labels[:, 1:]` without off-by-one target leakage."""
    t0 = time.perf_counter()
    invalid = _validate_inputs("loss.shift_parity", logits, labels, t0)
    if invalid is not None:
        return invalid

    _, _, vocab = (int(d) for d in logits.shape)
    shifted_targets = labels[:, 1:].long()
    if not (shifted_targets != ignore_index).any():
        return _err_report(
            "loss.shift_parity",
            "INVALID_LOSS_INPUT",
            "Expected at least one non-ignored shifted target token in `labels[:, 1:]`.",
            "labels[:, 1:]",
            {"ignore_index": ignore_index},
            t0,
        )

    with torch.no_grad():
        base_raw = loss_fn(logits, labels)
    base_loss, err = _as_scalar("loss.shift_parity", base_raw, "loss_fn(logits, labels)", t0)
    if err is not None:
        return err
    assert base_loss is not None
    base_val = float(base_loss.item())

    shifted_ref = float(
        F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab).float(),
            shifted_targets.reshape(-1),
            ignore_index=ignore_index,
        ).item()
    )
    unshifted_targets = labels.long()
    if (unshifted_targets != ignore_index).any():
        unshifted_ref = float(
            F.cross_entropy(
                logits.reshape(-1, vocab).float(),
                unshifted_targets.reshape(-1),
                ignore_index=ignore_index,
            ).item()
        )
    else:
        unshifted_ref = shifted_ref

    pert_last_logits = logits.clone()
    pert_last_logits[:, -1, :] = pert_last_logits[:, -1, :] * -1.0 + 3.0
    pert_first_labels = labels.clone()
    first = pert_first_labels[:, 0]
    replacement_tok = torch.where(first == ignore_index, torch.zeros_like(first), (first + 1) % vocab)
    pert_first_labels[:, 0] = replacement_tok

    with torch.no_grad():
        last_logit_out, err = _as_scalar(
            "loss.shift_parity", loss_fn(pert_last_logits, labels), "loss_fn(pert_last_logits, labels)", t0
        )
        if err is not None:
            return err
        first_label_out, err = _as_scalar(
            "loss.shift_parity", loss_fn(logits, pert_first_labels), "loss_fn(logits, pert_first_labels)", t0
        )
        if err is not None:
            return err

    assert last_logit_out is not None and first_label_out is not None
    last_logit_delta = abs(float(last_logit_out.item()) - base_val)
    first_label_delta = abs(float(first_label_out.item()) - base_val)
    shifted_diff = abs(base_val - shifted_ref)
    unshifted_diff = abs(base_val - unshifted_ref)
    tol = atol + rtol * max(abs(shifted_ref), 1.0)

    metrics = {
        "loss": round(base_val, 6),
        "shifted_ref": round(shifted_ref, 6),
        "unshifted_ref": round(unshifted_ref, 6),
        "shifted_diff": round(shifted_diff, 8),
        "unshifted_diff": round(unshifted_diff, 8),
        "last_logit_delta": round(last_logit_delta, 8),
        "first_label_delta": round(first_label_delta, 8),
    }
    findings: list[Finding] = []
    matches_unshifted = (
        abs(unshifted_ref - shifted_ref) > tol and unshifted_diff <= tol
    )
    if matches_unshifted or last_logit_delta > tol or first_label_delta > tol:
        findings.append(
            Finding(
                code="LOSS_UNSHIFTED_ALIGNMENT",
                severity="P0",
                message=(
                    f"Loss shows unshifted alignment/target leakage (loss={base_val:.6f}, "
                    f"shifted_ref={shifted_ref:.6f}, unshifted_ref={unshifted_ref:.6f}, "
                    f"last_logit_delta={last_logit_delta:.6g}, first_label_delta={first_label_delta:.6g})."
                ),
                location="loss_fn",
            )
        )
    elif shifted_diff > tol:
        findings.append(
            Finding(
                code="LOSS_SHIFT_MISMATCH",
                severity="P0",
                message=(
                    f"Loss {base_val:.6f} disagrees with shifted cross-entropy reference {shifted_ref:.6f} "
                    f"(diff={shifted_diff:.6g} > tol={tol:.6g})."
                ),
                location="loss_fn",
            )
        )

    return CheckReport(
        name="loss.shift_parity",
        status=CheckStatus.FAIL if findings else CheckStatus.PASS,
        metrics=metrics,
        findings=findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def check_ignore_index_invariance(
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    shifted: bool = True,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> CheckReport:
    """Verify ignored label positions produce zero gradient and zero loss sensitivity."""
    t0 = time.perf_counter()
    invalid = _validate_inputs("loss.ignore_index", logits, labels, t0)
    if invalid is not None:
        return invalid

    target_slice = labels[:, 1:] if shifted else labels
    masked = target_slice == ignore_index
    unmasked = ~masked
    if not masked.any() or not unmasked.any():
        return _err_report(
            "loss.ignore_index",
            "INVALID_LOSS_INPUT",
            f"Expected both masked ({ignore_index}) and unmasked targets in evaluated slice (shifted={shifted}).",
            "labels",
            {"shifted": shifted, "masked_count": int(masked.sum().item()), "unmasked_count": int(unmasked.sum().item())},
            t0,
        )

    logits_req = logits.detach().clone().requires_grad_(True)
    loss_raw = loss_fn(logits_req, labels)
    loss_scalar, err = _as_scalar("loss.ignore_index", loss_raw, "loss_fn(logits, labels)", t0)
    if err is not None:
        return err
    assert loss_scalar is not None
    if not loss_scalar.requires_grad:
        return _err_report(
            "loss.ignore_index",
            "DEAD_LOSS_SIGNAL",
            "Returned loss does not require gradients with respect to input logits.",
            "loss_fn",
            {"loss": float(loss_scalar.item())},
            t0,
        )
    loss_scalar.backward()
    grad = logits_req.grad
    if grad is None or not torch.isfinite(grad).all():
        return _err_report(
            "loss.ignore_index",
            "LOSS_NONFINITE",
            "Missing or non-finite gradients with respect to logits.",
            "logits.grad",
            {},
            t0,
        )

    grad_slice = grad[:, :-1, :] if shifted else grad
    max_masked_grad = float(grad_slice[masked].abs().max().item())
    max_unmasked_grad = float(grad_slice[unmasked].abs().max().item())
    base_val = float(loss_scalar.detach().item())

    pert_logits = logits.detach().clone()
    pert_slice = pert_logits[:, :-1, :] if shifted else pert_logits
    pert_slice[masked] = pert_slice[masked] * -1.0 + 5.0
    with torch.no_grad():
        pert_scalar, err = _as_scalar(
            "loss.ignore_index", loss_fn(pert_logits, labels), "loss_fn(pert_masked_logits, labels)", t0
        )
        if err is not None:
            return err
    assert pert_scalar is not None
    masked_loss_delta = abs(float(pert_scalar.item()) - base_val)
    tol = atol + rtol * max(abs(base_val), 1.0)

    metrics = {
        "loss": round(base_val, 6),
        "shifted": shifted,
        "masked_count": int(masked.sum().item()),
        "unmasked_count": int(unmasked.sum().item()),
        "max_masked_grad": round(max_masked_grad, 8),
        "max_unmasked_grad": round(max_unmasked_grad, 8),
        "masked_loss_delta": round(masked_loss_delta, 8),
    }
    findings: list[Finding] = []
    if max_masked_grad > atol:
        findings.append(
            Finding(
                code="MASKED_TOKEN_GRADIENT_LEAK",
                severity="P0",
                message=f"Ignored label positions received non-zero gradient ({max_masked_grad:.6g} > {atol:.6g}).",
                location="logits.grad",
            )
        )
    if max_unmasked_grad == 0.0:
        findings.append(
            Finding(
                code="DEAD_LOSS_SIGNAL",
                severity="P0",
                message="Unmasked target positions received zero gradient.",
                location="logits.grad",
            )
        )
    if masked_loss_delta > tol:
        findings.append(
            Finding(
                code="MASKED_TOKEN_LOSS_LEAK",
                severity="P0",
                message=(
                    f"Perturbing logits on ignored positions changed loss by {masked_loss_delta:.6g} "
                    f"(> tol={tol:.6g})."
                ),
                location="loss_fn",
            )
        )

    return CheckReport(
        name="loss.ignore_index",
        status=CheckStatus.FAIL if findings else CheckStatus.PASS,
        metrics=metrics,
        findings=findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
