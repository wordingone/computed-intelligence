"""General-purpose CPU-first Python file verifier dispatching deterministic ML & systems checks."""

from __future__ import annotations

import ast
import fnmatch
import importlib.util
import inspect
from pathlib import Path
import sys
import time
from typing import Any, Sequence
import uuid

import numpy as np

from computed_intelligence.types import CheckReport, CheckStatus, Finding, SuiteReport

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - optional runtime dependency
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

_DEFAULT_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "build",
        "dist",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        ".tox",
        ".eggs",
    }
)
_SIDE_EFFECT_MODULES = frozenset({"subprocess", "socket", "shutil", "argparse", "importlib"})
_SIDE_EFFECT_CALLS = frozenset(
    {
        "Popen",
        "run",
        "call",
        "check_call",
        "check_output",
        "kill",
        "unlink",
        "rmtree",
        "remove",
        "exit",
        "urlopen",
    }
)
_FP8_SOURCE_TOKENS = ("float8", "e4m3", "e5m2", "448")


def _module_is_pure_for_exec(tree: ast.AST) -> bool:
    """Reject modules with OS/process/CLI side effects before dynamic execution."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _SIDE_EFFECT_MODULES or top == "os":
                    return False
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in _SIDE_EFFECT_MODULES or mod == "os":
                return False
        elif isinstance(node, ast.Attribute) and node.attr in _SIDE_EFFECT_CALLS:
            return False
    return True


def _load_isolated_module(path: Path) -> Any:
    mod_name = f"_ci_audit_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not build module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(mod_name, None)
    return module


def _infer_linear_in_features(model: Any) -> int:
    if nn is not None:
        for mod in model.modules():
            if isinstance(mod, nn.Linear):
                return int(mod.in_features)
    return 16


def _add_finding(
    findings: list[Finding],
    seen_codes: set[str],
    finding: Finding,
) -> None:
    if finding.code not in seen_codes:
        seen_codes.add(finding.code)
        findings.append(finding)


def _audit_nn_modules(module: Any, findings: list[Finding], seen_codes: set[str]) -> int:
    if torch is None or nn is None:
        return 0
    from computed_intelligence.verifiers.grad_flow import check_gradient_coverage

    checked = 0
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ != module.__name__ or not issubclass(obj, nn.Module):
            continue
        try:
            sig = inspect.signature(obj.__init__)
            required = [
                p
                for idx, p in enumerate(sig.parameters.values())
                if idx > 0
                and p.default is inspect.Parameter.empty
                and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if required:
                continue
            model = obj()
        except Exception:
            continue
        if not any(p.requires_grad for p in model.parameters()):
            continue

        checked += 1
        width = _infer_linear_in_features(model)
        for shape in ((2, width), (2, 4, width)):
            x = torch.randn(*shape, dtype=torch.float32)
            try:
                _ = model(x)
            except Exception:
                continue
            rep = check_gradient_coverage(model, lambda m, inp=x: m(inp).sum())
            for f in rep.findings:
                _add_finding(
                    findings,
                    seen_codes,
                    Finding(
                        code=f.code,
                        severity=f.severity,
                        message=f"{name}: {f.message}",
                        location=f"{name}.{f.location}" if f.location else name,
                        evidence=f.evidence,
                    ),
                )
            break
    return checked


def _has_id_cache_in_source(source: str) -> bool:
    return "id(" in source and ("_CACHE" in source.upper() or "cache" in source.lower() or "dict" in source)


def _audit_fp8_and_cache(
    fn: Any,
    fn_name: str,
    src_lower: str,
    has_id_cache: bool,
    findings: list[Finding],
    seen_codes: set[str],
) -> int:
    if torch is None:
        return 0
    from computed_intelligence.verifiers.fp8_numerics import (
        check_fp8_mul_opmath,
        check_fp8_scale_stability,
        check_quant_cache_aliasing,
    )

    checked = 0
    if any(tok in src_lower for tok in _FP8_SOURCE_TOKENS):
        checked += 1
        scale_rep = check_fp8_scale_stability(fn)
        scale_codes = {f.code for f in scale_rep.findings}
        if "FP8_SCALE_OVERFLOW_NAN" in scale_codes:
            first = next(f for f in scale_rep.findings if f.code == "FP8_SCALE_OVERFLOW_NAN")
            _add_finding(
                findings,
                seen_codes,
                Finding(
                    code="FP8_SCALE_OVERFLOW",
                    severity="P0",
                    message=f"{fn_name}: {first.message}",
                    location=fn_name,
                    evidence=first.evidence,
                ),
            )
            return checked
        for f in scale_rep.findings:
            _add_finding(findings, seen_codes, f)

        opmath_rep = check_fp8_mul_opmath(fn)
        for f in opmath_rep.findings:
            if f.code == "FP16_SCALAR_DOWNCAST_OPMATH":
                _add_finding(
                    findings,
                    seen_codes,
                    Finding(
                        code="FP16_SCALAR_DOWNCAST_OPMATH",
                        severity="P0",
                        message=f"{fn_name}: {f.message}",
                        location=fn_name,
                        evidence=f.evidence,
                    ),
                )
    elif has_id_cache:
        checked += 1
        hits_alias = False
        hits_mutation = False
        try:
            ref_vals = []
            for i in range(64):
                w = torch.full((8, 8), float(i % 11 + 1), dtype=torch.float32)
                got = fn(w)
                expected = fn(w.clone())
                if isinstance(got, tuple):
                    got_t = got[0].detach().float()
                    exp_t = expected[0].detach().float()
                else:
                    got_t = got.detach().float()
                    exp_t = expected.detach().float()
                if got_t.shape != exp_t.shape or float((got_t - exp_t).abs().max()) > 1e-4:
                    hits_alias = True
                    break
                ref_vals.append(got_t)
                del w
            w_mut = torch.full((8, 8), 2.0, dtype=torch.float32)
            _ = fn(w_mut)
            with torch.no_grad():
                w_mut.mul_(3.0)
            got_after = fn(w_mut)
            exp_after = fn(w_mut.clone())
            ga = (got_after[0] if isinstance(got_after, tuple) else got_after).detach().float()
            ea = (exp_after[0] if isinstance(exp_after, tuple) else exp_after).detach().float()
            if ga.shape != ea.shape or float((ga - ea).abs().max()) > 1e-4:
                hits_mutation = True
        except Exception:
            pass
        if hits_alias or hits_mutation:
            cache_rep = check_quant_cache_aliasing(fn) if hits_alias and hits_mutation else None
            _add_finding(
                findings,
                seen_codes,
                Finding(
                    code="STALE_CACHE_KEY",
                    severity="P0",
                    message=f"{fn_name}: id()-keyed cache returned stale output across recycled object id or in-place tensor mutation.",
                    location=fn_name,
                    evidence={"alias_stale": hits_alias, "mutation_stale": hits_mutation, "subreport": bool(cache_rep)},
                ),
            )
    return checked


def _check_inplace_msg(msg: str) -> bool:
    low = msg.lower()
    return "in-place" in low or "inplace" in low or "version" in low or "modified" in low


def _audit_tensor_autograd_and_stride(
    fn: Any,
    fn_name: str,
    fn_src: str,
    findings: list[Finding],
    seen_codes: set[str],
) -> int:
    from computed_intelligence.verifiers.tensor_math import check_stride_parity

    checked = 0
    if torch is not None and "torch" in fn_src:
        for nonleaf in (False, True):
            leaf = torch.randn(2, 6, dtype=torch.float32, requires_grad=True)
            x_grad = (leaf * 1.0) if nonleaf else leaf
            try:
                out = fn(x_grad)
                if isinstance(out, torch.Tensor) and out.requires_grad:
                    checked += 1
                    out.sum().backward()
            except RuntimeError as exc:
                checked += 1
                if _check_inplace_msg(str(exc)):
                    _add_finding(
                        findings,
                        seen_codes,
                        Finding(
                            code="INPLACE_MUTATION_ERROR",
                            severity="P0",
                            message=f"{fn_name}: {exc}",
                            location=fn_name,
                        ),
                    )
                    break
            except Exception:
                pass

    if "optim" in fn_src:
        return checked

    if torch is not None:
        torch_probe = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        try:
            torch_ref = fn(torch_probe)
            is_seq = isinstance(torch_ref, (list, tuple)) and len(torch_ref) >= 2 and all(
                isinstance(v, (int, float)) for v in torch_ref
            )
            is_tensor = isinstance(torch_ref, torch.Tensor) and torch_ref.ndim >= 1
            if is_seq or is_tensor:
                checked += 1
                padded = torch.empty((torch_probe.shape[0] * 2, torch_probe.shape[1]), dtype=torch_probe.dtype)
                padded[0::2] = torch_probe
                padded[1::2] = -999.0
                noncontig_views = [torch_probe.t().contiguous().t(), padded[::2]]
                ref_arr = np.asarray(torch_ref.detach().cpu().float().numpy() if isinstance(torch_ref, torch.Tensor) else torch_ref, dtype=np.float64)
                for view in noncontig_views:
                    got = fn(view)
                    got_arr = np.asarray(got.detach().cpu().float().numpy() if isinstance(got, torch.Tensor) else got, dtype=np.float64)
                    if got_arr.shape != ref_arr.shape or not np.allclose(got_arr, ref_arr, atol=1e-5, rtol=1e-4):
                        max_err = float(np.max(np.abs(got_arr - ref_arr))) if got_arr.shape == ref_arr.shape else -1.0
                        _add_finding(
                            findings,
                            seen_codes,
                            Finding(
                                code="STRIDE_VALUE_MISMATCH",
                                severity="P0",
                                message=f"{fn_name}: non-contiguous torch tensor view diverged from contiguous reference (max_abs_err={max_err:.3e}).",
                                location=fn_name,
                                evidence={"view_stride": list(view.stride()), "max_abs_err": max_err},
                            ),
                        )
                        return checked
        except Exception:
            pass

    np_probe = np.arange(24, dtype=np.float64).reshape(4, 6)
    try:
        ref_out = fn(np_probe)
        is_seq = isinstance(ref_out, (list, tuple)) and len(ref_out) >= 2 and all(
            isinstance(v, (int, float)) for v in ref_out
        )
        is_arr = isinstance(ref_out, np.ndarray) and ref_out.ndim >= 1
        if is_arr or is_seq:
            checked += 1
            rep = check_stride_parity(fn, lambda x, f=fn: f(x), (np_probe,))
            for f in rep.findings:
                if f.code == "STRIDE_VALUE_MISMATCH":
                    _add_finding(
                        findings,
                        seen_codes,
                        Finding(
                            code="STRIDE_VALUE_MISMATCH",
                            severity="P0",
                            message=f"{fn_name}: {f.message}",
                            location=fn_name,
                            evidence=f.evidence,
                        ),
                    )
    except Exception:
        pass
    return checked


def _probe_lowprec_module_trainer(fn: Any, fn_name: str, findings: list[Finding], seen_codes: set[str]) -> int:
    if torch is None or nn is None:
        return 0
    from computed_intelligence.verifiers.grad_flow import check_precision_master_weights

    ret_mod = None
    in_w = 16
    for w in (16, 8, 4, 32):
        try:
            res = fn(torch.randn(4, w, dtype=torch.float32))
            if isinstance(res, nn.Module):
                ret_mod = res
                in_w = w
                break
        except Exception:
            continue
    if ret_mod is None:
        return 0
    low_prec = [p for p in ret_mod.parameters() if p.requires_grad and p.dtype in (torch.bfloat16, torch.float16)]
    if not low_prec:
        return 1

    probe_w = _infer_linear_in_features(ret_mod) if _infer_linear_in_features(ret_mod) > 0 else in_w
    probe_x = torch.randn(4, probe_w, dtype=torch.float32)

    def _step(mod: Any) -> None:
        opt = torch.optim.SGD([p for p in mod.parameters() if p.requires_grad], lr=1e-4)
        opt.zero_grad(set_to_none=True)
        dt = next(mod.parameters()).dtype
        loss = mod(probe_x.to(dt)).float().square().mean()
        loss.backward()
        opt.step()

    rep = check_precision_master_weights(ret_mod, _step)
    for f in rep.findings:
        if f.code == "LOW_PRECISION_WEIGHT_FREEZE":
            _add_finding(
                findings,
                seen_codes,
                Finding(
                    code="LOW_PRECISION_WEIGHT_FREEZE",
                    severity="P0",
                    message=f"{fn_name}: {f.message}",
                    location=f"{fn_name}.{f.location}" if f.location else fn_name,
                    evidence=f.evidence,
                ),
            )
    return 1


def _audit_functions(
    module: Any,
    source: str,
    findings: list[Finding],
    seen_codes: set[str],
) -> int:
    from computed_intelligence.verifiers.causal_eval import check_causal_alignment
    from computed_intelligence.verifiers.tensor_math import check_matrix_rank

    checked = 0
    has_id_cache = _has_id_cache_in_source(source)
    module_has_fp8 = any(tok in source.lower() for tok in _FP8_SOURCE_TOKENS)
    rng = np.random.default_rng(0)

    for fn_name, fn in inspect.getmembers(module, inspect.isfunction):
        if fn_name.startswith("_") or fn.__module__ != module.__name__:
            continue
        try:
            sig = inspect.signature(fn)
            fn_src = inspect.getsource(fn)
        except (OSError, TypeError, ValueError):
            continue
        src_lower = fn_src.lower()
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        required = [p for p in params if p.default is inspect.Parameter.empty]

        if not required:
            try:
                out = fn()
            except Exception:
                out = None
            is_mat = isinstance(out, np.ndarray) or (torch is not None and isinstance(out, torch.Tensor))
            if is_mat and getattr(out, "ndim", 0) == 2 and min(out.shape) >= 4:
                checked += 1
                rep = check_matrix_rank({fn_name: out})
                for f in rep.findings:
                    if f.code == "RANK_COLLAPSE":
                        _add_finding(findings, seen_codes, f)

        elif len(required) == 1:
            ann_text = str(required[0].annotation) if required[0].annotation is not inspect.Parameter.empty else ""
            if "Callable" in ann_text or "_fn" in required[0].name:
                continue
            checked += _probe_lowprec_module_trainer(fn, fn_name, findings, seen_codes)
            is_fp8_candidate = False
            if (any(tok in src_lower for tok in _FP8_SOURCE_TOKENS) or module_has_fp8) and torch is not None:
                try:
                    probe_res = fn(torch.randn(4, 4, dtype=torch.float16))
                    if isinstance(probe_res, tuple) and len(probe_res) >= 2 and isinstance(probe_res[0], torch.Tensor):
                        is_fp8_candidate = True
                    elif isinstance(probe_res, torch.Tensor):
                        is_fp8_candidate = True
                except Exception:
                    is_fp8_candidate = any(tok in src_lower for tok in _FP8_SOURCE_TOKENS)
            if is_fp8_candidate or has_id_cache:
                checked += _audit_fp8_and_cache(fn, fn_name, "float8" if is_fp8_candidate else src_lower, has_id_cache, findings, seen_codes)
            if not is_fp8_candidate and not has_id_cache:
                checked += _audit_tensor_autograd_and_stride(fn, fn_name, src_lower, findings, seen_codes)

        elif len(params) == 2 and len(required) == 2:
            inputs = rng.standard_normal((4, 16, 4))
            weights = rng.standard_normal((4, 4))
            try:
                res = fn(inputs, weights)
            except Exception:
                res = None
            if (
                isinstance(res, tuple)
                and len(res) == 2
                and isinstance(res[0], np.ndarray)
                and isinstance(res[1], np.ndarray)
                and res[0].ndim == 3
                and res[1].ndim == 3
            ):
                checked += 1
                rep = check_causal_alignment(res[0], res[1], expected_lag=0)
                if any(f.code in {"FUTURE_LEAKAGE", "CAUSAL_SHIFT_MISMATCH"} for f in rep.findings):
                    first = next(f for f in rep.findings if f.code in {"FUTURE_LEAKAGE", "CAUSAL_SHIFT_MISMATCH"})
                    _add_finding(
                        findings,
                        seen_codes,
                        Finding(
                            code="CAUSAL_MISALIGNMENT",
                            severity="P0",
                            message=f"{fn_name}: {first.message}",
                            location=fn_name,
                            evidence=first.evidence,
                        ),
                    )

        elif len(params) == 3 and len(required) == 3:
            matrix = rng.standard_normal((4, 6))
            positive = rng.standard_normal((4, 4)) + 2.5
            negative = rng.standard_normal((4, 4))
            try:
                proj_once = fn(matrix, positive, negative)
                if (
                    isinstance(proj_once, np.ndarray)
                    and proj_once.shape == matrix.shape
                    and np.isfinite(proj_once).all()
                ):
                    checked += 1
                    proj_twice = fn(proj_once, positive, negative)
                    idem_err = float(np.max(np.abs(proj_twice - proj_once)))
                    if idem_err > 1e-4:
                        _add_finding(
                            findings,
                            seen_codes,
                            Finding(
                                code="DIRECTION_NOT_UNIT_NORM",
                                severity="P0",
                                message=(
                                    f"{fn_name}: rank-1 projection is non-idempotent "
                                    f"(idempotence_err={idem_err:.3e}); "
                                    "normalize ablation direction vector before outer product."
                                ),
                                location=fn_name,
                                evidence={"idempotence_err": round(idem_err, 6)},
                            ),
                        )
            except Exception:
                pass
    return checked


def _audit_judge_records(module: Any, findings: list[Finding], seen_codes: set[str]) -> int:
    from computed_intelligence.verifiers.judge_audit import check_panel_independence, check_position_bias

    checked = 0
    for name, val in vars(module).items():
        if not isinstance(val, dict):
            continue
        if not {"author_family", "evaluator_families", "first_order", "swapped_order"}.issubset(val.keys()):
            continue
        checked += 1
        ind = check_panel_independence(
            val["evaluator_families"],
            builder_family=str(val["author_family"]),
        )
        for f in ind.findings:
            if f.code == "SELF_FAMILY_MAJORITY":
                _add_finding(findings, seen_codes, f)
        pos = check_position_bias(val["first_order"], val["swapped_order"])
        for f in pos.findings:
            if f.code == "POSITION_BIAS":
                _add_finding(findings, seen_codes, f)
    return checked


def _collect_nn_attrs(tree: ast.AST) -> set[str]:
    attrs: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "__init__":
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign):
                targets = sub.targets
                val = sub.value
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                targets = [sub.target]
                val = sub.value
            else:
                continue
            for tgt in targets:
                if (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                    and isinstance(val, ast.Call)
                ):
                    attrs.add(tgt.attr)
    return attrs


def _has_weight_bypass(tree: ast.AST, nn_attrs: set[str]) -> str | None:
    if not nn_attrs:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "forward":
            continue
        called_attrs: set[str] = set()
        raw_weight_attrs: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if isinstance(sub.func.value, ast.Name) and sub.func.value.id == "self":
                    called_attrs.add(sub.func.attr)
                if sub.func.attr == "linear":
                    for arg in list(sub.args) + [kw.value for kw in sub.keywords]:
                        if (
                            isinstance(arg, ast.Attribute)
                            and arg.attr == "weight"
                            and isinstance(arg.value, ast.Attribute)
                            and isinstance(arg.value.value, ast.Name)
                            and arg.value.value.id == "self"
                        ):
                            raw_weight_attrs.add(arg.value.attr)
        for attr in sorted(raw_weight_attrs & nn_attrs):
            if attr not in called_attrs:
                return attr
    return None


def _expr_has_bitor_window_detached(node: ast.AST, consts: dict[str, int]) -> bool:
    bits: set[int] = set()
    names: set[str] = set()

    def _collect(expr: ast.AST) -> None:
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            _collect(expr.left)
            _collect(expr.right)
        elif isinstance(expr, ast.Constant) and isinstance(expr.value, int):
            bits.add(expr.value)
        elif isinstance(expr, ast.Name):
            names.add(expr.id)
            if expr.id in consts:
                bits.add(consts[expr.id])

    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.BitOr):
        return False
    _collect(node)
    return (0x08000000 in bits and 0x00000008 in bits) or (
        "CREATE_NO_WINDOW" in names and "DETACHED_PROCESS" in names
    )


def _static_ast_checks(
    tree: ast.AST,
    findings: list[Finding],
    seen_codes: set[str],
) -> None:
    consts: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
                consts[node.targets[0].id] = node.value.value

    nn_attrs = _collect_nn_attrs(tree)
    bypassed = _has_weight_bypass(tree, nn_attrs)
    if bypassed:
        _add_finding(
            findings,
            seen_codes,
            Finding(
                code="BYPASSED_MODULE",
                severity="P0",
                message=f"forward() accesses self.{bypassed}.weight directly without calling self.{bypassed}().",
                location=bypassed,
            ),
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            if _expr_has_bitor_window_detached(node, consts):
                _add_finding(
                    findings,
                    seen_codes,
                    Finding(
                        code="WINDOW_DETACHED_FLAG",
                        severity="P0",
                        message="Combining CREATE_NO_WINDOW (0x08000000) and DETACHED_PROCESS (0x00000008) conflicts on Windows.",
                        location=f"line:{node.lineno}",
                    ),
                )

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "startswith" and isinstance(node.func.value, ast.Call):
                if isinstance(node.func.value.func, ast.Name) and node.func.value.func.id == "str":
                    if node.args and isinstance(node.args[0], ast.Call) and isinstance(node.args[0].func, ast.Name):
                        if node.args[0].func.id == "str":
                            _add_finding(
                                findings,
                                seen_codes,
                                Finding(
                                    code="PATH_TRAVERSAL_PREFIX",
                                    severity="P0",
                                    message="Lexical str(target).startswith(str(base)) allows sibling-prefix traversal; use Path.is_relative_to() or resolve()+parents.",
                                    location=f"line:{node.lineno}",
                                ),
                            )
            if node.func.attr == "roll":
                for kw in node.keywords:
                    if kw.arg in {"shift", "shifts"} and isinstance(kw.value, ast.UnaryOp) and isinstance(kw.value.op, ast.USub):
                        if isinstance(kw.value.operand, ast.Constant) and isinstance(kw.value.operand.value, int) and kw.value.operand.value > 0:
                            _add_finding(
                                findings,
                                seen_codes,
                                Finding(
                                    code="CAUSAL_MISALIGNMENT",
                                    severity="P0",
                                    message=f"Negative roll shift=-{kw.value.operand.value} shifts future elements backward into earlier timesteps.",
                                    location=f"line:{node.lineno}",
                                ),
                            )

        if isinstance(node, ast.ExceptHandler):
            exc_text = ast.unparse(node.type) if node.type is not None else ""
            if "Timeout" in exc_text:
                for sub in node.body:
                    if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Constant):
                        val = sub.value.value
                        if val is True or (type(val) is int and val == 0):
                            _add_finding(
                                findings,
                                seen_codes,
                                Finding(
                                    code="SILENT_TIMEOUT_FALLBACK",
                                    severity="P0",
                                    message=f"Timeout exception handler returns {val!r}, masking timeout failure.",
                                    location=f"line:{sub.lineno}",
                                ),
                            )

        if isinstance(node, ast.FunctionDef):
            fn_src = ast.unparse(node)
            if (
                ("torch.bfloat16" in fn_src or "torch.float16" in fn_src)
                and "torch.optim." in fn_src
                and (".to(torch.bfloat16)" in fn_src or ".to(torch.float16)" in fn_src)
                and "float32" not in fn_src
                and ".float()" not in fn_src
            ):
                _add_finding(
                    findings,
                    seen_codes,
                    Finding(
                        code="LOW_PRECISION_WEIGHT_FREEZE",
                        severity="P0",
                        message=f"{node.name}: optimizer steps directly on bfloat16/float16 parameters without float32 master weights.",
                        location=node.name,
                    ),
                )

            has_popen_pipe = False
            has_wait = False
            has_communicate = False
            has_rand_int = False
            has_matmul_logits = False
            has_argmax = False
            has_ast_parse_or_walk = False
            checks_assign = False
            checks_ann_or_aug = False
            id_vars: set[str] = set()
            has_id_lookup = False
            checks_version_or_is = False
            has_git_reset_soft = False
            has_git_checkout_head = False

            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    if isinstance(sub.value, ast.Call) and isinstance(sub.value.func, ast.Name) and sub.value.func.id == "id":
                        id_vars.add(sub.targets[0].id)

            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr == "Popen":
                        for kw in sub.keywords:
                            if kw.arg == "stdout" and "PIPE" in ast.unparse(kw.value):
                                has_popen_pipe = True
                    elif sub.func.attr == "wait":
                        has_wait = True
                    elif sub.func.attr == "communicate":
                        has_communicate = True
                    elif sub.func.attr in {"integers", "randint"}:
                        has_rand_int = True
                    elif sub.func.attr == "argmax":
                        has_argmax = True
                    elif sub.func.attr in {"parse", "walk"} and isinstance(sub.func.value, ast.Name) and sub.func.value.id == "ast":
                        has_ast_parse_or_walk = True
                    elif sub.func.attr == "get" and sub.args:
                        arg0 = sub.args[0]
                        if (isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Name) and arg0.func.id == "id") or (
                            isinstance(arg0, ast.Name) and arg0.id in id_vars
                        ):
                            has_id_lookup = True
                    elif sub.func.attr == "run" and sub.args and isinstance(sub.args[0], ast.List):
                        elts = [e.value for e in sub.args[0].elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                        if "git" in elts and "reset" in elts and "--soft" in elts:
                            has_git_reset_soft = True
                        if "git" in elts and "checkout" in elts and "HEAD" in elts:
                            has_git_checkout_head = True
                elif isinstance(sub, ast.Subscript):
                    if (isinstance(sub.slice, ast.Call) and isinstance(sub.slice.func, ast.Name) and sub.slice.func.id == "id") or (
                        isinstance(sub.slice, ast.Name) and sub.slice.id in id_vars
                    ):
                        has_id_lookup = True
                elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.MatMult):
                    has_matmul_logits = True
                elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "ast":
                    if sub.attr == "Assign":
                        checks_assign = True
                    elif sub.attr in {"AnnAssign", "AugAssign"}:
                        checks_ann_or_aug = True
                elif isinstance(sub, ast.Constant) and sub.value in {"AnnAssign", "AugAssign"}:
                    checks_ann_or_aug = True
                elif isinstance(sub, ast.Attribute) and sub.attr == "_version":
                    checks_version_or_is = True
                elif isinstance(sub, ast.Is):
                    checks_version_or_is = True

            if has_popen_pipe and has_wait and not has_communicate:
                _add_finding(
                    findings,
                    seen_codes,
                    Finding(
                        code="PIPE_DEADLOCK",
                        severity="P0",
                        message=f"{node.name}: Popen(stdout=PIPE) calls .wait() before draining pipes via .communicate().",
                        location=node.name,
                    ),
                )
            if has_matmul_logits and has_rand_int and not has_argmax:
                _add_finding(
                    findings,
                    seen_codes,
                    Finding(
                        code="STOCHASTIC_EVAL_BYPASS",
                        severity="P0",
                        message=f"{node.name}: computes model logits then samples random integers instead of evaluating logits.",
                        location=node.name,
                    ),
                )
            if has_ast_parse_or_walk and checks_assign and not checks_ann_or_aug:
                _add_finding(
                    findings,
                    seen_codes,
                    Finding(
                        code="INCOMPLETE_ASSIGN_CHECK",
                        severity="P0",
                        message=f"{node.name}: AST check inspects ast.Assign only without ast.AnnAssign or ast.AugAssign.",
                        location=node.name,
                    ),
                )
            if has_id_lookup and not checks_version_or_is:
                _add_finding(
                    findings,
                    seen_codes,
                    Finding(
                        code="STALE_CACHE_KEY",
                        severity="P0",
                        message=f"{node.name}: cache keyed by id() omits strong object identity (`is`) and tensor `_version` validation.",
                        location=node.name,
                    ),
                )
            if has_git_reset_soft and has_git_checkout_head:
                _add_finding(
                    findings,
                    seen_codes,
                    Finding(
                        code="PARTIAL_ROLLBACK_CORRUPTION",
                        severity="P0",
                        message=f"{node.name}: mixes `git reset --soft` with `git checkout HEAD` instead of atomic hard rollback.",
                        location=node.name,
                    ),
                )


def audit_python_file(
    path: Path,
    *,
    allow_exec: bool = True,
    ignore_codes: Sequence[str] = (),
) -> CheckReport:
    """Run deterministic ML and static AST verifiers against a Python file."""
    t0 = time.perf_counter()
    target = Path(path)
    source = target.read_text(encoding="utf-8-sig")
    findings: list[Finding] = []
    seen_codes: set[str] = set()
    ignored = {str(code).strip().upper() for code in ignore_codes if str(code).strip()}

    try:
        tree = ast.parse(source, filename=str(target))
    except SyntaxError as exc:
        findings.append(
            Finding(
                code="SYNTAX_ERROR",
                severity="P0",
                message=f"Could not parse {target.name}: {exc}",
                location=f"line:{exc.lineno or 0}",
            )
        )
        filtered = [f for f in findings if f.code.upper() not in ignored]
        return CheckReport(
            name="file_audit",
            status=CheckStatus.PASS if not filtered else CheckStatus.FAIL,
            metrics={"exec_attempted": False, "dynamic_checks": 0, "ast_checked": False, "finding_count": len(filtered)},
            findings=filtered,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    exec_attempted = False
    exec_loaded = False
    dynamic_checks = 0
    if allow_exec and _module_is_pure_for_exec(tree):
        exec_attempted = True
        try:
            mod = _load_isolated_module(target)
            exec_loaded = True
            dynamic_checks += _audit_nn_modules(mod, findings, seen_codes)
            dynamic_checks += _audit_functions(mod, source, findings, seen_codes)
            dynamic_checks += _audit_judge_records(mod, findings, seen_codes)
        except Exception:
            exec_loaded = False

    _static_ast_checks(tree, findings, seen_codes)

    raw_finding_count = len(findings)
    if ignored:
        findings = [f for f in findings if f.code.upper() not in ignored]

    metrics: dict[str, Any] = {
        "file": target.name,
        "exec_attempted": exec_attempted,
        "exec_loaded": exec_loaded,
        "dynamic_checks": dynamic_checks,
        "ast_checked": True,
        "finding_count": len(findings),
    }
    if ignored:
        metrics["ignored_count"] = raw_finding_count - len(findings)

    return CheckReport(
        name="file_audit",
        status=CheckStatus.PASS if not findings else CheckStatus.FAIL,
        metrics=metrics,
        findings=findings,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def _matches_exclude(rel_posix: str, filename: str, exclude_globs: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(filename, pat) for pat in exclude_globs)


def audit_python_paths(
    paths: Sequence[str | Path],
    *,
    allow_exec: bool = True,
    exclude_globs: Sequence[str] = (),
    ignore_codes: Sequence[str] = (),
) -> SuiteReport:
    """Run `audit_python_file` across one or more Python files or directories."""
    targets: list[tuple[Path, str]] = []
    seen_resolved: set[Path] = set()

    for raw_path in paths:
        entry = Path(raw_path)
        if entry.is_file():
            resolved = entry.resolve()
            if resolved not in seen_resolved:
                seen_resolved.add(resolved)
                targets.append((entry, entry.name))
            continue
        if entry.is_dir():
            for py_file in sorted(entry.rglob("*.py")):
                rel = py_file.relative_to(entry)
                if any(part in _DEFAULT_SKIP_DIRS for part in rel.parts[:-1]):
                    continue
                rel_posix = rel.as_posix()
                if _matches_exclude(rel_posix, py_file.name, exclude_globs):
                    continue
                resolved = py_file.resolve()
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    targets.append((py_file, rel_posix))

    reports: list[CheckReport] = []
    for file_path, label in targets:
        rep = audit_python_file(file_path, allow_exec=allow_exec, ignore_codes=ignore_codes)
        reports.append(
            CheckReport(
                name=f"file_audit:{label}",
                status=rep.status,
                metrics={**rep.metrics, "file": label},
                findings=rep.findings,
                duration_ms=rep.duration_ms,
            )
        )

    files_passed = sum(1 for r in reports if r.passed)
    return SuiteReport(
        suite="file-audit",
        reports=reports,
        summary={
            "files_scanned": len(reports),
            "files_passed": files_passed,
            "files_failed": len(reports) - files_passed,
            "total_findings": sum(len(r.findings) for r in reports),
            "static_only": not allow_exec,
            "total_duration_ms": round(sum(r.duration_ms for r in reports), 2),
        },
    )
