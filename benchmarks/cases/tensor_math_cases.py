"""Planted-fault cases for tensor_math: rank-2 sin projection init and transposed-stride GEMM bug."""

from __future__ import annotations

import numpy as np

from computed_intelligence.types import CheckReport
from computed_intelligence.verifiers.tensor_math import check_matrix_rank, check_stride_parity


def case_tm01_red() -> CheckReport:
    """RED: deterministic sin(i + j) initializer collapses to exact rank 2 regardless of width."""
    i = np.arange(64, dtype=np.float64)[:, None] * 0.13
    j = np.arange(64, dtype=np.float64)[None, :] * 0.29
    # sin(a + b) = sin(a)cos(b) + cos(a)sin(b) -> exact rank 2!
    collapsed = np.sin(i + j)
    return check_matrix_rank({"proj_init": collapsed}, min_rank_ratio=0.5)


def case_tm01_green() -> CheckReport:
    """GREEN: orthogonal full-rank initializer has rank 64/64."""
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    return check_matrix_rank({"proj_init": q}, min_rank_ratio=0.5)


def _buggy_flat_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """RED: simulates a kernel that reads raw underlying memory buffer ignoring strides."""
    # np.ravel(order="K") / flat buffer read breaks on transposed/Fortran views!
    if not a.flags["C_CONTIGUOUS"]:
        # Reinterpret underlying memory order as if it were C-contiguous.
        a_bad = np.frombuffer(a.tobytes(order="A"), dtype=a.dtype).reshape(a.shape)
    else:
        a_bad = a
    if not b.flags["C_CONTIGUOUS"]:
        b_bad = np.frombuffer(b.tobytes(order="A"), dtype=b.dtype).reshape(b.shape)
    else:
        b_bad = b
    return a_bad @ b_bad


def _correct_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a) @ np.ascontiguousarray(b)


def case_tm02_red() -> CheckReport:
    rng = np.random.default_rng(1)
    a = rng.standard_normal((8, 12))
    b = rng.standard_normal((12, 6))
    return check_stride_parity(_buggy_flat_matmul, lambda x, y: x @ y, (a, b))


def case_tm02_green() -> CheckReport:
    rng = np.random.default_rng(1)
    a = rng.standard_normal((8, 12))
    b = rng.standard_normal((12, 6))
    return check_stride_parity(_correct_matmul, lambda x, y: x @ y, (a, b))
