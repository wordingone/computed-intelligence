"""Deterministic CPU ML/AI verification modules."""

from computed_intelligence.verifiers.causal_eval import (
    check_causal_alignment,
    check_eval_uses_trained_weights,
    check_split_leakage,
)
from computed_intelligence.verifiers.grad_flow import (
    check_grad_flow,
    check_gradient_coverage,
    check_precision_master_weights,
)
from computed_intelligence.verifiers.judge_audit import (
    check_gold_calibration,
    check_panel_independence,
    check_position_bias,
)
from computed_intelligence.verifiers.quant_parity import (
    check_quant_logit_parity,
    check_tokenizer_parity,
)
from computed_intelligence.verifiers.tensor_math import (
    check_matrix_rank,
    check_stride_parity,
)
from computed_intelligence.verifiers.toy_task import (
    run_associative_recall_toy,
    run_causal_shift_toy,
    run_sparse_moe_toy,
)

__all__ = [
    "check_causal_alignment",
    "check_eval_uses_trained_weights",
    "check_gold_calibration",
    "check_grad_flow",
    "check_gradient_coverage",
    "check_matrix_rank",
    "check_panel_independence",
    "check_position_bias",
    "check_precision_master_weights",
    "check_quant_logit_parity",
    "check_split_leakage",
    "check_stride_parity",
    "check_tokenizer_parity",
    "run_associative_recall_toy",
    "run_causal_shift_toy",
    "run_sparse_moe_toy",
]
