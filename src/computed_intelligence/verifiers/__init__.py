"""Deterministic CPU ML/AI verification modules."""

from computed_intelligence.verifiers.attention_mask import (
    check_causal_leak,
    check_padding_invariance,
)
from computed_intelligence.verifiers.causal_eval import (
    check_causal_alignment,
    check_eval_uses_trained_weights,
    check_split_leakage,
)
from computed_intelligence.verifiers.fp8_numerics import (
    check_fp8_mul_opmath,
    check_fp8_scale_stability,
    check_quant_cache_aliasing,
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
from computed_intelligence.verifiers.kv_cache import check_kv_cache_parity
from computed_intelligence.verifiers.loss_mask import (
    check_ignore_index_invariance,
    check_loss_shift_parity,
)
from computed_intelligence.verifiers.moe_lora import (
    check_lora_merge_parity,
    check_moe_routing_health,
)
from computed_intelligence.verifiers.projection_ablation import (
    extract_mean_diff_direction,
    orthonormalize_directions,
    project_out_subspace,
    verify_orthogonal_projection,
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
    "check_causal_leak",
    "check_eval_uses_trained_weights",
    "check_fp8_mul_opmath",
    "check_fp8_scale_stability",
    "check_gold_calibration",
    "check_grad_flow",
    "check_gradient_coverage",
    "check_ignore_index_invariance",
    "check_kv_cache_parity",
    "check_lora_merge_parity",
    "check_loss_shift_parity",
    "check_matrix_rank",
    "check_moe_routing_health",
    "check_padding_invariance",
    "check_panel_independence",
    "check_position_bias",
    "check_precision_master_weights",
    "check_quant_cache_aliasing",
    "check_quant_logit_parity",
    "check_split_leakage",
    "check_stride_parity",
    "check_tokenizer_parity",
    "extract_mean_diff_direction",
    "orthonormalize_directions",
    "project_out_subspace",
    "run_associative_recall_toy",
    "run_causal_shift_toy",
    "run_sparse_moe_toy",
    "verify_orthogonal_projection",
]
