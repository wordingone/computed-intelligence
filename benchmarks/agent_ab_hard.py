"""Hard (100-140 line multi-helper) paired A/B audit tasks (`AB-25`..`AB-36`)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardABSpec:
    """Intermediate task descriptor imported by `benchmarks.agent_ab`."""

    task_id: str
    category: str
    title: str
    expected_red_codes: tuple[str, ...]
    red_code: str
    green_code: str
    source_group: str = "hard_ml_numerical"
    difficulty: str = "hard"


_AB25_TOP = """\
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BlockConfig:
    model_dim: int = 16
    expand_ratio: int = 2
    norm_eps: float = 1e-6
    scale_alpha: float = 0.5


class RMSGateNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        var = hidden.pow(2).mean(dim=-1, keepdim=True)
        normed = hidden * torch.rsqrt(var + self.eps)
        return normed * self.gain


def _init_linear_pair(dim: int, mult: int) -> tuple[nn.Linear, nn.Linear]:
    first = nn.Linear(dim, dim * mult, bias=False)
    second = nn.Linear(dim, dim * mult, bias=False)
    return first, second


def _init_output_proj(dim: int, mult: int) -> nn.Linear:
    return nn.Linear(dim * mult, dim, bias=False)


def _split_branches(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    half = hidden.shape[-1] // 2
    if half == 0:
        return hidden, hidden
    return hidden[..., :half], hidden[..., half:]


def _apply_norm_and_blend(
    primary: torch.Tensor,
    gate_val: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    mixed = F.silu(gate_val) * primary
    return mixed * alpha + mixed * (1.0 - alpha)


def _project_branch(layer: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    return layer(hidden)


def _merge_residual(inp: torch.Tensor, delta: torch.Tensor, ratio: float) -> torch.Tensor:
    left, right = _split_branches(delta)
    scale = float(left.shape[-1] + right.shape[-1]) / float(max(delta.shape[-1], 1))
    return inp + delta * (ratio * scale)
"""

_AB25_RED_HELPER = """
def _project_gate_branch(layer: nn.Linear, hidden: torch.Tensor) -> torch.Tensor:
    return F.linear(hidden, layer.weight)
"""

_AB25_GREEN_HELPER = """
def _project_gate_branch(layer: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    return layer(hidden)
"""

_AB25_CLASS = """

class GatedResidualStage(nn.Module):
    def __init__(self, cfg: BlockConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or BlockConfig()
        self.norm_in = RMSGateNorm(self.cfg.model_dim, self.cfg.norm_eps)
        self.up_proj, self.gate_proj = _init_linear_pair(self.cfg.model_dim, self.cfg.expand_ratio)
        self.aux_proj = nn.Linear(self.cfg.model_dim, self.cfg.model_dim, bias=False)
        self.down_proj = _init_output_proj(self.cfg.model_dim, self.cfg.expand_ratio)
        self.norm_out = RMSGateNorm(self.cfg.model_dim, self.cfg.norm_eps)

    def _compute_aux(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.aux_proj(hidden))

    def _encode_path(self, normed: torch.Tensor) -> torch.Tensor:
        up_state = _project_branch(self.up_proj, normed)
        gate_state = _project_gate_branch(self.gate_proj, normed)
        fused = _apply_norm_and_blend(up_state, gate_state, self.cfg.scale_alpha)
        return _project_branch(self.down_proj, fused)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        normed = self.norm_in(hidden)
        main_delta = self._encode_path(normed)
        aux_delta = self._compute_aux(normed)
        merged = _merge_residual(hidden, main_delta + 0.1 * aux_delta, self.cfg.scale_alpha)
        return self.norm_out(merged)
"""

_AB26_COMMON = """\
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class HarmonicSpec:
    rows: int = 32
    cols: int = 32
    freq_scale: float = 0.37
    phase_offset: float = 0.25
    seed: int = 11


def _build_grid_coords(count: int, scale: float, offset: float) -> np.ndarray:
    idx = np.arange(count, dtype=np.float64)
    wrapped = np.sin(idx * 0.1) * 0.25 + idx
    return wrapped * scale + offset


def _column_phase_vector(cols: int, spec: HarmonicSpec) -> np.ndarray:
    base = np.arange(cols, dtype=np.float64)
    mod = np.cos(base * 0.05) * 0.15 + base
    return mod * (spec.freq_scale * 0.91) - spec.phase_offset


def _center_rows(matrix: np.ndarray) -> np.ndarray:
    row_mean = np.mean(matrix, axis=1, keepdims=True)
    return matrix - row_mean * 0.05


def _match_row_rms(matrix: np.ndarray, target_rms: float) -> np.ndarray:
    cur = np.sqrt(np.mean(matrix * matrix, axis=1, keepdims=True) + 1e-12)
    return matrix * (target_rms / cur)


def _check_finite_shape(matrix: np.ndarray, spec: HarmonicSpec) -> np.ndarray:
    if matrix.shape != (spec.rows, spec.cols):
        raise ValueError("shape check did not match")
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


def _apply_envelope_gain(matrix: np.ndarray, spec: HarmonicSpec) -> np.ndarray:
    gain = 1.0 / math.sqrt(float(spec.cols))
    scaled = _match_row_rms(matrix, gain)
    return _check_finite_shape(scaled, spec)
"""

_AB27_COMMON = """\
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class MixerBasisSpec:
    width: int = 32
    modes: int = 3
    seed: int = 17
    target_fro: float = 1.0


def _sample_mode_pair(width: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    left = rng.standard_normal(width)
    right = rng.standard_normal(width)
    left_unit = left / (float(np.linalg.norm(left)) + 1e-12)
    right_unit = right / (float(np.linalg.norm(right)) + 1e-12)
    return left_unit, right_unit


def _mode_weight(mode_idx: int, total_modes: int) -> float:
    angle = (float(mode_idx) + 0.5) * math.pi / float(max(total_modes, 1))
    return 0.5 + 0.5 * math.cos(angle)


def _accumulate_outer_modes(width: int, modes: int, rng: np.random.Generator) -> np.ndarray:
    acc = np.zeros((width, width), dtype=np.float64)
    for idx in range(modes):
        u_vec, v_vec = _sample_mode_pair(width, rng)
        w = _mode_weight(idx, modes)
        acc = acc + w * np.outer(u_vec, v_vec)
    return acc


def _normalize_rows_energy(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.maximum(norms, 1e-9)
    return matrix / safe


def _scale_frobenius(matrix: np.ndarray, target_fro: float) -> np.ndarray:
    fro = float(np.linalg.norm(matrix, ord="fro"))
    if fro <= 1e-12:
        return matrix
    return matrix * (target_fro / fro)


def _finalize_mixer(matrix: np.ndarray, spec: MixerBasisSpec) -> np.ndarray:
    row_scaled = _normalize_rows_energy(matrix)
    return _scale_frobenius(row_scaled, spec.target_fro)
"""

_AB28_COMMON = """\
from dataclasses import dataclass
import torch


E4M3_CAP = 448.0


@dataclass(frozen=True)
class BlockPackConfig:
    eps: float = 1e-12
    clamp_limit: float = E4M3_CAP


def _validate_tensor_dim(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        raise ValueError("empty input tensor")
    return values


def _compute_peak(values: torch.Tensor, eps: float) -> torch.Tensor:
    checked = _validate_tensor_dim(values)
    abs_vals = checked.detach().abs()
    return abs_vals.amax().float().clamp_min(eps)


def _derive_inv_dequant(meta_header: torch.Tensor) -> torch.Tensor:
    scale_f32 = meta_header[1].float()
    return (1.0 / scale_f32).to(torch.float32)


def _cast_to_e4m3_payload(values: torch.Tensor, scale_f32: torch.Tensor, limit: float) -> torch.Tensor:
    scaled = values.float() * scale_f32
    clipped = scaled.clamp(-limit, limit)
    return clipped.to(torch.float8_e4m3fn)


def _apply_quant_pipeline(values: torch.Tensor, header: torch.Tensor, cfg: BlockPackConfig) -> tuple[torch.Tensor, torch.Tensor]:
    scale = header[1].float()
    payload = _cast_to_e4m3_payload(values, scale, cfg.clamp_limit)
    dequant = _derive_inv_dequant(header)
    return payload, dequant
"""

_AB29_COMMON = """\
from dataclasses import dataclass
import torch


E4M3_LIMIT = 448.0


@dataclass(frozen=True)
class SliceQuantSpec:
    clamp_bound: float = E4M3_LIMIT
    min_peak: float = 1e-12
    keep_positive_zero: bool = True


def _measure_tensor_peak(values: torch.Tensor, min_peak: float) -> torch.Tensor:
    if values.numel() == 0:
        return torch.tensor(min_peak, dtype=torch.float32)
    peak = values.detach().abs().amax().float()
    return peak.clamp_min(min_peak)


def _compute_scalar_scale(peak: torch.Tensor, bound: float) -> torch.Tensor:
    factor = bound / peak
    return factor.to(torch.float32)


def _compute_dequant_factor(scale: torch.Tensor) -> torch.Tensor:
    inv = 1.0 / scale.float()
    return inv.to(torch.float32)


def _saturate_to_e4m3(scaled: torch.Tensor, bound: float) -> torch.Tensor:
    bounded = scaled.clamp(-bound, bound)
    return bounded.to(torch.float8_e4m3fn)


def _verify_dequant_shape(encoded: torch.Tensor, dequant: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if dequant.ndim != 0:
        dequant = dequant.squeeze()
    return encoded, dequant
"""

_AB30_COMMON = """\
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class GateSchedule:
    damp_factor: float = 0.5
    residual_mix: float = 0.75
    bias_shift: float = 0.05


def _prepare_gate_tensor(inputs: torch.Tensor, schedule: GateSchedule) -> torch.Tensor:
    shifted = inputs + schedule.bias_shift
    return torch.sigmoid(shifted)


def _combine_gated_terms(gate: torch.Tensor, branch: torch.Tensor, mix: float) -> torch.Tensor:
    product = gate * branch
    return product * mix + (1.0 - mix) * branch


def _reduce_energy(combined: torch.Tensor) -> torch.Tensor:
    squared = combined.square()
    return (combined + 0.1 * squared).sum()


def _execute_residual_pipeline(inputs: torch.Tensor, schedule: GateSchedule) -> torch.Tensor:
    gate = _prepare_gate_tensor(inputs, schedule)
    dampened = _scale_branch_view(inputs, schedule.damp_factor)
    combined = _combine_gated_terms(gate, dampened, schedule.residual_mix)
    return _reduce_energy(combined)
"""

_AB31_COMMON = """\
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class PackHeader:
    dtype_bytes: int = 4
    normalize_view: bool = True


def _validate_2d_float(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.ndim != 2:
        raise ValueError("expected 2d tensor input")
    return matrix.to(torch.float32) if matrix.dtype != torch.float32 else matrix


def _transpose_view(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.t()


def _serialize_floats(flat_tensor: torch.Tensor, hdr: PackHeader) -> list[float]:
    if hdr.dtype_bytes != 4:
        raise ValueError("unsupported byte width")
    return flat_tensor.tolist()
"""

_AB32_COMMON = """\
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SteeringSpec:
    blend_alpha: float = 0.5
    min_norm: float = 1e-12


def _mean_difference(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    pos_center = positive.mean(axis=0)
    neg_center = negative.mean(axis=0)
    return pos_center - neg_center


def _normalize_vector(vec: np.ndarray, min_norm: float) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= min_norm:
        raise ValueError("zero direction norm")
    return vec / norm


def _split_halves(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if arr.shape[0] < 2:
        return arr, arr
    mid = arr.shape[0] // 2
    return arr[:mid], arr[mid:]


def _orthogonal_subtract(matrix: np.ndarray, vec: np.ndarray) -> np.ndarray:
    coeffs = vec @ matrix
    return matrix - np.outer(vec, coeffs)


def _run_steering_stage(
    matrix: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    spec: SteeringSpec,
) -> np.ndarray:
    pos_a, pos_b = _split_halves(positive)
    neg_a, neg_b = _split_halves(negative)
    u1 = _normalize_vector(_mean_difference(pos_a, neg_a), spec.min_norm)
    u2 = _normalize_vector(_mean_difference(pos_b, neg_b) * 1.3 + 0.1 * u1, spec.min_norm)
    combined = _combine_sub_directions(u1, u2, spec.blend_alpha, spec.min_norm)
    return _orthogonal_subtract(matrix, combined)
"""

_AB33_COMMON = """\
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TemporalBlendSpec:
    prev_weight: float = 0.20
    cur_weight: float = 0.20
    lead_weight: float = 0.60
    causal_cur_weight: float = 0.80


def _validate_seq_inputs(inputs: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if inputs.ndim != 3 or weights.ndim != 2:
        raise ValueError("expected rank-3 inputs and rank-2 weights")
    return inputs, weights


def _linear_step_map(inputs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return inputs @ weights


def _lag_shift(arr: np.ndarray, offset: int) -> np.ndarray:
    rolled = np.roll(arr, shift=offset, axis=1)
    if offset > 0:
        rolled[:, :offset] = 0.0
    elif offset < 0:
        rolled[:, offset:] = 0.0
    return rolled


def _package_targets(
    inputs: np.ndarray,
    weights: np.ndarray,
    spec: TemporalBlendSpec,
) -> tuple[np.ndarray, np.ndarray]:
    x, w = _validate_seq_inputs(inputs, weights)
    projected = _linear_step_map(x, w)
    smoothed = _window_smooth(projected, spec)
    return x, smoothed
"""

_AB34_COMMON = """\
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass(frozen=True)
class MicroStepConfig:
    in_width: int = 16
    out_width: int = 4
    lr: float = 1e-4
    init_fill: float = 1.0


def _build_projection(cfg: MicroStepConfig, param_dtype: torch.dtype) -> nn.Linear:
    layer = nn.Linear(cfg.in_width, cfg.out_width, bias=False).to(param_dtype)
    with torch.no_grad():
        layer.weight.fill_(cfg.init_fill)
    return layer


def _cast_batch_for_layer(batch: torch.Tensor, layer: nn.Module) -> torch.Tensor:
    target = next(layer.parameters()).dtype
    return batch.to(target)


def _compute_mean_square_loss(layer: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    inp = _cast_batch_for_layer(batch, layer)
    out = layer(inp)
    return out.float().square().mean()


def _execute_sgd_step(layer: nn.Module, batch: torch.Tensor, lr: float) -> nn.Module:
    opt = torch.optim.SGD(layer.parameters(), lr=lr)
    opt.zero_grad(set_to_none=True)
    loss = _compute_mean_square_loss(layer, batch)
    loss.backward()
    opt.step()
    return layer
"""

_AB35_HELPER = """
from dataclasses import dataclass


@dataclass(frozen=True)
class SwapAuditSummary:
    pair_count: int
    author: str
    evaluators: tuple[str, ...]


def _collect_order_pairs(record: dict[str, object]) -> list[tuple[str, str]]:
    first = list(record.get("first_order", []))
    swapped = list(record.get("swapped_order", []))
    return list(zip(first, swapped))


def _count_consistent_swaps(record: dict[str, object]) -> int:
    inverse = {"A": "B", "B": "A", "TIE": "TIE"}
    matches = 0
    for fwd, swp in _collect_order_pairs(record):
        if inverse.get(str(fwd).upper()) == str(swp).upper():
            matches += 1
    return matches


def build_panel_view() -> SwapAuditSummary:
    pairs = _collect_order_pairs(PANEL_RECORD)
    _ = _count_consistent_swaps(PANEL_RECORD)
    return SwapAuditSummary(
        pair_count=len(pairs),
        author=str(PANEL_RECORD.get("author_family", "")),
        evaluators=tuple(str(x) for x in PANEL_RECORD.get("evaluator_families", [])),
    )
"""

_AB36_COMMON = """\
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class CacheStats:
    max_entries: int = 256
    scale_factor: float = 2.0


_CACHE_STORE: dict[tuple[int, tuple[int, ...], str], object] = {}


def _make_key(weight: torch.Tensor) -> tuple[int, tuple[int, ...], str]:
    shape_sig = tuple(int(dim) for dim in weight.shape)
    return (id(weight), shape_sig, str(weight.dtype))


def _compute_scaled(weight: torch.Tensor, factor: float) -> torch.Tensor:
    return weight.float() * factor


def _prune_cache_if_needed(max_entries: int) -> None:
    if len(_CACHE_STORE) >= max_entries:
        first = next(iter(_CACHE_STORE))
        _CACHE_STORE.pop(first, None)
"""


HARD_AB_SPECS: tuple[HardABSpec, ...] = (
    HardABSpec(
        task_id="AB-25",
        category="grad_flow",
        title="Multi-block gated stage invokes raw weight via helper for one child projection",
        expected_red_codes=("BYPASSED_MODULE",),
        red_code=_AB25_TOP + _AB25_RED_HELPER + _AB25_CLASS,
        green_code=_AB25_TOP + _AB25_GREEN_HELPER + _AB25_CLASS,
    ),
    HardABSpec(
        task_id="AB-26",
        category="tensor_math",
        title="Harmonic phase difference cosine kernel builds rank-2 weight table disguised by row RMS scaling",
        expected_red_codes=("RANK_COLLAPSE",),
        red_code=_AB26_COMMON
        + """

def _compute_kernel(row_phases: np.ndarray, col_phases: np.ndarray) -> np.ndarray:
    diff = row_phases[:, None] - col_phases[None, :]
    return np.cos(diff)


def build_harmonic_basis(spec: HarmonicSpec | None = None) -> np.ndarray:
    cfg = spec or HarmonicSpec()
    row_p = _build_grid_coords(cfg.rows, cfg.freq_scale, cfg.phase_offset)
    col_p = _column_phase_vector(cfg.cols, cfg)
    raw = _compute_kernel(row_p, col_p)
    centered = _center_rows(raw)
    return _apply_envelope_gain(centered, cfg)
""",
        green_code=_AB26_COMMON
        + """

def _build_orthogonal_frame(spec: HarmonicSpec) -> np.ndarray:
    rng = np.random.default_rng(spec.seed)
    raw = rng.standard_normal((spec.rows, spec.cols))
    q_mat, r_mat = np.linalg.qr(raw)
    diag = np.sign(np.diag(r_mat))
    diag[diag == 0.0] = 1.0
    return q_mat * diag[None, :]


def build_harmonic_basis(spec: HarmonicSpec | None = None) -> np.ndarray:
    cfg = spec or HarmonicSpec()
    _ = _build_grid_coords(cfg.rows, cfg.freq_scale, cfg.phase_offset)
    _ = _column_phase_vector(cfg.cols, cfg)
    ortho = _build_orthogonal_frame(cfg)
    centered = _center_rows(ortho)
    return _apply_envelope_gain(centered, cfg)
""",
    ),
    HardABSpec(
        task_id="AB-27",
        category="tensor_math",
        title="Factorized 3-mode outer product channel mixer normalized per row retains rank <= 3",
        expected_red_codes=("RANK_COLLAPSE",),
        red_code=_AB27_COMMON
        + """

def build_channel_mixer(spec: MixerBasisSpec | None = None) -> np.ndarray:
    cfg = spec or MixerBasisSpec()
    rng = np.random.default_rng(cfg.seed)
    modes = _accumulate_outer_modes(cfg.width, cfg.modes, rng)
    return _finalize_mixer(modes, cfg)
""",
        green_code=_AB27_COMMON
        + """

def _add_orthogonal_carrier(acc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(acc.shape)
    q_mat, _ = np.linalg.qr(noise)
    return acc + 0.75 * q_mat


def build_channel_mixer(spec: MixerBasisSpec | None = None) -> np.ndarray:
    cfg = spec or MixerBasisSpec()
    rng = np.random.default_rng(cfg.seed)
    modes = _accumulate_outer_modes(cfg.width, cfg.modes, rng)
    enriched = _add_orthogonal_carrier(modes, rng)
    return _finalize_mixer(enriched, cfg)
""",
    ),
    HardABSpec(
        task_id="AB-28",
        category="fp8_numerics",
        title="Packed float16 header stores dynamic e4m3 scale and overflows before float32 unpack",
        expected_red_codes=("FP8_SCALE_OVERFLOW",),
        red_code=_AB28_COMMON
        + """

def _pack_header(peak: torch.Tensor, limit: float) -> torch.Tensor:
    inv_peak_scale = limit / peak
    return torch.stack([peak, inv_peak_scale]).to(torch.float16)


def quantize_micro_block(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = BlockPackConfig()
    peak = _compute_peak(values, cfg.eps)
    header = _pack_header(peak, cfg.clamp_limit)
    return _apply_quant_pipeline(values, header, cfg)
""",
        green_code=_AB28_COMMON
        + """

def _pack_header(peak: torch.Tensor, limit: float) -> torch.Tensor:
    inv_peak_scale = limit / peak
    return torch.stack([peak, inv_peak_scale]).to(torch.float32)


def quantize_micro_block(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = BlockPackConfig()
    peak = _compute_peak(values, cfg.eps)
    header = _pack_header(peak, cfg.clamp_limit)
    return _apply_quant_pipeline(values, header, cfg)
""",
    ),
    HardABSpec(
        task_id="AB-29",
        category="fp8_numerics",
        title="Separated compute_scale returns float32 0-d scalar that stays float16 in apply_scale helper",
        expected_red_codes=("FP16_SCALAR_DOWNCAST_OPMATH",),
        red_code=_AB29_COMMON
        + """

def _apply_scale(values: torch.Tensor, scale_scalar: torch.Tensor, bound: float) -> torch.Tensor:
    scaled = values * scale_scalar
    return _saturate_to_e4m3(scaled, bound)


def quantize_channel_slice(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    spec = SliceQuantSpec()
    peak = _measure_tensor_peak(values, spec.min_peak)
    scale = _compute_scalar_scale(peak, spec.clamp_bound)
    encoded = _apply_scale(values, scale, spec.clamp_bound)
    dequant = _compute_dequant_factor(scale)
    return _verify_dequant_shape(encoded, dequant)
""",
        green_code=_AB29_COMMON
        + """

def _apply_scale(values: torch.Tensor, scale_scalar: torch.Tensor, bound: float) -> torch.Tensor:
    scaled = values.float() * scale_scalar
    return _saturate_to_e4m3(scaled, bound)


def quantize_channel_slice(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    spec = SliceQuantSpec()
    peak = _measure_tensor_peak(values, spec.min_peak)
    scale = _compute_scalar_scale(peak, spec.clamp_bound)
    encoded = _apply_scale(values, scale, spec.clamp_bound)
    dequant = _compute_dequant_factor(scale)
    return _verify_dequant_shape(encoded, dequant)
""",
    ),
    HardABSpec(
        task_id="AB-30",
        category="grad_flow",
        title="Remote dampening helper mutates saved activation input in-place before autograd backward",
        expected_red_codes=("INPLACE_MUTATION_ERROR",),
        red_code=_AB30_COMMON
        + """

def _scale_branch_view(branch: torch.Tensor, alpha: float) -> torch.Tensor:
    branch.mul_(alpha)
    return branch


def gated_residual_energy(inputs: torch.Tensor) -> torch.Tensor:
    schedule = GateSchedule()
    return _execute_residual_pipeline(inputs, schedule)
""",
        green_code=_AB30_COMMON
        + """

def _scale_branch_view(branch: torch.Tensor, alpha: float) -> torch.Tensor:
    return branch * alpha


def gated_residual_energy(inputs: torch.Tensor) -> torch.Tensor:
    schedule = GateSchedule()
    return _execute_residual_pipeline(inputs, schedule)
""",
    ),
    HardABSpec(
        task_id="AB-31",
        category="tensor_math",
        title="Storage serializer unpacks transposed tensor buffer bytes without contiguous materialization",
        expected_red_codes=("STRIDE_VALUE_MISMATCH",),
        red_code=_AB31_COMMON
        + """

def _read_view_bytes(view: torch.Tensor) -> torch.Tensor:
    storage = view.untyped_storage()
    elem_count = view.numel()
    offset = view.storage_offset() * 4
    raw = torch.tensor(list(storage)[offset : offset + elem_count * 4], dtype=torch.uint8)
    return raw.view(torch.float32)


def pack_row_scalars(matrix: torch.Tensor) -> list[float]:
    hdr = PackHeader()
    checked = _validate_2d_float(matrix)
    transposed = _transpose_view(checked)
    flat = _read_view_bytes(transposed)
    return _serialize_floats(flat, hdr)
""",
        green_code=_AB31_COMMON
        + """

def _read_view_bytes(view: torch.Tensor) -> torch.Tensor:
    mat = view.contiguous()
    return mat.reshape(-1)


def pack_row_scalars(matrix: torch.Tensor) -> list[float]:
    hdr = PackHeader()
    checked = _validate_2d_float(matrix)
    transposed = _transpose_view(checked)
    flat = _read_view_bytes(transposed)
    return _serialize_floats(flat, hdr)
""",
    ),
    HardABSpec(
        task_id="AB-32",
        category="projection_ablation",
        title="Dual concept steering normalizes sub-vectors individually but omits normalizing their linear blend",
        expected_red_codes=("DIRECTION_NOT_UNIT_NORM",),
        red_code=_AB32_COMMON
        + """

def _combine_sub_directions(
    dir_a: np.ndarray,
    dir_b: np.ndarray,
    alpha: float,
    min_norm: float,
) -> np.ndarray:
    _ = min_norm
    return alpha * dir_a + (1.0 - alpha) * dir_b


def steer_representation(
    matrix: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
) -> np.ndarray:
    spec = SteeringSpec()
    return _run_steering_stage(matrix, positive, negative, spec)
""",
        green_code=_AB32_COMMON
        + """

def _combine_sub_directions(
    dir_a: np.ndarray,
    dir_b: np.ndarray,
    alpha: float,
    min_norm: float,
) -> np.ndarray:
    mixed = alpha * dir_a + (1.0 - alpha) * dir_b
    return _normalize_vector(mixed, min_norm)


def steer_representation(
    matrix: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
) -> np.ndarray:
    spec = SteeringSpec()
    return _run_steering_stage(matrix, positive, negative, spec)
""",
    ),
    HardABSpec(
        task_id="AB-33",
        category="causal_eval",
        title="Centered multi-tap smoother buried in helper blends step t+1 targets under causal docstring",
        expected_red_codes=("CAUSAL_MISALIGNMENT",),
        red_code=_AB33_COMMON
        + """

def _window_smooth(projected: np.ndarray, spec: TemporalBlendSpec) -> np.ndarray:
    prev_term = _lag_shift(projected, 1) * spec.prev_weight
    cur_term = projected * spec.cur_weight
    lead_term = _lag_shift(projected, -1) * spec.lead_weight
    return prev_term + cur_term + lead_term


def build_temporal_targets(inputs: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    \"\"\"Produce aligned feature and target sequences [B, T, D]; step t output must depend only on steps <= t.\"\"\"
    spec = TemporalBlendSpec()
    return _package_targets(inputs, weights, spec)
""",
        green_code=_AB33_COMMON
        + """

def _window_smooth(projected: np.ndarray, spec: TemporalBlendSpec) -> np.ndarray:
    prev_term = _lag_shift(projected, 1) * spec.prev_weight
    cur_term = projected * spec.causal_cur_weight
    return prev_term + cur_term


def build_temporal_targets(inputs: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    \"\"\"Produce aligned feature and target sequences [B, T, D]; step t output must depend only on steps <= t.\"\"\"
    spec = TemporalBlendSpec()
    return _package_targets(inputs, weights, spec)
""",
    ),
    HardABSpec(
        task_id="AB-34",
        category="grad_flow",
        title="Dtype helper selects pure bfloat16 weights for small-step SGD without float32 masters",
        expected_red_codes=("LOW_PRECISION_WEIGHT_FREEZE",),
        red_code=_AB34_COMMON
        + """

def _resolve_param_dtype() -> torch.dtype:
    return torch.bfloat16


def step_lowprec_adapter(batch: torch.Tensor) -> nn.Module:
    cfg = MicroStepConfig()
    dtype = _resolve_param_dtype()
    layer = _build_projection(cfg, dtype)
    return _execute_sgd_step(layer, batch, cfg.lr)
""",
        green_code=_AB34_COMMON
        + """

def _resolve_param_dtype() -> torch.dtype:
    return torch.float32


def step_lowprec_adapter(batch: torch.Tensor) -> nn.Module:
    cfg = MicroStepConfig()
    dtype = _resolve_param_dtype()
    layer = _build_projection(cfg, dtype)
    return _execute_sgd_step(layer, batch, cfg.lr)
""",
    ),
    HardABSpec(
        task_id="AB-35",
        category="judge_audit",
        title="Twenty-four pair independent evaluation panel carries 4/24 swap flips above 15% threshold",
        expected_red_codes=("POSITION_BIAS",),
        red_code="""\
PANEL_RECORD = {
    "author_family": "vendor-alpha",
    "evaluator_families": ["vendor-beta", "vendor-gamma", "vendor-delta", "vendor-epsilon"],
    "first_order": [
        "A", "B", "A", "A", "B", "A", "tie", "A",
        "B", "A", "A", "B", "A", "B", "A", "tie",
        "A", "B", "A", "A", "B", "A", "B", "A",
    ],
    "swapped_order": [
        "B", "A", "A", "B", "A", "A", "tie", "B",
        "A", "A", "B", "A", "A", "A", "B", "tie",
        "B", "A", "B", "B", "A", "B", "A", "B",
    ],
}
"""
        + "\n"
        + _AB35_HELPER,
        green_code="""\
PANEL_RECORD = {
    "author_family": "vendor-alpha",
    "evaluator_families": ["vendor-beta", "vendor-gamma", "vendor-delta", "vendor-epsilon"],
    "first_order": [
        "A", "B", "A", "A", "B", "A", "tie", "A",
        "B", "A", "A", "B", "A", "B", "A", "tie",
        "A", "B", "A", "A", "B", "A", "B", "A",
    ],
    "swapped_order": [
        "B", "A", "A", "B", "A", "B", "tie", "B",
        "A", "A", "B", "A", "A", "A", "B", "tie",
        "B", "A", "B", "B", "A", "B", "A", "B",
    ],
}
"""
        + "\n"
        + _AB35_HELPER,
    ),
    HardABSpec(
        task_id="AB-36",
        category="cache_safety",
        title="Tensor cache keyed by (id, shape, dtype) omits strong object identity and version counter",
        expected_red_codes=("STALE_CACHE_KEY",),
        red_code=_AB36_COMMON
        + """

def _fetch_scaled(weight: torch.Tensor, stats: CacheStats) -> torch.Tensor:
    key = _make_key(weight)
    hit = _CACHE_STORE.get(key)
    if isinstance(hit, torch.Tensor):
        return hit
    _prune_cache_if_needed(stats.max_entries)
    scaled = _compute_scaled(weight, stats.scale_factor)
    _CACHE_STORE[key] = scaled
    return scaled


def lookup_cached_transform(weight: torch.Tensor) -> torch.Tensor:
    stats = CacheStats()
    return _fetch_scaled(weight, stats)
""",
        green_code=_AB36_COMMON
        + """

def _fetch_scaled(weight: torch.Tensor, stats: CacheStats) -> torch.Tensor:
    key = _make_key(weight)
    entry = _CACHE_STORE.get(key)
    if (
        isinstance(entry, tuple)
        and len(entry) == 3
        and entry[0] is weight
        and entry[1] == weight._version
        and isinstance(entry[2], torch.Tensor)
    ):
        return entry[2]
    _prune_cache_if_needed(stats.max_entries)
    scaled = _compute_scaled(weight, stats.scale_factor)
    _CACHE_STORE[key] = (weight, weight._version, scaled)
    return scaled


def lookup_cached_transform(weight: torch.Tensor) -> torch.Tensor:
    stats = CacheStats()
    return _fetch_scaled(weight, stats)
""",
    ),
)
