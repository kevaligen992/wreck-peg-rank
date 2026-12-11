"""Deterministic multi-tank shard reduction using fixed-point integers and shifted moments."""

from .contracts import FIXED_POINT_SCALE, GradientContribution, ShardReduction, ShiftedMomentState
from .service import (
    empty_reduction,
    fixed_point_to_float,
    float_to_fixed_point,
    merge_moment_states,
    merge_shard_reductions,
    moment_mean,
    moment_variance,
    reduce_contributions,
    reduce_shifted_moments,
)

__all__ = [
    "FIXED_POINT_SCALE", "GradientContribution", "ShardReduction", "ShiftedMomentState",
    "empty_reduction", "fixed_point_to_float", "float_to_fixed_point", "merge_moment_states",
    "merge_shard_reductions", "moment_mean", "moment_variance", "reduce_contributions", "reduce_shifted_moments",
]
