"""Contracts for fixed-point integer shard reduction and shifted-anchor second moments."""

from __future__ import annotations

from dataclasses import dataclass

FIXED_POINT_SCALE: int = 10**15


@dataclass(frozen=True)
class GradientContribution:
    """Per-record weighted gradient and loss contribution ready for integer accumulation."""

    canonical_key: tuple[str, str, str]
    shard_id: str
    rule_epoch: str
    gate_weight: float
    loss_value: float
    score_value: float
    grad_vector: tuple[float, ...]


@dataclass(frozen=True)
class ShiftedMomentState:
    """Anchor-shifted first and second moment accumulator using scaled integer sums."""

    count: int
    anchor: float
    sum_delta_fp: int
    sum_sq_delta_fp: int
    scale: int = FIXED_POINT_SCALE


@dataclass(frozen=True)
class ShardReduction:
    """Order-invariant reduction payload across one or more conservation tank shards."""

    rule_epoch: str
    feature_dim: int
    active_count: int
    weight_sum_fp: int
    loss_sum_fp: int
    grad_sums_fp: tuple[int, ...]
    score_moments: ShiftedMomentState
    shard_ids: tuple[str, ...]
    canonical_digest: str
    scale: int = FIXED_POINT_SCALE

    @property
    def total_weight(self) -> float:
        return self.weight_sum_fp / self.scale

    @property
    def mean_loss(self) -> float:
        if self.weight_sum_fp <= 0:
            return 0.0
        return self.loss_sum_fp / self.weight_sum_fp

    def mean_gradients(self) -> tuple[float, ...]:
        if self.weight_sum_fp <= 0:
            return tuple(0.0 for _ in range(self.feature_dim))
        return tuple(g_fp / self.weight_sum_fp for g_fp in self.grad_sums_fp)
