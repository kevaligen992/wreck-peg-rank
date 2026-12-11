"""Order-invariant multi-tank reduction via canonical sorting and 10^15 fixed-point integers."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Sequence

from .contracts import FIXED_POINT_SCALE, GradientContribution, ShardReduction, ShiftedMomentState


def float_to_fixed_point(value: float, scale: int = FIXED_POINT_SCALE) -> int:
    """Convert a finite float to a scaled arbitrary-precision integer deterministically."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value cannot enter fixed-point reducer: {value}")
    dec = Decimal.from_float(value) * Decimal(scale)
    return int(dec.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))


def fixed_point_to_float(fp_value: int, scale: int = FIXED_POINT_SCALE) -> float:
    return fp_value / scale


def empty_moment_state(scale: int = FIXED_POINT_SCALE) -> ShiftedMomentState:
    return ShiftedMomentState(count=0, anchor=0.0, sum_delta_fp=0, sum_sq_delta_fp=0, scale=scale)


def reduce_shifted_moments(values: Sequence[float], scale: int = FIXED_POINT_SCALE) -> ShiftedMomentState:
    """Compute anchor-shifted first and second moments immune to 1e9+delta cancellation."""
    clean = [float(v) for v in values if math.isfinite(v)]
    if not clean:
        return empty_moment_state(scale=scale)
    anchor = min(clean)
    sum_delta_fp = 0
    sum_sq_delta_fp = 0
    for val in sorted(clean):
        delta = val - anchor
        sum_delta_fp += float_to_fixed_point(delta, scale)
        sum_sq_delta_fp += float_to_fixed_point(delta * delta, scale)
    return ShiftedMomentState(len(clean), anchor, sum_delta_fp, sum_sq_delta_fp, scale)


def _reanchor_moment(state: ShiftedMomentState, target_anchor: float) -> tuple[int, int]:
    if state.count == 0 or state.anchor == target_anchor:
        return state.sum_delta_fp, state.sum_sq_delta_fp
    shift = Decimal.from_float(state.anchor - target_anchor)
    scale_dec = Decimal(state.scale)
    s_dec = Decimal(state.sum_delta_fp) / scale_dec
    q_dec = Decimal(state.sum_sq_delta_fp) / scale_dec
    n_dec = Decimal(state.count)
    new_s = s_dec + n_dec * shift
    new_q = q_dec + Decimal(2) * shift * s_dec + n_dec * shift * shift
    return (
        int((new_s * scale_dec).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN)),
        int((new_q * scale_dec).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN)),
    )


def merge_moment_states(left: ShiftedMomentState, right: ShiftedMomentState) -> ShiftedMomentState:
    """Commutatively and associatively combine two shifted-anchor moment states."""
    if left.scale != right.scale:
        raise ValueError("Cannot merge ShiftedMomentState with mismatched fixed-point scales")
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    new_anchor = min(left.anchor, right.anchor)
    ls, lq = _reanchor_moment(left, new_anchor)
    rs, rq = _reanchor_moment(right, new_anchor)
    return ShiftedMomentState(left.count + right.count, new_anchor, ls + rs, lq + rq, left.scale)


def moment_mean(state: ShiftedMomentState) -> float:
    if state.count == 0:
        return 0.0
    delta_mean = Decimal(state.sum_delta_fp) / (Decimal(state.scale) * Decimal(state.count))
    return float(Decimal.from_float(state.anchor) + delta_mean)


def moment_variance(state: ShiftedMomentState, ddof: int = 0) -> float:
    denom = state.count - ddof
    if denom <= 0:
        return 0.0
    scale_dec = Decimal(state.scale)
    s_dec = Decimal(state.sum_delta_fp) / scale_dec
    q_dec = Decimal(state.sum_sq_delta_fp) / scale_dec
    centered_sq = q_dec - (s_dec * s_dec) / Decimal(state.count)
    return 0.0 if centered_sq < Decimal("0") else float(centered_sq / Decimal(denom))


def empty_reduction(rule_epoch: str, feature_dim: int, scale: int = FIXED_POINT_SCALE) -> ShardReduction:
    digest = hashlib.sha256(f"{rule_epoch}:empty:{feature_dim}".encode("utf-8")).hexdigest()[:16]
    return ShardReduction(
        rule_epoch, feature_dim, 0, 0, 0, tuple(0 for _ in range(feature_dim)),
        empty_moment_state(scale), (), digest, scale,
    )


def _digest_reduction(
    rule_epoch: str, active_count: int, weight_sum_fp: int, loss_sum_fp: int,
    grad_sums_fp: tuple[int, ...], shard_ids: tuple[str, ...],
) -> str:
    payload = "|".join([
        rule_epoch, str(active_count), str(weight_sum_fp), str(loss_sum_fp),
        ",".join(str(g) for g in grad_sums_fp), ",".join(shard_ids),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def reduce_contributions(
    contributions: Sequence[GradientContribution],
    rule_epoch: str,
    feature_dim: int,
    scale: int = FIXED_POINT_SCALE,
) -> ShardReduction:
    """Canonically sort and accumulate gradient contributions into a ShardReduction."""
    if not contributions:
        return empty_reduction(rule_epoch, feature_dim, scale)
    ordered = sorted(contributions, key=lambda item: (item.canonical_key, item.shard_id))
    grad_acc = [0] * feature_dim
    weight_sum_fp = loss_sum_fp = active_count = 0
    scores: list[float] = []
    shard_set: set[str] = set()

    for item in ordered:
        if item.rule_epoch != rule_epoch:
            raise ValueError(f"Epoch mismatch inside bath_combiner: expected {rule_epoch}, got {item.rule_epoch}")
        if len(item.grad_vector) != feature_dim:
            raise ValueError(f"Gradient dimension mismatch: expected {feature_dim}, got {len(item.grad_vector)}")
        if item.gate_weight <= 0.0:
            continue
        active_count += 1
        shard_set.add(item.shard_id)
        weight_sum_fp += float_to_fixed_point(item.gate_weight, scale)
        loss_sum_fp += float_to_fixed_point(item.loss_value, scale)
        scores.append(item.score_value)
        for idx, g_val in enumerate(item.grad_vector):
            grad_acc[idx] += float_to_fixed_point(g_val, scale)

    grad_tuple = tuple(grad_acc)
    shard_ids = tuple(sorted(shard_set))
    digest = _digest_reduction(rule_epoch, active_count, weight_sum_fp, loss_sum_fp, grad_tuple, shard_ids)
    return ShardReduction(
        rule_epoch, feature_dim, active_count, weight_sum_fp, loss_sum_fp,
        grad_tuple, reduce_shifted_moments(scores, scale), shard_ids, digest, scale,
    )


def merge_shard_reductions(reductions: Sequence[ShardReduction]) -> ShardReduction:
    """Fold multiple tank shard reductions in an associative, order-invariant manner."""
    if not reductions:
        raise ValueError("Cannot merge an empty sequence of ShardReduction objects")
    first = reductions[0]
    rule_epoch, feature_dim, scale = first.rule_epoch, first.feature_dim, first.scale
    active_count = weight_sum_fp = loss_sum_fp = 0
    grad_acc = [0] * feature_dim
    moment_state = empty_moment_state(scale)
    shard_set: set[str] = set()

    for red in reductions:
        if red.rule_epoch != rule_epoch:
            raise ValueError(f"Cannot merge shards across rule epochs: {rule_epoch} vs {red.rule_epoch}")
        if red.feature_dim != feature_dim or red.scale != scale:
            raise ValueError("Cannot merge shards with incompatible dimension or scale")
        active_count += red.active_count
        weight_sum_fp += red.weight_sum_fp
        loss_sum_fp += red.loss_sum_fp
        for idx in range(feature_dim):
            grad_acc[idx] += red.grad_sums_fp[idx]
        moment_state = merge_moment_states(moment_state, red.score_moments)
        shard_set.update(red.shard_ids)

    grad_tuple = tuple(grad_acc)
    shard_ids = tuple(sorted(shard_set))
    digest = _digest_reduction(rule_epoch, active_count, weight_sum_fp, loss_sum_fp, grad_tuple, shard_ids)
    return ShardReduction(
        rule_epoch, feature_dim, active_count, weight_sum_fp, loss_sum_fp,
        grad_tuple, moment_state, shard_ids, digest, scale,
    )
