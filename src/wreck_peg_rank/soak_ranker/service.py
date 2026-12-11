"""Rule-epoch-locked PEG ranking scorer, gradient accumulator, and clipped parameter stepper."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from wreck_peg_rank.bath_combiner.contracts import FIXED_POINT_SCALE, GradientContribution, ShardReduction
from wreck_peg_rank.bath_combiner.service import (
    empty_reduction,
    merge_shard_reductions,
    moment_mean,
    moment_variance,
    reduce_contributions,
)
from wreck_peg_rank.decay_gate.contracts import GatedTimberVector

from .contracts import RankedPlanItem, RankerConfig, RankerStepResult, RuleEpochMismatchError

_CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"
_TIE_QUANTUM = 1e-12


def load_ranker_config(rule_epoch: str = "peg-v2.1") -> RankerConfig:
    """Load epoch-locked ranking hyperparameters and initial weights from peg_grades.json."""
    path = _CONFIG_DIR / "peg_grades.json"
    if path.is_file():
        profiles = json.loads(path.read_text(encoding="utf-8")).get("epoch_profiles", {})
        if rule_epoch in profiles:
            body = profiles[rule_epoch]
            return RankerConfig(
                rule_epoch=rule_epoch,
                initial_weights=tuple(float(w) for w in body["initial_weights"]),
                learning_rate=float(body.get("learning_rate", 0.08)),
                l2_penalty=float(body.get("l2_penalty", 0.015)),
                max_grad_norm=float(body.get("max_grad_norm", 1.5)),
            )
    if rule_epoch == "peg-v2.1":
        return RankerConfig("peg-v2.1", (0.35, -0.28, 0.22, 0.18, 0.31, 0.16, -0.24))
    raise KeyError(f"Unknown ranker rule epoch: {rule_epoch}")


def stable_sigmoid(logit: float) -> float:
    """Evaluate logistic activation without overflow on large positive or negative logits."""
    if logit >= 0.0:
        return 1.0 if logit > 60.0 else 1.0 / (1.0 + math.exp(-logit))
    if logit < -60.0:
        return 0.0
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


def score_single_vector(features: Sequence[float], weights: Sequence[float]) -> tuple[float, float]:
    """Compute raw linear preference score and predicted retention probability."""
    if len(features) != len(weights):
        raise ValueError(f"Dimension mismatch: {len(features)} features vs {len(weights)} weights")
    raw_score = sum(w * x for w, x in zip(weights, features))
    return raw_score, stable_sigmoid(raw_score)


def build_plan_contributions(
    gated_vectors: Sequence[GatedTimberVector],
    weights: Sequence[float],
    rule_epoch: str,
) -> list[GradientContribution]:
    """Build per-candidate weighted ranking gradient contributions against frozen epoch weights."""
    contributions: list[GradientContribution] = []
    for item in gated_vectors:
        if not item.active_for_reduction:
            continue
        vec = item.vector
        if vec.rule_epoch != rule_epoch:
            raise RuleEpochMismatchError(f"Candidate {vec.specimen_id}/{vec.plan_code} bound to {vec.rule_epoch}, expected {rule_epoch}")
        raw_score, pred = score_single_vector(vec.features, weights)
        residual = pred - vec.target_retention
        contributions.append(GradientContribution(
            canonical_key=vec.canonical_key,
            shard_id=vec.shard_id,
            rule_epoch=rule_epoch,
            gate_weight=item.gate_weight,
            loss_value=item.gate_weight * 0.5 * residual * residual,
            score_value=raw_score,
            grad_vector=tuple(item.gate_weight * residual * x for x in vec.features),
        ))
    return contributions


def rank_gated_vectors(
    gated_vectors: Sequence[GatedTimberVector],
    weights: Sequence[float],
    rule_epoch: str,
    tie_epsilon: float = _TIE_QUANTUM,
) -> list[RankedPlanItem]:
    """Rank all active non-quarantined PEG plans with deterministic tie-breaking."""
    scored: list[tuple[int, str, str, str, float, float, GatedTimberVector]] = []
    inv_eps = 1.0 / max(tie_epsilon, 1e-15)
    for item in gated_vectors:
        if not item.active_for_reduction:
            continue
        vec = item.vector
        raw_score, pred = score_single_vector(vec.features, weights)
        scored.append((-int(round(raw_score * inv_eps)), vec.plan_code, vec.specimen_id, vec.tank_slot, raw_score, pred, item))

    scored.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    return [
        RankedPlanItem(
            rank=idx,
            specimen_id=row[6].vector.specimen_id,
            plan_code=row[6].vector.plan_code,
            tank_slot=row[6].vector.tank_slot,
            shard_id=row[6].vector.shard_id,
            rule_epoch=rule_epoch,
            raw_score=row[4],
            predicted_retention=row[5],
            gate_status=row[6].gate_status,
            gate_weight=row[6].gate_weight,
            is_protected_keel=row[6].is_protected_keel,
        )
        for idx, row in enumerate(scored, start=1)
    ]


class SoakRankerAccumulator:
    """Stateful micro-batch gradient accumulator with epoch-lock reset and clipped stepping."""

    def __init__(
        self,
        config: RankerConfig,
        initial_weights: Sequence[float] | None = None,
        strict_epoch_lock: bool = False,
    ) -> None:
        self.config = config
        self.strict_epoch_lock = strict_epoch_lock
        base_weights = tuple(float(w) for w in (initial_weights or config.initial_weights))
        if not base_weights:
            raise ValueError("Ranker weights must be non-empty")
        self._weights: tuple[float, ...] = base_weights
        self._step_index = 0
        self._epoch_reset_count = 0
        self._pending = empty_reduction(config.rule_epoch, len(base_weights), FIXED_POINT_SCALE)

    @property
    def rule_epoch(self) -> str:
        return self.config.rule_epoch

    @property
    def weights(self) -> tuple[float, ...]:
        return self._weights

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def epoch_reset_count(self) -> int:
        return self._epoch_reset_count

    @property
    def pending_reduction(self) -> ShardReduction:
        return self._pending

    def reset_accumulator(self) -> None:
        self._pending = empty_reduction(self.config.rule_epoch, len(self._weights), FIXED_POINT_SCALE)

    def switch_rule_epoch(self, new_config: RankerConfig, new_weights: Sequence[float] | None = None) -> int:
        """Switch to a new rule generation, flushing any stale pending gradients cleanly."""
        if new_config.rule_epoch == self.config.rule_epoch:
            return self._epoch_reset_count
        self.config = new_config
        self._weights = tuple(float(w) for w in (new_weights or new_config.initial_weights))
        self._epoch_reset_count += 1
        self.reset_accumulator()
        return self._epoch_reset_count

    def accumulate_micro_batch(
        self,
        gated_vectors: Sequence[GatedTimberVector],
        incoming_epoch: str | None = None,
        new_config: RankerConfig | None = None,
    ) -> ShardReduction:
        """Accumulate one micro-batch into the fixed-point reduction buffer."""
        active_epochs = {item.vector.rule_epoch for item in gated_vectors if item.active_for_reduction}
        if len(active_epochs) > 1:
            raise RuleEpochMismatchError(f"Single micro-batch mixes multiple rule epochs: {sorted(active_epochs)}")
        target_epoch = incoming_epoch or (next(iter(active_epochs)) if active_epochs else self.rule_epoch)
        if target_epoch != self.rule_epoch:
            if self.strict_epoch_lock:
                raise RuleEpochMismatchError(f"Rule epoch lock active ({self.rule_epoch}); rejected batch for {target_epoch}")
            self.switch_rule_epoch(new_config or load_ranker_config(target_epoch))

        contribs = build_plan_contributions(gated_vectors, self._weights, self.rule_epoch)
        micro_red = reduce_contributions(contribs, self.rule_epoch, len(self._weights), FIXED_POINT_SCALE)
        self._pending = merge_shard_reductions([self._pending, micro_red])
        return micro_red

    def absorb_shard_reduction(self, shard_reduction: ShardReduction) -> None:
        if shard_reduction.rule_epoch != self.rule_epoch:
            raise RuleEpochMismatchError(f"Shard reduction epoch {shard_reduction.rule_epoch} != active {self.rule_epoch}")
        self._pending = merge_shard_reductions([self._pending, shard_reduction])

    def finalize_step(self) -> RankerStepResult:
        """Apply L2 regularization, gradient norm clipping, and parameter update, then reset."""
        reduction = self._pending
        prev_weights = self._weights
        if reduction.active_count == 0 or reduction.weight_sum_fp <= 0:
            self.reset_accumulator()
            return RankerStepResult(
                self.rule_epoch, self._step_index, 0, 0.0, 0.0, 0.0, 0.0, False,
                self._epoch_reset_count, prev_weights, prev_weights,
                tuple(0.0 for _ in prev_weights), reduction.canonical_digest, 0.0, 0.0,
            )

        reg_grads = tuple(g + self.config.l2_penalty * w for g, w in zip(reduction.mean_gradients(), prev_weights))
        raw_norm = math.sqrt(sum(g * g for g in reg_grads))
        was_clipped = raw_norm > self.config.max_grad_norm and raw_norm > 0.0
        if was_clipped:
            clip_scale = self.config.max_grad_norm / raw_norm
            applied_grads = tuple(g * clip_scale for g in reg_grads)
            clipped_norm = self.config.max_grad_norm
        else:
            applied_grads, clipped_norm = reg_grads, raw_norm

        updated = tuple(w - self.config.learning_rate * g for w, g in zip(prev_weights, applied_grads))
        self._weights = updated
        self._step_index += 1
        self.reset_accumulator()
        return RankerStepResult(
            self.rule_epoch, self._step_index, reduction.active_count, reduction.total_weight,
            reduction.mean_loss, raw_norm, clipped_norm, was_clipped, self._epoch_reset_count,
            prev_weights, updated, applied_grads, reduction.canonical_digest,
            moment_mean(reduction.score_moments), moment_variance(reduction.score_moments),
        )
