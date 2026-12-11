"""Contracts for rule-epoch-locked PEG consolidation plan ranking and gradient stepping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class RuleEpochMismatchError(ValueError):
    """Raised when strict rule-epoch lock blocks mixed-generation gradient accumulation."""


@dataclass(frozen=True)
class RankerConfig:
    """Hyperparameters and initial weights bound to a specific consolidation rule epoch."""

    rule_epoch: str
    initial_weights: tuple[float, ...]
    learning_rate: float = 0.08
    l2_penalty: float = 0.015
    max_grad_norm: float = 1.5
    score_tie_epsilon: float = 1e-12


@dataclass(frozen=True)
class RankedPlanItem:
    """One ranked PEG consolidation plan for a hull timber specimen."""

    rank: int
    specimen_id: str
    plan_code: str
    tank_slot: str
    shard_id: str
    rule_epoch: str
    raw_score: float
    predicted_retention: float
    gate_status: str
    gate_weight: float
    is_protected_keel: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "specimen_id": self.specimen_id,
            "plan_code": self.plan_code,
            "tank_slot": self.tank_slot,
            "shard_id": self.shard_id,
            "rule_epoch": self.rule_epoch,
            "raw_score": round(self.raw_score, 12),
            "predicted_retention": round(self.predicted_retention, 12),
            "gate_status": self.gate_status,
            "gate_weight": round(self.gate_weight, 8),
            "is_protected_keel": self.is_protected_keel,
        }


@dataclass(frozen=True)
class RankerStepResult:
    """Complete result of finalizing one accumulated gradient step."""

    rule_epoch: str
    step_index: int
    active_count: int
    total_weight: float
    mean_loss: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    epoch_reset_count: int
    previous_weights: tuple[float, ...]
    updated_weights: tuple[float, ...]
    mean_gradients: tuple[float, ...]
    reduction_digest: str
    score_mean: float
    score_variance: float
