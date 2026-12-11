"""Contracts for pre/post ranking reconciliation, five-state audits, and O(N) benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RankConsistencyReport:
    """Reconciliation metrics between two ranked PEG plan lists."""

    total_compared: int
    exact_order_match: bool
    top_k_checked: int
    top_k_agreement: float
    pairwise_inversions: int
    max_score_residual: float
    mean_score_residual: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_compared": self.total_compared,
            "exact_order_match": self.exact_order_match,
            "top_k_checked": self.top_k_checked,
            "top_k_agreement": round(self.top_k_agreement, 6),
            "pairwise_inversions": self.pairwise_inversions,
            "max_score_residual": self.max_score_residual,
            "mean_score_residual": self.mean_score_residual,
        }


@dataclass(frozen=True)
class FiveStateAuditReport:
    """Equivalence check across single, micro-batch, full-batch, shuffled, and sharded modes."""

    rule_epoch: str
    active_count: int
    equivalent: bool
    max_weight_diff: float
    max_grad_diff: float
    max_score_diff: float
    all_orders_identical: bool
    digests_by_mode: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "active_count": self.active_count,
            "equivalent": self.equivalent,
            "max_weight_diff": self.max_weight_diff,
            "max_grad_diff": self.max_grad_diff,
            "max_score_diff": self.max_score_diff,
            "all_orders_identical": self.all_orders_identical,
            "digests_by_mode": dict(self.digests_by_mode),
        }


@dataclass(frozen=True)
class BenchmarkPoint:
    """Timing and memory metrics for one specimen count scale."""

    specimens: int
    batch_size: int
    elapsed_ms: float
    throughput_per_sec: float
    p95_ms: float
    peak_kb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "specimens": self.specimens,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_per_sec": round(self.throughput_per_sec, 1),
            "p95_ms": round(self.p95_ms, 3),
            "peak_kb": round(self.peak_kb, 2),
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Scaling benchmark summary verifying linear throughput and bounded memory."""

    points: tuple[BenchmarkPoint, ...]
    scaling_ratio: float
    linear_ok: bool

    def to_dict(self) -> dict[str, Any]:
        latest = self.points[-1]
        return {
            "specimens": latest.specimens,
            "batch_size": latest.batch_size,
            "throughput_per_sec": round(latest.throughput_per_sec, 1),
            "p95_ms": round(latest.p95_ms, 3),
            "peak_kb": round(latest.peak_kb, 2),
            "scaling_ratio": round(self.scaling_ratio, 3),
            "linear_ok": self.linear_ok,
            "points": [pt.to_dict() for pt in self.points],
        }
