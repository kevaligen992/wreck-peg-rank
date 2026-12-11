"""Ranking consistency reconciliation, five-state equivalence verification, and O(N) benchmarks."""

from .contracts import BenchmarkPoint, BenchmarkReport, FiveStateAuditReport, RankConsistencyReport
from .service import (
    compare_rankings,
    generate_synthetic_specimens,
    run_linear_benchmark,
    run_multi_slot_recovery_benchmark,
    verify_five_state_equivalence,
)

__all__ = [
    "BenchmarkPoint", "BenchmarkReport", "FiveStateAuditReport", "RankConsistencyReport",
    "compare_rankings", "generate_synthetic_specimens", "run_linear_benchmark",
    "run_multi_slot_recovery_benchmark", "verify_five_state_equivalence",
]
