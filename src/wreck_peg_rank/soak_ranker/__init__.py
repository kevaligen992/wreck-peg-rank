"""Rule-epoch-locked PEG plan ranking, regularized micro-batch accumulation, and stepping."""

from .contracts import RankedPlanItem, RankerConfig, RankerStepResult, RuleEpochMismatchError
from .service import (
    SoakRankerAccumulator,
    build_plan_contributions,
    load_ranker_config,
    rank_gated_vectors,
    score_single_vector,
    stable_sigmoid,
)

__all__ = [
    "RankedPlanItem", "RankerConfig", "RankerStepResult", "RuleEpochMismatchError",
    "SoakRankerAccumulator", "build_plan_contributions", "load_ranker_config",
    "rank_gated_vectors", "score_single_vector", "stable_sigmoid",
]
