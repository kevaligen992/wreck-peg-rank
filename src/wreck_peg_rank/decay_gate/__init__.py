"""Decay severity gating, sensor-drift quarantine, and keel hardwood long-tail protection."""

from .contracts import (
    DecayGatePolicy,
    DecayGateReport,
    GatedTimberVector,
)
from .service import (
    apply_decay_gate,
    default_decay_gate_policy,
    evaluate_vector_gate,
)

__all__ = [
    "DecayGatePolicy",
    "DecayGateReport",
    "GatedTimberVector",
    "apply_decay_gate",
    "default_decay_gate_policy",
    "evaluate_vector_gate",
]
