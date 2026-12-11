"""Contracts for timber decay gating, drift quarantine, and keel long-tail protection."""

from __future__ import annotations

from dataclasses import dataclass

from wreck_peg_rank.polymer_norm.contracts import NormalizedTimberVector


@dataclass(frozen=True)
class DecayGatePolicy:
    """Physical safety boundaries and long-tail heritage protection thresholds."""

    moisture_min_pct: float = 40.0
    moisture_max_pct: float = 750.0
    basic_density_min_g_cm3: float = 0.06
    basic_density_max_g_cm3: float = 1.15
    bath_temp_min_c: float = 15.0
    bath_temp_max_c: float = 75.0
    bath_conc_min_pct: float = 2.0
    bath_conc_max_pct: float = 70.0
    chloride_max_ppm: float = 1200.0
    keel_thickness_threshold_mm: float = 180.0
    outlier_z_threshold: float = 4.2
    damped_outlier_weight: float = 0.05
    keel_long_tail_floor_weight: float = 0.85
    max_missing_features: int = 3


@dataclass(frozen=True)
class GatedTimberVector:
    """Normalized timber vector paired with its gating decision and sample weight."""

    vector: NormalizedTimberVector
    gate_status: str
    gate_weight: float
    is_protected_keel: bool
    reason: str
    z_norm: float

    @property
    def active_for_reduction(self) -> bool:
        return self.vector.active_mask and self.gate_weight > 0.0

    @property
    def canonical_key(self) -> tuple[str, str, str]:
        return self.vector.canonical_key


@dataclass(frozen=True)
class DecayGateReport:
    """Summary counts from one decay-gate screening pass."""

    total_evaluated: int
    passed_count: int
    damped_outlier_count: int
    quarantined_count: int
    keel_protected_count: int
    masked_skipped_count: int
