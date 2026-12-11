"""Contracts for versioned timber/PEG feature scaling and sentinel isolation."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_ORDER: tuple[str, ...] = (
    "max_moisture_pct",
    "basic_density_g_cm3",
    "peg_molecular_weight",
    "bath_temp_c",
    "bath_conc_pct",
    "soak_duration_h",
    "chloride_ppm",
)


@dataclass(frozen=True)
class PolymerNormProfile:
    """Version-locked scaling parameters for waterlogged timber and PEG bath features."""

    rule_epoch: str
    feature_order: tuple[str, ...]
    means: dict[str, float]
    scales: dict[str, float]
    sentinels: tuple[float, ...] = (-999.0, -9999.0, -1.0)
    zero_var_eps: float = 1e-12
    extreme_threshold: float = 1e9
    max_abs_scaled: float = 12.0

    def mean_for(self, feature_name: str) -> float:
        return self.means.get(feature_name, 0.0)

    def scale_for(self, feature_name: str) -> float:
        return self.scales.get(feature_name, 1.0)


@dataclass(frozen=True)
class NormalizedTimberVector:
    """Normalized feature representation with per-feature missing and extreme flags."""

    canonical_key: tuple[str, str, str]
    specimen_id: str
    plan_code: str
    tank_slot: str
    shard_id: str
    rule_epoch: str
    active_mask: bool
    features: tuple[float, ...]
    missing_flags: tuple[bool, ...]
    extreme_flags: tuple[bool, ...]
    target_retention: float
    is_keel_hardwood: bool
    thickness_mm: float
    raw_moisture_pct: float | None
    raw_density_g_cm3: float | None
    raw_bath_temp_c: float | None
    raw_bath_conc_pct: float | None
    raw_chloride_ppm: float | None

    @property
    def missing_count(self) -> int:
        return sum(1 for flag in self.missing_flags if flag)

    @property
    def extreme_count(self) -> int:
        return sum(1 for flag in self.extreme_flags if flag)


@dataclass(frozen=True)
class PolymerNormReport:
    """Diagnostic counters for one normalization pass."""

    rule_epoch: str
    total_vectors: int
    active_vectors: int
    sentinel_replacements: int
    extreme_compressions: int
    zero_variance_guarded: int
