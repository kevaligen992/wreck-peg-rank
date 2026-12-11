"""Data contracts for shipwreck timber specimens and PEG consolidation candidates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DesaltWindow:
    """Half-open post-desalination soaking window [start_h, end_h)."""

    start_h: float = 24.0
    end_h: float = 720.0

    def contains(self, desalt_hours: float) -> bool:
        return self.start_h <= desalt_hours < self.end_h


@dataclass(frozen=True)
class TimberPlanRecord:
    """One candidate PEG consolidation treatment for a waterlogged hull timber specimen."""

    specimen_id: str
    plan_code: str
    tank_slot: str
    desalt_hours: float
    max_moisture_pct: float | None
    basic_density_g_cm3: float | None
    peg_molecular_weight: float | None
    bath_temp_c: float | None
    bath_conc_pct: float | None
    soak_duration_h: float | None
    chloride_ppm: float | None
    volume_dm3: float = 12.0
    thickness_mm: float = 65.0
    is_keel_hardwood: bool = False
    is_padding: bool = False
    target_retention: float = 0.75
    rule_epoch: str = "peg-v2.1"
    shard_id: str = "shard-default"
    metadata: dict[str, Any] = field(default_factory=dict)

    def canonical_key(self) -> tuple[str, str, str]:
        return (
            self.specimen_id.strip(),
            self.plan_code.strip(),
            self.tank_slot.strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "specimen_id": self.specimen_id,
            "plan_code": self.plan_code,
            "tank_slot": self.tank_slot,
            "desalt_hours": self.desalt_hours,
            "max_moisture_pct": self.max_moisture_pct,
            "basic_density_g_cm3": self.basic_density_g_cm3,
            "peg_molecular_weight": self.peg_molecular_weight,
            "bath_temp_c": self.bath_temp_c,
            "bath_conc_pct": self.bath_conc_pct,
            "soak_duration_h": self.soak_duration_h,
            "chloride_ppm": self.chloride_ppm,
            "volume_dm3": self.volume_dm3,
            "thickness_mm": self.thickness_mm,
            "is_keel_hardwood": self.is_keel_hardwood,
            "is_padding": self.is_padding,
            "target_retention": self.target_retention,
            "rule_epoch": self.rule_epoch,
            "shard_id": self.shard_id,
        }


@dataclass(frozen=True)
class MaskedTimberRecord:
    """Intake-screened candidate record with explicit active mask and rejection code."""

    record: TimberPlanRecord
    canonical_key: tuple[str, str, str]
    active_mask: bool
    mask_reason: str = "active"


@dataclass(frozen=True)
class IntakeSummary:
    """Accounting summary for one intake screening pass."""

    total_received: int
    active_count: int
    padding_masked: int
    window_clipped: int
    invalid_slot_masked: int
    duplicate_key_dropped: int


@dataclass(frozen=True)
class BatchPartition:
    """One deterministic micro-batch slice produced after canonical key ordering."""

    partition_index: int
    total_partitions: int
    records: tuple[MaskedTimberRecord, ...]
    active_count: int
    shard_ids: tuple[str, ...]
