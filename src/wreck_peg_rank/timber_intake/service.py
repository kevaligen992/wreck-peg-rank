"""Batch intake validation, window clipping, padding masking, and canonical slicing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from .contracts import BatchPartition, DesaltWindow, IntakeSummary, MaskedTimberRecord, TimberPlanRecord

_CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


def default_desalt_window(config_path: Path | None = None) -> DesaltWindow:
    """Load default post-desalination soaking time boundaries from timber_limits.json."""
    path = config_path or (_CONFIG_DIR / "timber_limits.json")
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        start_h = float(data.get("desalt_window_default_start_h", 24.0))
        end_h = float(data.get("desalt_window_default_end_h", 720.0))
        if end_h > start_h:
            return DesaltWindow(start_h=start_h, end_h=end_h)
    return DesaltWindow(start_h=24.0, end_h=720.0)


def build_canonical_key(record: TimberPlanRecord) -> tuple[str, str, str]:
    """Build stable sorting key across specimen, PEG plan, and tank slot."""
    return (record.specimen_id.strip(), record.plan_code.strip(), record.tank_slot.strip())


def _to_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def parse_timber_records(
    raw_items: Iterable[TimberPlanRecord | dict[str, Any]],
    default_rule_epoch: str = "peg-v2.1",
    default_shard_id: str = "shard-default",
) -> list[TimberPlanRecord]:
    """Convert raw payload dictionaries or record instances into TimberPlanRecord objects."""
    records: list[TimberPlanRecord] = []
    for item in raw_items:
        if isinstance(item, TimberPlanRecord):
            records.append(item)
            continue
        if not isinstance(item, dict):
            raise TypeError(f"Expected TimberPlanRecord or dict, got {type(item).__name__}")
        records.append(TimberPlanRecord(
            specimen_id=str(item.get("specimen_id", "")),
            plan_code=str(item.get("plan_code", "")),
            tank_slot=str(item.get("tank_slot", "")),
            desalt_hours=_to_float(item.get("desalt_hours"), -1.0),
            max_moisture_pct=_to_optional_float(item.get("max_moisture_pct")),
            basic_density_g_cm3=_to_optional_float(item.get("basic_density_g_cm3")),
            peg_molecular_weight=_to_optional_float(item.get("peg_molecular_weight")),
            bath_temp_c=_to_optional_float(item.get("bath_temp_c")),
            bath_conc_pct=_to_optional_float(item.get("bath_conc_pct")),
            soak_duration_h=_to_optional_float(item.get("soak_duration_h")),
            chloride_ppm=_to_optional_float(item.get("chloride_ppm")),
            volume_dm3=_to_float(item.get("volume_dm3"), 12.0),
            thickness_mm=_to_float(item.get("thickness_mm"), 65.0),
            is_keel_hardwood=bool(item.get("is_keel_hardwood", False)),
            is_padding=bool(item.get("is_padding", False)),
            target_retention=max(0.0, min(1.0, _to_float(item.get("target_retention"), 0.75))),
            rule_epoch=str(item.get("rule_epoch") or default_rule_epoch),
            shard_id=str(item.get("shard_id") or default_shard_id),
            metadata=dict(item.get("metadata") or {}),
        ))
    return records


def _screen_single_record(record: TimberPlanRecord, window: DesaltWindow) -> tuple[bool, str]:
    if record.is_padding:
        return False, "padding_slot"
    key = build_canonical_key(record)
    if not key[0] or not key[1] or not key[2]:
        return False, "empty_slot_key"
    if not math.isfinite(record.volume_dm3) or record.volume_dm3 <= 0.0:
        return False, "non_positive_volume"
    if not math.isfinite(record.desalt_hours) or not window.contains(record.desalt_hours):
        return False, "outside_desalt_window"
    return True, "active"


def clip_and_mask_batch(
    records: Sequence[TimberPlanRecord],
    window: DesaltWindow | None = None,
    keep_masked: bool = True,
) -> tuple[list[MaskedTimberRecord], IntakeSummary]:
    """Screen records against post-desalination window, padding slots, and duplicate keys."""
    active_window = window or default_desalt_window()
    if active_window.end_h <= active_window.start_h:
        raise ValueError("DesaltWindow end_h must exceed start_h")

    indexed = sorted(
        ((build_canonical_key(rec), idx, rec) for idx, rec in enumerate(records)),
        key=lambda item: (item[0], item[2].shard_id, item[1]),
    )
    seen_active: set[tuple[str, str, str]] = set()
    screened: list[MaskedTimberRecord] = []
    counts = {"active": 0, "padding": 0, "window": 0, "invalid": 0, "dup": 0}

    for key, _, rec in indexed:
        is_valid, reason = _screen_single_record(rec, active_window)
        if not is_valid:
            bucket = "padding" if reason == "padding_slot" else ("window" if reason == "outside_desalt_window" else "invalid")
            counts[bucket] += 1
            if keep_masked:
                screened.append(MaskedTimberRecord(rec, key, False, reason))
            continue
        if key in seen_active:
            counts["dup"] += 1
            if keep_masked:
                screened.append(MaskedTimberRecord(rec, key, False, "duplicate_canonical_key"))
            continue
        seen_active.add(key)
        counts["active"] += 1
        screened.append(MaskedTimberRecord(rec, key, True, "active"))

    summary = IntakeSummary(
        total_received=len(records),
        active_count=counts["active"],
        padding_masked=counts["padding"],
        window_clipped=counts["window"],
        invalid_slot_masked=counts["invalid"],
        duplicate_key_dropped=counts["dup"],
    )
    return screened, summary


def slice_micro_batches(
    masked_records: Sequence[MaskedTimberRecord],
    batch_size: int,
    active_only: bool = True,
) -> list[BatchPartition]:
    """Partition canonically ordered records into deterministic micro-batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    ordered = sorted(
        (item for item in masked_records if (item.active_mask or not active_only)),
        key=lambda item: (item.canonical_key, item.record.shard_id, not item.active_mask),
    )
    if not ordered:
        return []
    chunks = [tuple(ordered[i : i + batch_size]) for i in range(0, len(ordered), batch_size)]
    total = len(chunks)
    return [
        BatchPartition(
            partition_index=idx,
            total_partitions=total,
            records=chunk,
            active_count=sum(1 for r in chunk if r.active_mask),
            shard_ids=tuple(sorted({r.record.shard_id for r in chunk if r.active_mask})),
        )
        for idx, chunk in enumerate(chunks)
    ]
