"""Physical safety adjudication, outlier damping, and ancient keel hardwood preservation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from wreck_peg_rank.polymer_norm.contracts import NormalizedTimberVector

from .contracts import DecayGatePolicy, DecayGateReport, GatedTimberVector

_CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


def default_decay_gate_policy(config_path: Path | None = None) -> DecayGatePolicy:
    """Load physical safety bounds and keel preservation thresholds from config."""
    path = config_path or (_CONFIG_DIR / "timber_limits.json")
    if not path.is_file():
        return DecayGatePolicy()
    data = json.loads(path.read_text(encoding="utf-8"))
    return DecayGatePolicy(
        moisture_min_pct=float(data.get("moisture_min_pct", 40.0)),
        moisture_max_pct=float(data.get("moisture_max_pct", 750.0)),
        basic_density_min_g_cm3=float(data.get("basic_density_min_g_cm3", 0.06)),
        basic_density_max_g_cm3=float(data.get("basic_density_max_g_cm3", 1.15)),
        bath_temp_min_c=float(data.get("bath_temp_min_c", 15.0)),
        bath_temp_max_c=float(data.get("bath_temp_max_c", 75.0)),
        bath_conc_min_pct=float(data.get("bath_conc_min_pct", 2.0)),
        bath_conc_max_pct=float(data.get("bath_conc_max_pct", 70.0)),
        chloride_max_ppm=float(data.get("chloride_max_ppm", 1200.0)),
        keel_thickness_threshold_mm=float(data.get("keel_thickness_threshold_mm", 180.0)),
        outlier_z_threshold=float(data.get("outlier_z_threshold", 4.2)),
        damped_outlier_weight=float(data.get("damped_outlier_weight", 0.05)),
        keel_long_tail_floor_weight=float(data.get("keel_long_tail_floor_weight", 0.85)),
    )


def _check_physical_safety(
    vec: NormalizedTimberVector,
    policy: DecayGatePolicy,
) -> tuple[bool, str]:
    """Verify raw physical sensor measurements against shipwreck conservation safety bounds."""
    if vec.missing_count > policy.max_missing_features:
        return False, "excessive_missing_sensors"

    moisture = vec.raw_moisture_pct
    if moisture is not None and math.isfinite(moisture) and moisture not in (-999.0, -9999.0, -1.0):
        if moisture < policy.moisture_min_pct:
            return False, "moisture_below_waterlogged_floor"
        if moisture > policy.moisture_max_pct:
            return False, "severe_decay_moisture_collapse"

    density = vec.raw_density_g_cm3
    if density is not None and math.isfinite(density) and density not in (-999.0, -9999.0, -1.0):
        if density < policy.basic_density_min_g_cm3:
            return False, "cell_wall_collapse_density"
        if density > policy.basic_density_max_g_cm3:
            return False, "sensor_drift_density_exceeded"

    temp = vec.raw_bath_temp_c
    if temp is not None and math.isfinite(temp) and temp not in (-999.0, -9999.0, -1.0):
        if temp < policy.bath_temp_min_c or temp > policy.bath_temp_max_c:
            return False, "bath_temperature_out_of_bounds"

    conc = vec.raw_bath_conc_pct
    if conc is not None and math.isfinite(conc) and conc not in (-999.0, -9999.0, -1.0):
        if conc < policy.bath_conc_min_pct or conc > policy.bath_conc_max_pct:
            return False, "bath_concentration_out_of_bounds"

    chloride = vec.raw_chloride_ppm
    if chloride is not None and math.isfinite(chloride) and chloride not in (-999.0, -9999.0, -1.0):
        if chloride < 0.0 or chloride > policy.chloride_max_ppm:
            return False, "desalination_chloride_exceeded"

    return True, "physical_bounds_ok"


def _compute_feature_l2_norm(features: tuple[float, ...]) -> float:
    if not features:
        return 0.0
    max_abs = max(abs(x) for x in features)
    if max_abs == 0.0:
        return 0.0
    scaled_sum = sum((x / max_abs) ** 2 for x in features)
    return max_abs * math.sqrt(scaled_sum)


def _is_heritage_keel(vec: NormalizedTimberVector, policy: DecayGatePolicy) -> bool:
    return bool(vec.is_keel_hardwood or vec.thickness_mm >= policy.keel_thickness_threshold_mm)


def evaluate_vector_gate(
    vec: NormalizedTimberVector,
    policy: DecayGatePolicy | None = None,
) -> GatedTimberVector:
    """Adjudicate one normalized vector into passed, damped outlier, keel-protected, or quarantined."""
    active_policy = policy or default_decay_gate_policy()
    if not vec.active_mask:
        return GatedTimberVector(
            vector=vec,
            gate_status="masked",
            gate_weight=0.0,
            is_protected_keel=False,
            reason="inactive_intake_slot",
            z_norm=0.0,
        )

    z_norm = _compute_feature_l2_norm(vec.features)
    phys_ok, phys_reason = _check_physical_safety(vec, active_policy)
    keel = _is_heritage_keel(vec, active_policy)

    if not phys_ok:
        return GatedTimberVector(
            vector=vec,
            gate_status="quarantined",
            gate_weight=0.0,
            is_protected_keel=False,
            reason=phys_reason,
            z_norm=z_norm,
        )

    is_stat_outlier = z_norm > active_policy.outlier_z_threshold or vec.extreme_count > 0
    if is_stat_outlier:
        if keel:
            # Rare thick ancient keel hardwood stays protected above the long-tail weight floor.
            smooth_decay = 1.0 / (1.0 + 0.08 * max(0.0, z_norm - active_policy.outlier_z_threshold))
            weight = max(active_policy.keel_long_tail_floor_weight, min(1.0, smooth_decay))
            return GatedTimberVector(
                vector=vec,
                gate_status="keel_protected",
                gate_weight=weight,
                is_protected_keel=True,
                reason="ancient_keel_long_tail_preserved",
                z_norm=z_norm,
            )

        excess = max(0.0, z_norm - active_policy.outlier_z_threshold)
        damped = active_policy.damped_outlier_weight / (1.0 + 0.5 * excess)
        return GatedTimberVector(
            vector=vec,
            gate_status="damped_outlier",
            gate_weight=max(1e-4, damped),
            is_protected_keel=False,
            reason="statistical_drift_damped",
            z_norm=z_norm,
        )

    # Mild reliability penalty if 1-3 sensors were imputed from missing sentinels.
    miss_factor = max(0.65, 1.0 - 0.1 * vec.missing_count)
    if keel:
        miss_factor = max(miss_factor, active_policy.keel_long_tail_floor_weight)
        return GatedTimberVector(
            vector=vec,
            gate_status="keel_protected",
            gate_weight=miss_factor,
            is_protected_keel=True,
            reason="heritage_keel_priority_retained",
            z_norm=z_norm,
        )

    return GatedTimberVector(
        vector=vec,
        gate_status="passed",
        gate_weight=miss_factor,
        is_protected_keel=False,
        reason="physical_bounds_ok",
        z_norm=z_norm,
    )


def apply_decay_gate(
    vectors: Sequence[NormalizedTimberVector],
    policy: DecayGatePolicy | None = None,
) -> tuple[list[GatedTimberVector], DecayGateReport]:
    """Evaluate all vectors in canonical order and summarize gating outcomes."""
    active_policy = policy or default_decay_gate_policy()
    ordered = sorted(vectors, key=lambda v: (v.canonical_key, v.shard_id, not v.active_mask))
    gated_list: list[GatedTimberVector] = []
    passed = 0
    damped = 0
    quarantined = 0
    keel_protected = 0
    masked_skipped = 0

    for vec in ordered:
        item = evaluate_vector_gate(vec, active_policy)
        gated_list.append(item)
        if item.gate_status == "passed":
            passed += 1
        elif item.gate_status == "damped_outlier":
            damped += 1
        elif item.gate_status == "quarantined":
            quarantined += 1
        elif item.gate_status == "keel_protected":
            keel_protected += 1
        else:
            masked_skipped += 1

    report = DecayGateReport(
        total_evaluated=len(gated_list),
        passed_count=passed,
        damped_outlier_count=damped,
        quarantined_count=quarantined,
        keel_protected_count=keel_protected,
        masked_skipped_count=masked_skipped,
    )
    return gated_list, report
