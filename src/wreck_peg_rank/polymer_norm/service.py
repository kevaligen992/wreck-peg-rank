"""Versioned feature scaling with sentinel isolation, extreme compression, and zero-var guard."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from wreck_peg_rank.timber_intake.contracts import MaskedTimberRecord

from .contracts import FEATURE_ORDER, NormalizedTimberVector, PolymerNormProfile, PolymerNormReport

_CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"
_TINY_MAGNITUDE_LIMIT = 1e-30
_FALLBACK_MEANS = {
    "max_moisture_pct": 280.0, "basic_density_g_cm3": 0.34, "peg_molecular_weight": 1600.0,
    "bath_temp_c": 42.0, "bath_conc_pct": 32.0, "soak_duration_h": 180.0, "chloride_ppm": 95.0,
}
_FALLBACK_SCALES = {
    "max_moisture_pct": 110.0, "basic_density_g_cm3": 0.14, "peg_molecular_weight": 1200.0,
    "bath_temp_c": 10.0, "bath_conc_pct": 12.0, "soak_duration_h": 72.0, "chloride_ppm": 45.0,
}


def _load_json(filename: str) -> dict:
    path = _CONFIG_DIR / filename
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def load_epoch_profiles() -> dict[str, PolymerNormProfile]:
    """Load all configured rule-epoch normalization profiles from config JSON."""
    grades_cfg = _load_json("peg_grades.json")
    limits_cfg = _load_json("timber_limits.json")
    sentinels = tuple(float(v) for v in limits_cfg.get("missing_sentinels", (-999.0, -9999.0, -1.0)))
    feature_order = tuple(grades_cfg.get("feature_order", FEATURE_ORDER))
    profiles: dict[str, PolymerNormProfile] = {}

    for epoch, body in grades_cfg.get("epoch_profiles", {}).items():
        profiles[epoch] = PolymerNormProfile(
            rule_epoch=epoch,
            feature_order=feature_order,
            means={k: float(body["means"][k]) for k in feature_order},
            scales={k: float(body["scales"][k]) for k in feature_order},
            sentinels=sentinels,
        )
    if "peg-v2.1" not in profiles:
        profiles["peg-v2.1"] = PolymerNormProfile(
            rule_epoch="peg-v2.1",
            feature_order=FEATURE_ORDER,
            means=dict(_FALLBACK_MEANS),
            scales=dict(_FALLBACK_SCALES),
            sentinels=sentinels,
        )
    return profiles


def build_epoch_norm_profile(rule_epoch: str) -> PolymerNormProfile:
    """Resolve one rule epoch's normalization profile, raising KeyError if unregistered."""
    profiles = load_epoch_profiles()
    if rule_epoch not in profiles:
        raise KeyError(f"Unknown normalization rule epoch: {rule_epoch}")
    return profiles[rule_epoch]


def _is_sentinel_or_missing(value: float | None, sentinels: tuple[float, ...]) -> bool:
    if value is None or not math.isfinite(value):
        return True
    return any(abs(value - s) <= 1e-9 for s in sentinels)


def robust_scale_value(
    raw_value: float | None,
    mean: float,
    scale: float,
    sentinels: tuple[float, ...] = (-999.0, -9999.0, -1.0),
    zero_var_eps: float = 1e-12,
    extreme_threshold: float = 1e9,
    max_abs_scaled: float = 12.0,
) -> tuple[float, bool, bool, bool]:
    """Scale one scalar feature without overflow, underflow collapse, or division by zero."""
    if _is_sentinel_or_missing(raw_value, sentinels):
        return 0.0, True, False, False

    assert raw_value is not None
    abs_val = abs(raw_value)
    if abs_val >= extreme_threshold:
        compressed = math.copysign(math.log10(abs_val) / 15.0, raw_value)
        return max(-max_abs_scaled, min(max_abs_scaled, compressed)), False, True, False

    if 0.0 < abs_val <= _TINY_MAGNITUDE_LIMIT and abs(mean) <= _TINY_MAGNITUDE_LIMIT:
        tiny_scaled = math.copysign(1.0 / (1.0 + abs(math.log10(abs_val))), raw_value)
        return max(-max_abs_scaled, min(max_abs_scaled, tiny_scaled)), False, True, False

    if not math.isfinite(scale) or abs(scale) < zero_var_eps:
        return 0.0, False, False, True

    delta = raw_value - mean
    if not math.isfinite(delta):
        return math.copysign(max_abs_scaled, raw_value), False, True, False

    z_val = delta / scale
    if abs(z_val) > max_abs_scaled:
        bounded = min(max_abs_scaled * 1.5, max_abs_scaled + math.log1p(abs(z_val) - max_abs_scaled))
        return math.copysign(bounded, z_val), False, True, False
    return z_val, False, False, False


def fit_empirical_profile(
    records: Sequence[MaskedTimberRecord],
    rule_epoch: str,
    sentinels: tuple[float, ...] = (-999.0, -9999.0, -1.0),
) -> PolymerNormProfile:
    """Compute an overflow-safe empirical normalization profile over active records only."""
    means: dict[str, float] = {}
    scales: dict[str, float] = {}
    active_records = [item.record for item in records if item.active_mask]

    for feat in FEATURE_ORDER:
        valid_vals = [
            float(val) for rec in active_records
            for val in (getattr(rec, feat, None),)
            if not _is_sentinel_or_missing(val, sentinels)
        ]
        if not valid_vals:
            means[feat], scales[feat] = 0.0, 0.0
            continue
        max_abs = max(abs(v) for v in valid_vals)
        if max_abs == 0.0:
            means[feat], scales[feat] = 0.0, 0.0
            continue
        scaled_vals = [v / max_abs for v in valid_vals]
        anchor = scaled_vals[0]
        shifted = [v - anchor for v in scaled_vals]
        n = len(shifted)
        shifted_mean = sum(shifted) / n
        var_scaled = sum((v - shifted_mean) ** 2 for v in shifted) / n
        means[feat] = (anchor + shifted_mean) * max_abs
        scales[feat] = math.sqrt(max(0.0, var_scaled)) * max_abs

    return PolymerNormProfile(rule_epoch=rule_epoch, feature_order=FEATURE_ORDER, means=means, scales=scales, sentinels=sentinels)


def normalize_record(
    masked: MaskedTimberRecord,
    profile: PolymerNormProfile,
) -> tuple[NormalizedTimberVector, int, int, int]:
    """Normalize a single masked record under a versioned PolymerNormProfile."""
    rec = masked.record
    if not masked.active_mask:
        zeros = tuple(0.0 for _ in profile.feature_order)
        falses = tuple(False for _ in profile.feature_order)
        return NormalizedTimberVector(
            masked.canonical_key, rec.specimen_id, rec.plan_code, rec.tank_slot, rec.shard_id,
            profile.rule_epoch, False, zeros, falses, falses, rec.target_retention,
            rec.is_keel_hardwood, rec.thickness_mm, rec.max_moisture_pct, rec.basic_density_g_cm3,
            rec.bath_temp_c, rec.bath_conc_pct, rec.chloride_ppm,
        ), 0, 0, 0

    values: list[float] = []
    missing_flags: list[bool] = []
    extreme_flags: list[bool] = []
    miss_cnt = ext_cnt = zvar_cnt = 0

    for feat_name in profile.feature_order:
        scaled, was_miss, was_ext, was_zvar = robust_scale_value(
            getattr(rec, feat_name, None), profile.mean_for(feat_name), profile.scale_for(feat_name),
            profile.sentinels, profile.zero_var_eps, profile.extreme_threshold, profile.max_abs_scaled,
        )
        values.append(scaled)
        missing_flags.append(was_miss)
        extreme_flags.append(was_ext)
        miss_cnt += int(was_miss)
        ext_cnt += int(was_ext)
        zvar_cnt += int(was_zvar)

    vec = NormalizedTimberVector(
        masked.canonical_key, rec.specimen_id, rec.plan_code, rec.tank_slot, rec.shard_id,
        profile.rule_epoch, True, tuple(values), tuple(missing_flags), tuple(extreme_flags),
        rec.target_retention, rec.is_keel_hardwood, rec.thickness_mm, rec.max_moisture_pct,
        rec.basic_density_g_cm3, rec.bath_temp_c, rec.bath_conc_pct, rec.chloride_ppm,
    )
    return vec, miss_cnt, ext_cnt, zvar_cnt


def normalize_batch(
    masked_records: Sequence[MaskedTimberRecord],
    profile: PolymerNormProfile,
) -> tuple[list[NormalizedTimberVector], PolymerNormReport]:
    """Normalize a batch of masked timber records and produce a diagnostic report."""
    vectors: list[NormalizedTimberVector] = []
    active = miss_total = ext_total = zvar_total = 0
    for item in masked_records:
        vec, m_cnt, e_cnt, z_cnt = normalize_record(item, profile)
        vectors.append(vec)
        active += int(vec.active_mask)
        miss_total += m_cnt
        ext_total += e_cnt
        zvar_total += z_cnt
    report = PolymerNormReport(profile.rule_epoch, len(vectors), active, miss_total, ext_total, zvar_total)
    return vectors, report
