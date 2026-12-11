"""Unit tests for polymer_norm versioned scaling, sentinels, extreme scales, and zero-var."""

from __future__ import annotations

import math
import unittest

from wreck_peg_rank.polymer_norm import (
    FEATURE_ORDER,
    PolymerNormProfile,
    build_epoch_norm_profile,
    fit_empirical_profile,
    normalize_batch,
    robust_scale_value,
)
from wreck_peg_rank.timber_intake import TimberPlanRecord, clip_and_mask_batch


def _make_record(
    specimen_id: str,
    moisture: float | None = 280.0,
    density: float | None = 0.34,
    mw: float | None = 1600.0,
    temp: float | None = 42.0,
    conc: float | None = 32.0,
    duration: float | None = 180.0,
    chloride: float | None = 95.0,
    is_padding: bool = False,
) -> TimberPlanRecord:
    return TimberPlanRecord(
        specimen_id=specimen_id,
        plan_code="PEG-1500",
        tank_slot=f"TANK-01-{specimen_id}",
        desalt_hours=60.0,
        max_moisture_pct=moisture,
        basic_density_g_cm3=density,
        peg_molecular_weight=mw,
        bath_temp_c=temp,
        bath_conc_pct=conc,
        soak_duration_h=duration,
        chloride_ppm=chloride,
        is_padding=is_padding,
    )


class TestPolymerNorm(unittest.TestCase):
    def test_missing_sentinels_and_non_finite_isolated_without_nan(self) -> None:
        profile = build_epoch_norm_profile("peg-v2.1")
        recs = [
            _make_record("S1", moisture=-999.0, density=None, temp=float("nan"), chloride=float("inf"))
        ]
        masked, _ = clip_and_mask_batch(recs)
        vecs, report = normalize_batch(masked, profile)
        self.assertEqual(report.sentinel_replacements, 4)
        self.assertEqual(vecs[0].missing_count, 4)
        self.assertTrue(all(math.isfinite(x) for x in vecs[0].features))
        self.assertEqual(vecs[0].features[0], 0.0)

    def test_extreme_scales_1e120_and_1e_neg120_remain_finite(self) -> None:
        scaled_hi, miss_hi, ext_hi, _ = robust_scale_value(1e120, mean=280.0, scale=110.0)
        scaled_lo, miss_lo, ext_lo, _ = robust_scale_value(1e-120, mean=0.0, scale=1e-120)
        scaled_neg, _, ext_neg, _ = robust_scale_value(-1e120, mean=280.0, scale=110.0)
        self.assertFalse(miss_hi)
        self.assertTrue(ext_hi)
        self.assertTrue(ext_lo)
        self.assertTrue(ext_neg)
        self.assertTrue(math.isfinite(scaled_hi) and scaled_hi > 0.0)
        self.assertTrue(math.isfinite(scaled_neg) and scaled_neg < 0.0)
        self.assertTrue(math.isfinite(scaled_lo) and scaled_lo > 0.0)

    def test_zero_variance_protection_returns_zero_and_counts_guard(self) -> None:
        profile = PolymerNormProfile(
            rule_epoch="peg-zvar",
            feature_order=FEATURE_ORDER,
            means={f: 10.0 for f in FEATURE_ORDER},
            scales={f: 0.0 for f in FEATURE_ORDER},
        )
        masked, _ = clip_and_mask_batch([_make_record("S1", moisture=10.0)])
        vecs, report = normalize_batch(masked, profile)
        self.assertEqual(report.zero_variance_guarded, len(FEATURE_ORDER))
        self.assertEqual(vecs[0].features, tuple(0.0 for _ in FEATURE_ORDER))

    def test_empirical_profile_fit_handles_1e120_and_ignores_padding(self) -> None:
        recs = [
            _make_record("S1", moisture=1e120, chloride=50.0),
            _make_record("S2", moisture=2e120, chloride=50.0),
            _make_record("PAD", moisture=9e120, chloride=999.0, is_padding=True),
        ]
        masked, _ = clip_and_mask_batch(recs, keep_masked=True)
        emp = fit_empirical_profile(masked, rule_epoch="peg-emp")
        self.assertTrue(math.isfinite(emp.means["max_moisture_pct"]))
        self.assertTrue(math.isfinite(emp.scales["max_moisture_pct"]))
        self.assertAlmostEqual(emp.means["chloride_ppm"], 50.0, places=9)
        self.assertAlmostEqual(emp.scales["chloride_ppm"], 0.0, places=9)

    def test_versioned_profiles_produce_distinct_epoch_scalings(self) -> None:
        p1 = build_epoch_norm_profile("peg-v2.1")
        p2 = build_epoch_norm_profile("peg-v2.2")
        masked, _ = clip_and_mask_batch([_make_record("S1", moisture=320.0, conc=40.0)])
        v1, _ = normalize_batch(masked, p1)
        v2, _ = normalize_batch(masked, p2)
        self.assertEqual(v1[0].rule_epoch, "peg-v2.1")
        self.assertEqual(v2[0].rule_epoch, "peg-v2.2")
        self.assertNotEqual(v1[0].features, v2[0].features)

    def test_unknown_rule_epoch_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            build_epoch_norm_profile("peg-nonexistent-99")


if __name__ == "__main__":
    unittest.main()
