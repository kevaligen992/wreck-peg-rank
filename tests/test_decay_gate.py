"""Unit tests for decay_gate physical bounds, outlier damping, and keel hardwood protection."""

from __future__ import annotations

import unittest

from wreck_peg_rank.decay_gate import (
    DecayGatePolicy,
    apply_decay_gate,
    default_decay_gate_policy,
    evaluate_vector_gate,
)
from wreck_peg_rank.polymer_norm import build_epoch_norm_profile, normalize_batch
from wreck_peg_rank.timber_intake import TimberPlanRecord, clip_and_mask_batch


def _build_vector(
    specimen_id: str,
    moisture: float | None = 280.0,
    density: float | None = 0.34,
    mw: float | None = 1600.0,
    temp: float | None = 42.0,
    conc: float | None = 32.0,
    duration: float | None = 180.0,
    chloride: float | None = 95.0,
    thickness_mm: float = 65.0,
    is_keel: bool = False,
    is_padding: bool = False,
):
    rec = TimberPlanRecord(
        specimen_id=specimen_id,
        plan_code="PEG-1500",
        tank_slot=f"TANK-01-{specimen_id}",
        desalt_hours=80.0,
        max_moisture_pct=moisture,
        basic_density_g_cm3=density,
        peg_molecular_weight=mw,
        bath_temp_c=temp,
        bath_conc_pct=conc,
        soak_duration_h=duration,
        chloride_ppm=chloride,
        thickness_mm=thickness_mm,
        is_keel_hardwood=is_keel,
        is_padding=is_padding,
    )
    masked, _ = clip_and_mask_batch([rec], keep_masked=True)
    vecs, _ = normalize_batch(masked, build_epoch_norm_profile("peg-v2.1"))
    return vecs[0]


class TestDecayGate(unittest.TestCase):
    def test_healthy_waterlogged_plank_passes_full_weight(self) -> None:
        vec = _build_vector("PLANK-01")
        gated = evaluate_vector_gate(vec, default_decay_gate_policy())
        self.assertEqual(gated.gate_status, "passed")
        self.assertAlmostEqual(gated.gate_weight, 1.0, places=9)
        self.assertTrue(gated.active_for_reduction)

    def test_severe_decay_moisture_or_density_collapse_is_quarantined(self) -> None:
        bad_moisture = _build_vector("COLLAPSE-M", moisture=880.0)
        bad_density = _build_vector("COLLAPSE-D", density=0.02)
        g_m = evaluate_vector_gate(bad_moisture)
        g_d = evaluate_vector_gate(bad_density)
        self.assertEqual(g_m.gate_status, "quarantined")
        self.assertEqual(g_m.gate_weight, 0.0)
        self.assertEqual(g_d.gate_status, "quarantined")
        self.assertFalse(g_d.active_for_reduction)

    def test_bath_sensor_drift_temperature_or_chloride_quarantined(self) -> None:
        bad_temp = _build_vector("DRIFT-T", temp=95.0)
        bad_cl = _build_vector("DRIFT-CL", chloride=1900.0)
        self.assertEqual(evaluate_vector_gate(bad_temp).gate_status, "quarantined")
        self.assertEqual(evaluate_vector_gate(bad_cl).gate_status, "quarantined")

    def test_statistical_outlier_non_keel_is_heavily_damped(self) -> None:
        policy = DecayGatePolicy(outlier_z_threshold=3.0, damped_outlier_weight=0.05)
        # Physically legal but far in z-space across multiple dimensions.
        vec = _build_vector("OUTLIER-01", moisture=720.0, density=1.05, mw=6500.0, duration=900.0, chloride=1100.0)
        gated = evaluate_vector_gate(vec, policy)
        self.assertEqual(gated.gate_status, "damped_outlier")
        self.assertLessEqual(gated.gate_weight, 0.05)
        self.assertGreater(gated.gate_weight, 0.0)

    def test_ancient_thick_keel_hardwood_long_tail_is_preserved(self) -> None:
        policy = DecayGatePolicy(outlier_z_threshold=3.0, keel_long_tail_floor_weight=0.85)
        keel_vec = _build_vector(
            "KEEL-SONG-01",
            moisture=720.0,
            density=1.05,
            mw=6500.0,
            duration=900.0,
            chloride=1100.0,
            thickness_mm=220.0,
            is_keel=True,
        )
        gated = evaluate_vector_gate(keel_vec, policy)
        self.assertEqual(gated.gate_status, "keel_protected")
        self.assertTrue(gated.is_protected_keel)
        self.assertGreaterEqual(gated.gate_weight, 0.85)

    def test_apply_decay_gate_counts_all_buckets_and_skips_masked(self) -> None:
        vecs = [
            _build_vector("OK-1"),
            _build_vector("BAD-1", moisture=950.0),
            _build_vector("KEEL-1", thickness_mm=195.0, is_keel=True),
            _build_vector("PAD-1", is_padding=True),
        ]
        gated_list, report = apply_decay_gate(vecs)
        self.assertEqual(len(gated_list), 4)
        self.assertEqual(report.passed_count, 1)
        self.assertEqual(report.quarantined_count, 1)
        self.assertEqual(report.keel_protected_count, 1)
        self.assertEqual(report.masked_skipped_count, 1)


if __name__ == "__main__":
    unittest.main()
