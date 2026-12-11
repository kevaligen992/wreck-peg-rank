"""Unit tests for conserve_audit consistency checks, five-state equivalence, and O(N) bench."""

from __future__ import annotations

import unittest

from wreck_peg_rank.conserve_audit import (
    compare_rankings,
    generate_synthetic_specimens,
    run_linear_benchmark,
    verify_five_state_equivalence,
)
from wreck_peg_rank.soak_ranker import RankedPlanItem
from wreck_peg_rank.timber_intake import TimberPlanRecord


def _item(rank: int, spec: str, plan: str, score: float) -> RankedPlanItem:
    return RankedPlanItem(
        rank=rank,
        specimen_id=spec,
        plan_code=plan,
        tank_slot="T1",
        shard_id="s1",
        rule_epoch="peg-v2.1",
        raw_score=score,
        predicted_retention=0.5,
        gate_status="passed",
        gate_weight=1.0,
        is_protected_keel=False,
    )


class TestConserveAudit(unittest.TestCase):
    def test_five_state_equivalence_passes_on_multi_shard_batch(self) -> None:
        records = generate_synthetic_specimens(count=24, rule_epoch="peg-v2.1", seed=1418)
        audit = verify_five_state_equivalence(records, rule_epoch="peg-v2.1", batch_size=5, seed=7)
        self.assertTrue(audit.equivalent)
        self.assertTrue(audit.all_orders_identical)
        self.assertLessEqual(audit.max_weight_diff, 1e-12)
        self.assertLessEqual(audit.max_grad_diff, 1e-12)
        self.assertLessEqual(audit.max_score_diff, 1e-12)
        self.assertEqual(len(set(audit.digests_by_mode.values())), 1)

    def test_five_state_equivalence_holds_with_padding_and_outliers(self) -> None:
        records = generate_synthetic_specimens(count=15, rule_epoch="peg-v2.1", seed=2025)
        records.append(
            TimberPlanRecord(
                specimen_id="",
                plan_code="PAD",
                tank_slot="T0",
                desalt_hours=50.0,
                max_moisture_pct=200.0,
                basic_density_g_cm3=0.3,
                peg_molecular_weight=400.0,
                bath_temp_c=35.0,
                bath_conc_pct=25.0,
                soak_duration_h=100.0,
                chloride_ppm=50.0,
                is_padding=True,
                shard_id="tank-shard-01",
            )
        )
        records.append(
            TimberPlanRecord(
                specimen_id="HULL-COLLAPSE",
                plan_code="PEG-4000-CAP",
                tank_slot="T9",
                desalt_hours=80.0,
                max_moisture_pct=910.0,
                basic_density_g_cm3=0.02,
                peg_molecular_weight=4000.0,
                bath_temp_c=55.0,
                bath_conc_pct=45.0,
                soak_duration_h=200.0,
                chloride_ppm=90.0,
                shard_id="tank-shard-02",
            )
        )
        audit = verify_five_state_equivalence(records, rule_epoch="peg-v2.1", batch_size=4, seed=19)
        self.assertTrue(audit.equivalent)
        self.assertEqual(audit.active_count, 15)

    def test_compare_rankings_detects_exact_match_and_inversions(self) -> None:
        r_a = [_item(1, "S1", "P1", 0.9), _item(2, "S2", "P2", 0.6), _item(3, "S3", "P3", 0.3)]
        r_b = [_item(1, "S2", "P2", 0.7), _item(2, "S1", "P1", 0.65), _item(3, "S3", "P3", 0.3)]
        same = compare_rankings(r_a, r_a)
        diff = compare_rankings(r_a, r_b)
        self.assertTrue(same.exact_order_match)
        self.assertEqual(same.pairwise_inversions, 0)
        self.assertFalse(diff.exact_order_match)
        self.assertEqual(diff.pairwise_inversions, 1)
        self.assertAlmostEqual(diff.max_score_residual, 0.25, places=9)

    def test_compare_rankings_handles_empty_lists(self) -> None:
        rep = compare_rankings([], [])
        self.assertTrue(rep.exact_order_match)
        self.assertEqual(rep.total_compared, 0)
        self.assertEqual(rep.top_k_agreement, 1.0)

    def test_linear_benchmark_reports_throughput_p95_and_memory(self) -> None:
        bench = run_linear_benchmark(specimen_count=200, batch_size=20, rule_epoch="peg-v2.1")
        payload = bench.to_dict()
        self.assertEqual(len(bench.points), 2)
        self.assertGreater(payload["throughput_per_sec"], 0.0)
        self.assertGreaterEqual(payload["p95_ms"], 0.0)
        self.assertGreater(payload["peak_kb"], 0.0)
        self.assertTrue(payload["linear_ok"])

    def test_synthetic_specimen_generator_is_reproducible(self) -> None:
        g1 = generate_synthetic_specimens(12, seed=77)
        g2 = generate_synthetic_specimens(12, seed=77)
        self.assertEqual([r.to_dict() for r in g1], [r.to_dict() for r in g2])


if __name__ == "__main__":
    unittest.main()
