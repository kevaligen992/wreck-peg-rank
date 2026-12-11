"""Unit tests for soak_ranker epoch locking, auto-reset, gradient clipping, and tie-breaks."""

from __future__ import annotations

import unittest

from wreck_peg_rank.decay_gate import apply_decay_gate
from wreck_peg_rank.polymer_norm import build_epoch_norm_profile, normalize_batch
from wreck_peg_rank.soak_ranker import (
    RankerConfig,
    RuleEpochMismatchError,
    SoakRankerAccumulator,
    load_ranker_config,
    rank_gated_vectors,
    stable_sigmoid,
)
from wreck_peg_rank.timber_intake import TimberPlanRecord, clip_and_mask_batch


def _make_gated(
    records: list[TimberPlanRecord],
    rule_epoch: str = "peg-v2.1",
):
    masked, _ = clip_and_mask_batch(records, keep_masked=True)
    vecs, _ = normalize_batch(masked, build_epoch_norm_profile(rule_epoch))
    gated, _ = apply_decay_gate(vecs)
    return gated


def _rec(
    specimen_id: str,
    plan_code: str,
    tank_slot: str,
    moisture: float = 280.0,
    conc: float = 32.0,
    target: float = 0.8,
    rule_epoch: str = "peg-v2.1",
    is_padding: bool = False,
) -> TimberPlanRecord:
    return TimberPlanRecord(
        specimen_id=specimen_id,
        plan_code=plan_code,
        tank_slot=tank_slot,
        desalt_hours=72.0,
        max_moisture_pct=moisture,
        basic_density_g_cm3=0.34,
        peg_molecular_weight=1500.0,
        bath_temp_c=42.0,
        bath_conc_pct=conc,
        soak_duration_h=180.0,
        chloride_ppm=80.0,
        target_retention=target,
        rule_epoch=rule_epoch,
        is_padding=is_padding,
    )


class TestSoakRanker(unittest.TestCase):
    def test_epoch_upgrade_automatically_resets_uncommitted_gradients(self) -> None:
        cfg_v1 = load_ranker_config("peg-v2.1")
        cfg_v2 = load_ranker_config("peg-v2.2")
        acc = SoakRankerAccumulator(cfg_v1, strict_epoch_lock=False)

        gated_v1 = _make_gated([_rec("S1", "PEG-400", "T1", moisture=410.0, rule_epoch="peg-v2.1")], "peg-v2.1")
        acc.accumulate_micro_batch(gated_v1)
        self.assertEqual(acc.pending_reduction.active_count, 1)

        gated_v2 = _make_gated([_rec("S2", "PEG-1500", "T2", moisture=320.0, rule_epoch="peg-v2.2")], "peg-v2.2")
        acc.accumulate_micro_batch(gated_v2)
        self.assertEqual(acc.rule_epoch, "peg-v2.2")
        self.assertEqual(acc.epoch_reset_count, 1)
        # Old v2.1 sample must be completely discarded; only the v2.2 sample remains.
        self.assertEqual(acc.pending_reduction.active_count, 1)

        step = acc.finalize_step()
        ref = SoakRankerAccumulator(cfg_v2)
        ref.accumulate_micro_batch(gated_v2)
        ref_step = ref.finalize_step()
        self.assertEqual(step.updated_weights, ref_step.updated_weights)

    def test_strict_epoch_lock_rejects_cross_epoch_batch(self) -> None:
        cfg_v1 = load_ranker_config("peg-v2.1")
        acc = SoakRankerAccumulator(cfg_v1, strict_epoch_lock=True)
        gated_v2 = _make_gated([_rec("S2", "PEG-1500", "T2", rule_epoch="peg-v2.2")], "peg-v2.2")
        with self.assertRaises(RuleEpochMismatchError):
            acc.accumulate_micro_batch(gated_v2)

    def test_gradient_norm_clipping_enforces_upper_bound(self) -> None:
        cfg = RankerConfig(
            rule_epoch="peg-v2.1",
            initial_weights=(0.8, -0.7, 0.6, 0.5, 0.7, 0.4, -0.5),
            learning_rate=0.1,
            l2_penalty=0.05,
            max_grad_norm=0.05,
        )
        acc = SoakRankerAccumulator(cfg)
        gated = _make_gated(
            [_rec("S1", "PEG-4000", "T1", moisture=650.0, conc=65.0, target=0.0)],
            "peg-v2.1",
        )
        acc.accumulate_micro_batch(gated)
        step = acc.finalize_step()
        self.assertTrue(step.was_clipped)
        self.assertGreater(step.raw_grad_norm, 0.05)
        self.assertAlmostEqual(step.clipped_grad_norm, 0.05, places=9)

    def test_padding_slots_do_not_alter_accumulated_weights_or_rankings(self) -> None:
        cfg = load_ranker_config("peg-v2.1")
        base_recs = [
            _rec("S1", "PEG-400", "T1", moisture=220.0, target=0.9),
            _rec("S2", "PEG-1500", "T2", moisture=360.0, target=0.6),
        ]
        padded_recs = base_recs + [
            _rec(f"PAD-{i}", "PAD", f"TP-{i}", moisture=500.0, is_padding=True)
            for i in range(12)
        ]

        g_base = _make_gated(base_recs)
        g_pad = _make_gated(padded_recs)

        a1 = SoakRankerAccumulator(cfg)
        a1.accumulate_micro_batch(g_base)
        s1 = a1.finalize_step()

        a2 = SoakRankerAccumulator(cfg)
        a2.accumulate_micro_batch(g_pad)
        s2 = a2.finalize_step()

        self.assertEqual(s1.updated_weights, s2.updated_weights)
        self.assertEqual(s1.active_count, s2.active_count)
        r1 = rank_gated_vectors(g_base, s1.updated_weights, "peg-v2.1")
        r2 = rank_gated_vectors(g_pad, s2.updated_weights, "peg-v2.1")
        self.assertEqual([(i.specimen_id, i.plan_code) for i in r1], [(i.specimen_id, i.plan_code) for i in r2])

    def test_deterministic_tie_break_orders_by_plan_code_then_specimen(self) -> None:
        cfg = load_ranker_config("peg-v2.1")
        recs = [
            _rec("HULL-B", "PEG-1500", "T1"),
            _rec("HULL-A", "PEG-1500", "T2"),
            _rec("HULL-C", "PEG-0400", "T3"),
        ]
        gated = _make_gated(recs)
        ranked = rank_gated_vectors(gated, cfg.initial_weights, "peg-v2.1")
        self.assertEqual(
            [(r.plan_code, r.specimen_id) for r in ranked],
            [("PEG-0400", "HULL-C"), ("PEG-1500", "HULL-A"), ("PEG-1500", "HULL-B")],
        )

    def test_stable_sigmoid_handles_extreme_logits_without_overflow(self) -> None:
        self.assertEqual(stable_sigmoid(5000.0), 1.0)
        self.assertEqual(stable_sigmoid(-5000.0), 0.0)
        self.assertAlmostEqual(stable_sigmoid(0.0), 0.5, places=12)


if __name__ == "__main__":
    unittest.main()
