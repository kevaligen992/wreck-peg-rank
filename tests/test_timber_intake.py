"""Unit tests for timber_intake window clipping, padding masking, and canonical slicing."""

from __future__ import annotations

import unittest

from wreck_peg_rank.timber_intake import (
    DesaltWindow,
    TimberPlanRecord,
    build_canonical_key,
    clip_and_mask_batch,
    default_desalt_window,
    parse_timber_records,
    slice_micro_batches,
)


def _make_record(
    specimen_id: str = "HULL-01",
    plan_code: str = "PEG-400-A",
    tank_slot: str = "TANK-01-S01",
    desalt_hours: float = 48.0,
    volume_dm3: float = 15.0,
    is_padding: bool = False,
    shard_id: str = "shard-1",
) -> TimberPlanRecord:
    return TimberPlanRecord(
        specimen_id=specimen_id,
        plan_code=plan_code,
        tank_slot=tank_slot,
        desalt_hours=desalt_hours,
        max_moisture_pct=260.0,
        basic_density_g_cm3=0.32,
        peg_molecular_weight=400.0,
        bath_temp_c=35.0,
        bath_conc_pct=28.0,
        soak_duration_h=150.0,
        chloride_ppm=80.0,
        volume_dm3=volume_dm3,
        is_padding=is_padding,
        shard_id=shard_id,
    )


class TestTimberIntake(unittest.TestCase):
    def test_desalt_window_half_open_boundaries(self) -> None:
        win = DesaltWindow(start_h=24.0, end_h=720.0)
        recs = [
            _make_record("S1", "P1", "T1", desalt_hours=23.999),
            _make_record("S2", "P1", "T2", desalt_hours=24.0),
            _make_record("S3", "P1", "T3", desalt_hours=719.999),
            _make_record("S4", "P1", "T4", desalt_hours=720.0),
        ]
        masked, summary = clip_and_mask_batch(recs, window=win)
        active_ids = [m.record.specimen_id for m in masked if m.active_mask]
        self.assertEqual(active_ids, ["S2", "S3"])
        self.assertEqual(summary.window_clipped, 2)
        self.assertEqual(summary.active_count, 2)

    def test_padding_and_empty_slots_excluded_from_active_mask(self) -> None:
        recs = [
            _make_record("S1", "P1", "T1", is_padding=False),
            _make_record("S2", "P1", "T2", is_padding=True),
            _make_record("", "P1", "T3", is_padding=False),
            _make_record("S4", "P1", "T4", volume_dm3=0.0),
        ]
        masked, summary = clip_and_mask_batch(recs, window=default_desalt_window())
        self.assertEqual(summary.active_count, 1)
        self.assertEqual(summary.padding_masked, 1)
        self.assertEqual(summary.invalid_slot_masked, 2)
        self.assertEqual([m.record.specimen_id for m in masked if m.active_mask], ["S1"])

    def test_duplicate_canonical_keys_deduplicated_deterministically(self) -> None:
        recs = [
            _make_record("S1", "PEG-400", "T1", shard_id="shard-b"),
            _make_record("S1", "PEG-400", "T1", shard_id="shard-a"),
            _make_record("S2", "PEG-400", "T2", shard_id="shard-a"),
        ]
        masked, summary = clip_and_mask_batch(recs)
        self.assertEqual(summary.active_count, 2)
        self.assertEqual(summary.duplicate_key_dropped, 1)
        active = [m for m in masked if m.active_mask]
        self.assertEqual(active[0].record.shard_id, "shard-a")

    def test_slice_micro_batches_canonical_order_invariant(self) -> None:
        recs = [
            _make_record("S3", "P2", "T3"),
            _make_record("S1", "P1", "T1"),
            _make_record("S2", "P1", "T2"),
            _make_record("PAD", "P0", "T0", is_padding=True),
        ]
        m1, _ = clip_and_mask_batch(recs)
        m2, _ = clip_and_mask_batch(list(reversed(recs)))
        p1 = slice_micro_batches(m1, batch_size=2, active_only=True)
        p2 = slice_micro_batches(m2, batch_size=2, active_only=True)
        self.assertEqual(len(p1), 2)
        keys1 = [[r.canonical_key for r in part.records] for part in p1]
        keys2 = [[r.canonical_key for r in part.records] for part in p2]
        self.assertEqual(keys1, keys2)
        self.assertEqual(keys1[0], [("S1", "P1", "T1"), ("S2", "P1", "T2")])

    def test_parse_timber_records_coerces_dicts_and_clamps_target(self) -> None:
        parsed = parse_timber_records(
            [
                {
                    "specimen_id": "HULL-88",
                    "plan_code": "PEG-1500",
                    "tank_slot": "TANK-02-S05",
                    "desalt_hours": 100,
                    "max_moisture_pct": "310.5",
                    "target_retention": 1.8,
                }
            ],
            default_rule_epoch="peg-v2.2",
            default_shard_id="shard-z",
        )
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].rule_epoch, "peg-v2.2")
        self.assertEqual(parsed[0].shard_id, "shard-z")
        self.assertAlmostEqual(parsed[0].target_retention, 1.0)
        self.assertEqual(build_canonical_key(parsed[0]), ("HULL-88", "PEG-1500", "TANK-02-S05"))

    def test_invalid_window_and_batch_size_raise_value_error(self) -> None:
        recs = [_make_record()]
        with self.assertRaises(ValueError):
            clip_and_mask_batch(recs, window=DesaltWindow(start_h=100.0, end_h=100.0))
        masked, _ = clip_and_mask_batch(recs)
        with self.assertRaises(ValueError):
            slice_micro_batches(masked, batch_size=0)


if __name__ == "__main__":
    unittest.main()
