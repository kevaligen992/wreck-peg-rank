"""Regression tests for append-only slot archives, retraction recovery equivalence,
invalidation-aware idempotent retries, concurrent withdrawal, and recovery cost caps."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import time
import tracemalloc
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from wreck_peg_rank.conserve_audit import generate_synthetic_specimens
from wreck_peg_rank.hull_archive import (
    ShardRetractedError,
    HullArchiveStore,
    compute_payload_digest,
)
from wreck_peg_rank.http_api import create_http_server
from wreck_peg_rank.pipeline import WreckPegPipeline


def _slice(specs: list, start: int, end: int) -> list:
    return list(specs[start:end])


class TestSameSlotArchiveAndRecovery(unittest.TestCase):
    def test_two_batches_same_slot_both_archived_and_first_weight_survives_other_retraction(self) -> None:
        specs = generate_synthetic_specimens(count=24, rule_epoch="peg-v2.1", seed=909)
        a1, a2, b1, c1 = _slice(specs, 0, 4), _slice(specs, 4, 8), _slice(specs, 8, 12), _slice(specs, 12, 16)
        live = WreckPegPipeline(":memory:")
        clean = WreckPegPipeline(":memory:")
        try:
            live.process_batch("slot-A-first", a1, shard_id="tank-A", batch_size=3)
            live.process_batch("slot-A-second", a2, shard_id="tank-A", batch_size=3)
            live.process_batch("slot-B", b1, shard_id="tank-B", batch_size=3)
            live.process_batch("slot-C", c1, shard_id="tank-C", batch_size=3)

            ledger = live.store.list_ledger_entries()
            self.assertEqual(
                [e.batch_id for e in ledger],
                ["slot-A-first", "slot-A-second", "slot-B", "slot-C"],
            )
            self.assertEqual([e.shard_id for e in ledger[:2]], ["tank-A", "tank-A"])
            self.assertEqual(live.store.get_batch_ledger_entry("slot-A-first").record_count, 4)
            self.assertEqual(live.store.get_batch_ledger_entry("slot-A-second").record_count, 4)

            report = live.retract_shard("tank-B", reason="pump_fault")
            self.assertEqual(report["remaining_active_shards"], ["tank-A", "tank-C"])
            self.assertEqual(
                report["recovery_order"],
                ["slot-A-first", "slot-A-second", "slot-C"],
            )

            # The reference truth: never ingest tank-B, but keep BOTH tank-A batches in
            # their original order plus tank-C.
            clean.process_batch("slot-A-first", a1, shard_id="tank-A", batch_size=3)
            clean.process_batch("slot-A-second", a2, shard_id="tank-A", batch_size=3)
            clean.process_batch("slot-C", c1, shard_id="tank-C", batch_size=3)
            live_ckpt = live.store.get_checkpoint("peg-v2.1")
            clean_ckpt = clean.store.get_checkpoint("peg-v2.1")
            assert live_ckpt is not None and clean_ckpt is not None
            max_diff = max(abs(x - y) for x, y in zip(live_ckpt.weights, clean_ckpt.weights))
            self.assertLessEqual(max_diff, 1e-12)

            oracle = live.replay_valid_batches()
            self.assertTrue(oracle["matches_persisted_checkpoint"])
            self.assertEqual(oracle["ordered_batch_ids"], ["slot-A-first", "slot-A-second", "slot-C"])

            summary = live.archive_summary()
            tank_a = next(s for s in summary["shards"] if s["shard_id"] == "tank-A")
            self.assertEqual(tank_a["status"], "active")
            self.assertEqual(tank_a["archived_batch_count"], 2)
            self.assertEqual(tank_a["batch_ids"], ["slot-A-first", "slot-A-second"])
            self.assertEqual(summary["ledger_batch_count"], 4)
            self.assertIn("tank-B", summary["retracted_shards"])
        finally:
            live.close()
            clean.close()

    def test_every_successful_submission_to_same_slot_is_appended(self) -> None:
        store = HullArchiveStore(":memory:")
        try:
            cfg = __import__(
                "wreck_peg_rank.soak_ranker", fromlist=["load_ranker_config"]
            ).load_ranker_config("peg-v2.1")
            store.register_rule_epoch(cfg)
            for idx in range(5):
                store.commit_batch_transaction(
                    batch_id=f"same-slot-batch-{idx}",
                    payload_digest=compute_payload_digest({"i": idx}),
                    rule_epoch="peg-v2.1",
                    shard_id="only-slot",
                    expected_revision=idx,
                    pre_weights=cfg.initial_weights,
                    new_weights=cfg.initial_weights,
                    step_index=idx + 1,
                    reduction_digest=f"dig-{idx}",
                    records_payload=[{"specimen_id": f"H-{idx}"}],
                    response_payload={"ok": True},
                )
            rows = store.list_ledger_entries(shard_id="only-slot")
            self.assertEqual([r.batch_id for r in rows], [f"same-slot-batch-{i}" for i in range(5)])
            self.assertEqual([r.seq_id for r in rows], [1, 2, 3, 4, 5])
            self.assertTrue(all(r.status == "active" for r in rows))
            summary = store.list_batch_ledger_summary()
            self.assertEqual(len(summary), 5)
            self.assertEqual(sum(r["record_count"] for r in summary), 5)
        finally:
            store.close()

    def test_legacy_unique_shard_ledger_is_migrated_to_append_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy.sqlite3"
            con = sqlite3.connect(db_path)
            con.executescript(
                """
                CREATE TABLE rule_epochs (
                    rule_epoch TEXT PRIMARY KEY, initial_weights_json TEXT NOT NULL,
                    learning_rate REAL NOT NULL, l2_penalty REAL NOT NULL,
                    max_grad_norm REAL NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE weight_checkpoints (
                    rule_epoch TEXT PRIMARY KEY, revision INTEGER NOT NULL, step_index INTEGER NOT NULL,
                    weights_json TEXT NOT NULL, reduction_digest TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE batch_receipts (
                    batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, rule_epoch TEXT NOT NULL,
                    shard_id TEXT NOT NULL, checkpoint_revision INTEGER NOT NULL,
                    response_json TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE shard_ledger (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT UNIQUE NOT NULL,
                    batch_id TEXT NOT NULL, rule_epoch TEXT NOT NULL, status TEXT NOT NULL,
                    pre_weights_json TEXT NOT NULL, records_json TEXT NOT NULL,
                    retract_reason TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL);
                INSERT INTO rule_epochs VALUES ('peg-v2.1','[0.35,-0.28,0.22,0.18,0.31,0.16,-0.24]',0.08,0.015,1.5,'t');
                INSERT INTO weight_checkpoints VALUES ('peg-v2.1',1,1,'[0.35]','d','t');
                INSERT INTO batch_receipts VALUES ('legacy-active','dg1','peg-v2.1','slot-old',1,'{}','t');
                INSERT INTO batch_receipts VALUES ('legacy-retired','dg2','peg-v2.1','slot-dead',1,'{}','t');
                INSERT INTO shard_ledger
                    (shard_id,batch_id,rule_epoch,status,pre_weights_json,records_json,retract_reason,updated_at)
                VALUES ('slot-old','legacy-active','peg-v2.1','active','[0]','[{"specimen_id":"H1"}]','','t');
                INSERT INTO shard_ledger
                    (shard_id,batch_id,rule_epoch,status,pre_weights_json,records_json,retract_reason,updated_at)
                VALUES ('slot-dead','legacy-retired','peg-v2.1','retracted','[0]','[{"specimen_id":"H2"}]','fault','t');
                """
            )
            con.commit()
            con.close()

            store = HullArchiveStore(db_path=db_path)
            try:
                rows = store.list_ledger_entries()
                self.assertEqual([r.batch_id for r in rows], ["legacy-active", "legacy-retired"])
                self.assertEqual(rows[0].records_payload, [{"specimen_id": "H1"}])
                snap = store.snapshot()
                self.assertEqual(snap.active_shards, ("slot-old",))
                self.assertEqual(snap.retracted_shards, ("slot-dead",))
                with self.assertRaises(ShardRetractedError):
                    store.lookup_batch_receipt("legacy-retired", "dg2")
                # New append still targets the migrated slot without colliding.
                cfg = __import__(
                    "wreck_peg_rank.soak_ranker", fromlist=["load_ranker_config"]
                ).load_ranker_config("peg-v2.1")
                store.commit_batch_transaction(
                    batch_id="legacy-new", payload_digest="dg3", rule_epoch="peg-v2.1",
                    shard_id="slot-old", expected_revision=1, pre_weights=cfg.initial_weights,
                    new_weights=cfg.initial_weights, step_index=2, reduction_digest="d2",
                    records_payload=[{"specimen_id": "H3"}], response_payload={"ok": True},
                )
                self.assertEqual(
                    [r.batch_id for r in store.list_ledger_entries(shard_id="slot-old")],
                    ["legacy-active", "legacy-new"],
                )
            finally:
                store.close()


class TestInvalidatedRetry(unittest.TestCase):
    def test_retry_after_own_shard_retraction_raises_instead_of_stale_board(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            records = generate_synthetic_specimens(count=6, rule_epoch="peg-v2.1", seed=31)
            first = pipe.process_batch("old-batch", records, shard_id="tank-X", batch_size=3)
            self.assertFalse(first["replayed"])
            stale_weights = list(first["weights"])
            stale_scores = [item["raw_score"] for item in first["ranked_plans"]]

            pipe.retract_shard("tank-X", reason="sensor_drift")

            with self.assertRaises(ShardRetractedError) as ctx:
                pipe.process_batch("old-batch", records, shard_id="tank-X", batch_size=3)
            self.assertEqual(ctx.exception.shard_id, "tank-X")
            self.assertEqual(ctx.exception.batch_id, "old-batch")
            self.assertEqual(ctx.exception.rule_epoch, "peg-v2.1")

            # Opt-in recompute serves the recovered snapshot board, never the stale one.
            view = pipe.process_batch(
                "old-batch", records, shard_id="tank-X", batch_size=3, on_retracted="recompute",
            )
            self.assertTrue(view["invalidated"])
            ckpt = pipe.store.get_checkpoint("peg-v2.1")
            assert ckpt is not None
            self.assertEqual(view["weights"], [round(w, 12) for w in ckpt.weights])
            self.assertNotEqual(view["weights"], stale_weights)
            fresh_scores = [item["raw_score"] for item in view["ranked_plans"]]
            self.assertNotEqual(fresh_scores, stale_scores)

            # A fresh submission to the withdrawn slot is refused; another slot works.
            with self.assertRaises(ShardRetractedError):
                pipe.process_batch("fresh-to-dead-slot", records, shard_id="tank-X")
            other = pipe.process_batch(
                "healthy-slot-batch", generate_synthetic_specimens(6, seed=77), shard_id="tank-Y",
            )
            self.assertFalse(other["replayed"])
        finally:
            pipe.close()

    def test_http_retry_after_retraction_returns_409_with_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "retry.sqlite3")
            server = create_http_server(host="127.0.0.1", port=0, db_path=db_path)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"

            def post(path: str, body: dict):
                data = json.dumps(body).encode("utf-8")
                req = Request(base + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
                try:
                    with urlopen(req, timeout=5) as resp:
                        return resp.status, json.loads(resp.read().decode("utf-8"))
                except HTTPError as err:
                    return err.code, json.loads(err.read().decode("utf-8"))

            def get(path: str):
                with urlopen(base + path, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))

            try:
                records = [r.to_dict() for r in generate_synthetic_specimens(6, seed=31)]
                body = {"batch_id": "http-old", "shard_id": "http-slot-X", "batch_size": 3, "records": records}
                status, first = post("/wreck/peg/rank", body)
                self.assertEqual(status, 200)
                self.assertFalse(first["replayed"])

                # Idempotent retry while active still returns the receipt.
                status, again = post("/wreck/peg/rank", body)
                self.assertEqual(status, 200)
                self.assertTrue(again["replayed"])

                status, ret = post("/wreck/shards/retract", {"shard_id": "http-slot-X"})
                self.assertEqual(status, 200)
                self.assertEqual(ret["remaining_active_shards"], [])

                status, archive = get("/wreck/archive")
                self.assertEqual(status, 200)
                self.assertIn("http-slot-X", archive["retracted_shards"])
                slot_view = next(s for s in archive["shards"] if s["shard_id"] == "http-slot-X")
                self.assertEqual(slot_view["status"], "retracted")
                self.assertIn("http-old", slot_view["batch_ids"])

                status, blocked = post("/wreck/peg/rank", body)
                self.assertEqual(status, 409)
                self.assertEqual(blocked["code"], "shard_retracted")
                self.assertEqual(blocked["shard_id"], "http-slot-X")

                status, recomputed = post("/wreck/peg/rank", dict(body, on_retracted="recompute"))
                self.assertEqual(status, 200)
                self.assertTrue(recomputed["invalidated"])
                self.assertEqual(recomputed["weights"], [0.35, -0.28, 0.22, 0.18, 0.31, 0.16, -0.24])

                status, other = post(
                    "/wreck/peg/rank",
                    {"batch_id": "http-other", "shard_id": "http-slot-Y",
                     "records": [r.to_dict() for r in generate_synthetic_specimens(4, seed=2)]},
                )
                self.assertEqual(status, 200)
                self.assertFalse(other["replayed"])
            finally:
                server.shutdown()
                server.server_close()
                server.pipeline.close()
                thread.join(timeout=2)


class TestConcurrentRetraction(unittest.TestCase):
    def test_retract_concurrent_with_other_slot_submissions_matches_ordered_replay(self) -> None:
        slots, batches_per_slot, per_batch = 8, 2, 12
        specs = generate_synthetic_specimens(count=slots * batches_per_slot * per_batch, seed=4242)
        initial: list[tuple[str, str, list]] = []
        cursor = 0
        for s in range(slots):
            for b in range(batches_per_slot):
                recs = specs[cursor:cursor + per_batch]
                cursor += per_batch
                initial.append((f"init-{s:02d}-{b}", f"SLOT-S{s:02d}", list(recs)))

        pipe = WreckPegPipeline(":memory:")
        for bid, sid, recs in initial:
            pipe.process_batch(bid, recs, shard_id=sid, batch_size=4)

        errors: list[tuple[str, str]] = []
        retract_result: dict = {}

        def retract() -> None:
            try:
                retract_result["report"] = pipe.retract_shard("SLOT-S00", reason="concurrent_fault")
            except Exception as exc:  # pragma: no cover - reported and asserted below
                errors.append(("retract", repr(exc)))

        def submit(tag: str, slot: str, seed: int) -> None:
            try:
                recs = generate_synthetic_specimens(12, seed=seed)
                pipe.process_batch(f"concurrent-{tag}", recs, shard_id=slot, batch_size=4)
            except Exception as exc:  # pragma: no cover
                errors.append((tag, repr(exc)))

        threads = [threading.Thread(target=retract)]
        for i in range(6):
            threads.append(threading.Thread(target=submit, args=(f"n{i}", f"SLOT-S{2 + i:02d}", 1000 + i)))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive(), "concurrent operation hung")

        self.assertEqual(errors, [])
        self.assertIn("report", retract_result)

        ckpt = pipe.store.get_checkpoint("peg-v2.1")
        oracle = pipe.replay_valid_batches()
        assert ckpt is not None
        max_diff = max(
            abs(a - b)
            for a, b in zip([round(w, 12) for w in ckpt.weights], oracle["weights"])
        )
        self.assertLessEqual(max_diff, 1e-12)

        summary = pipe.archive_summary()
        self.assertIn("SLOT-S00", summary["retracted_shards"])
        for s in range(1, slots):
            self.assertIn(f"SLOT-S{s:02d}", summary["active_shards"])

        # Once withdrawal has settled, retrying the retracted slot's old batch is blocked.
        old_bid, _, old_recs = initial[0]
        with self.assertRaises(ShardRetractedError):
            pipe.process_batch(old_bid, old_recs, shard_id="SLOT-S00", batch_size=4)
        pipe.close()


class TestMultiSlotRecoveryCostCap(unittest.TestCase):
    def test_recovery_time_and_peak_memory_within_1_2x_ordered_replay(self) -> None:
        slots, batches_per_slot, per_batch = 8, 2, 24
        specs = generate_synthetic_specimens(count=slots * batches_per_slot * per_batch, seed=7)
        batches: list[tuple[str, str, list]] = []
        cursor = 0
        for s in range(slots):
            for b in range(batches_per_slot):
                batches.append((f"perf-{s:02d}-{b}", f"PERF-S{s:02d}", list(specs[cursor:cursor + per_batch])))
                cursor += per_batch

        live = WreckPegPipeline(":memory:")
        for bid, sid, recs in batches:
            live.process_batch(bid, recs, shard_id=sid, batch_size=8)

        def measure(fn) -> tuple[float, int]:
            tracemalloc.start()
            started = time.perf_counter()
            fn()
            elapsed = time.perf_counter() - started
            _current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return elapsed, peak

        recovery_time, recovery_peak = measure(lambda: live.retract_shard("PERF-S00"))
        live.close()

        # Existing ordered replay oracle: a clean pipeline re-ingests every valid batch
        # (all slots except the withdrawn one) in original sequence via process_batch.
        reference = WreckPegPipeline(":memory:")
        valid = [(bid, sid, recs) for bid, sid, recs in batches if sid != "PERF-S00"]

        def ordered_replay() -> None:
            for bid, sid, recs in valid:
                reference.process_batch(bid, recs, shard_id=sid, batch_size=8)

        replay_time, replay_peak = measure(ordered_replay)
        reference.close()

        time_ratio = recovery_time / max(replay_time, 1e-9)
        memory_ratio = recovery_peak / max(replay_peak, 1)
        print(
            f"\n[recovery-cost] time {recovery_time*1000:.1f}ms vs replay {replay_time*1000:.1f}ms "
            f"ratio={time_ratio:.3f}; peak {recovery_peak/1024:.1f}KB vs {replay_peak/1024:.1f}KB "
            f"ratio={memory_ratio:.3f}"
        )
        self.assertLessEqual(time_ratio, 1.2, f"recovery time ratio {time_ratio:.3f} exceeds 1.2x")
        self.assertLessEqual(memory_ratio, 1.2, f"recovery memory ratio {memory_ratio:.3f} exceeds 1.2x")


if __name__ == "__main__":
    unittest.main()
