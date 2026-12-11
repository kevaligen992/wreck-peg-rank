"""Unit tests for hull_archive SQLite WAL persistence, idempotency, locks, and retraction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from wreck_peg_rank.hull_archive import (
    BatchConflictError,
    HullArchiveStore,
    OptimisticLockError,
    compute_payload_digest,
)
from wreck_peg_rank.soak_ranker import load_ranker_config


class TestHullArchive(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "conservation.sqlite3"
            store = HullArchiveStore(db_path=db_file)
            try:
                self.assertEqual(store.journal_mode, "wal")
                cfg = load_ranker_config("peg-v2.1")
                store.register_rule_epoch(cfg)
                ckpt = store.get_checkpoint("peg-v2.1")
                self.assertIsNotNone(ckpt)
                assert ckpt is not None
                self.assertEqual(ckpt.revision, 0)
            finally:
                store.close()

    def test_idempotent_batch_receipt_replays_without_conflict(self) -> None:
        store = HullArchiveStore(":memory:")
        try:
            cfg = load_ranker_config("peg-v2.1")
            store.register_rule_epoch(cfg)
            digest = compute_payload_digest({"batch": "b1", "records": [1, 2]})
            ckpt, receipt = store.commit_batch_transaction(
                batch_id="b-100",
                payload_digest=digest,
                rule_epoch="peg-v2.1",
                shard_id="shard-01",
                expected_revision=0,
                pre_weights=cfg.initial_weights,
                new_weights=tuple(w + 0.01 for w in cfg.initial_weights),
                step_index=1,
                reduction_digest="abc123",
                records_payload=[{"specimen_id": "H1"}],
                response_payload={"status": "ok"},
            )
            self.assertEqual(ckpt.revision, 1)
            self.assertFalse(receipt.replayed)

            replayed = store.lookup_batch_receipt("b-100", digest)
            self.assertIsNotNone(replayed)
            assert replayed is not None
            self.assertTrue(replayed.replayed)
            self.assertEqual(replayed.checkpoint_revision, 1)
        finally:
            store.close()

    def test_batch_id_with_different_digest_raises_conflict_error(self) -> None:
        store = HullArchiveStore(":memory:")
        try:
            cfg = load_ranker_config("peg-v2.1")
            store.register_rule_epoch(cfg)
            d1 = compute_payload_digest({"v": 1})
            d2 = compute_payload_digest({"v": 2})
            store.commit_batch_transaction(
                batch_id="b-conflict",
                payload_digest=d1,
                rule_epoch="peg-v2.1",
                shard_id="shard-c",
                expected_revision=0,
                pre_weights=cfg.initial_weights,
                new_weights=cfg.initial_weights,
                step_index=1,
                reduction_digest="dig1",
                records_payload=[],
                response_payload={"ok": True},
            )
            with self.assertRaises(BatchConflictError):
                store.lookup_batch_receipt("b-conflict", d2)
        finally:
            store.close()

    def test_optimistic_lock_rejects_stale_checkpoint_revision(self) -> None:
        store = HullArchiveStore(":memory:")
        try:
            cfg = load_ranker_config("peg-v2.1")
            store.register_rule_epoch(cfg)
            ckpt1 = store.update_checkpoint_optimistic(
                rule_epoch="peg-v2.1",
                expected_revision=0,
                new_weights=cfg.initial_weights,
                step_index=1,
                reduction_digest="d1",
            )
            self.assertEqual(ckpt1.revision, 1)
            with self.assertRaises(OptimisticLockError):
                store.update_checkpoint_optimistic(
                    rule_epoch="peg-v2.1",
                    expected_revision=0,
                    new_weights=cfg.initial_weights,
                    step_index=2,
                    reduction_digest="d2",
                )
        finally:
            store.close()

    def test_mark_shard_retracted_preserves_remaining_active_order(self) -> None:
        store = HullArchiveStore(":memory:")
        try:
            cfg = load_ranker_config("peg-v2.1")
            store.register_rule_epoch(cfg)
            for idx, sid in enumerate(("shard-A", "shard-B", "shard-C")):
                store.commit_batch_transaction(
                    batch_id=f"batch-{idx}",
                    payload_digest=compute_payload_digest({"sid": sid}),
                    rule_epoch="peg-v2.1",
                    shard_id=sid,
                    expected_revision=idx,
                    pre_weights=cfg.initial_weights,
                    new_weights=cfg.initial_weights,
                    step_index=idx + 1,
                    reduction_digest=f"dig-{idx}",
                    records_payload=[{"shard_id": sid}],
                    response_payload={"sid": sid},
                )
            epoch, remaining = store.mark_shard_retracted("shard-B", reason="pump_fault")
            self.assertEqual(epoch, "peg-v2.1")
            self.assertEqual([e.shard_id for e in remaining], ["shard-A", "shard-C"])
            snap = store.snapshot()
            self.assertEqual(snap.active_shards, ("shard-A", "shard-C"))
            self.assertEqual(snap.retracted_shards, ("shard-B",))
        finally:
            store.close()

    def test_retracting_unknown_shard_raises_key_error(self) -> None:
        store = HullArchiveStore(":memory:")
        try:
            with self.assertRaises(KeyError):
                store.mark_shard_retracted("shard-missing")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
