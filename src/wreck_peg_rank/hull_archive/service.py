"""SQLite WAL archive store with idempotent receipts, optimistic locks, and shard rollback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from wreck_peg_rank.soak_ranker.contracts import RankerConfig

from .contracts import (
    ArchiveSnapshot,
    BatchConflictError,
    BatchReceipt,
    OptimisticLockError,
    RuleEpochRecord,
    ShardLedgerEntry,
    WeightCheckpoint,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rule_epochs (
    rule_epoch TEXT PRIMARY KEY, initial_weights_json TEXT NOT NULL,
    learning_rate REAL NOT NULL, l2_penalty REAL NOT NULL, max_grad_norm REAL NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS weight_checkpoints (
    rule_epoch TEXT PRIMARY KEY, revision INTEGER NOT NULL, step_index INTEGER NOT NULL,
    weights_json TEXT NOT NULL, reduction_digest TEXT NOT NULL, updated_at TEXT NOT NULL,
    FOREIGN KEY (rule_epoch) REFERENCES rule_epochs(rule_epoch)
);
CREATE TABLE IF NOT EXISTS batch_receipts (
    batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, rule_epoch TEXT NOT NULL,
    shard_id TEXT NOT NULL, checkpoint_revision INTEGER NOT NULL, response_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shard_ledger (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT UNIQUE NOT NULL, batch_id TEXT NOT NULL,
    rule_epoch TEXT NOT NULL, status TEXT NOT NULL, pre_weights_json TEXT NOT NULL,
    records_json TEXT NOT NULL, retract_reason TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_payload_digest(payload: Any) -> str:
    """Compute a deterministic SHA-256 digest for batch idempotency checks."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class HullArchiveStore:
    """Thread-safe SQLite WAL conservation archive for PEG ranking state."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._configure_pragmas()
        with self._lock:
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _configure_pragmas(self) -> str:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            row = self._conn.execute("PRAGMA journal_mode = WAL;").fetchone()
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            return str(row[0]).lower() if row else "unknown"

    def register_rule_epoch(self, config: RankerConfig) -> RuleEpochRecord:
        """Persist a rule epoch and initialize its revision-0 weight checkpoint if absent."""
        now, weights_json = _utc_now(), json.dumps(list(config.initial_weights))
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO rule_epochs VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(rule_epoch) DO UPDATE SET initial_weights_json=excluded.initial_weights_json, "
                    "learning_rate=excluded.learning_rate, l2_penalty=excluded.l2_penalty, max_grad_norm=excluded.max_grad_norm",
                    (config.rule_epoch, weights_json, config.learning_rate, config.l2_penalty, config.max_grad_norm, now),
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO weight_checkpoints VALUES (?, 0, 0, ?, 'initial', ?)",
                    (config.rule_epoch, weights_json, now),
                )
            row = self._conn.execute("SELECT * FROM rule_epochs WHERE rule_epoch = ?", (config.rule_epoch,)).fetchone()
        return self._row_to_rule(row)

    def get_rule_epoch(self, rule_epoch: str) -> RuleEpochRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rule_epochs WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
        return self._row_to_rule(row) if row else None

    def get_checkpoint(self, rule_epoch: str) -> WeightCheckpoint | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
        return self._row_to_checkpoint(row) if row else None

    def update_checkpoint_optimistic(
        self, rule_epoch: str, expected_revision: int, new_weights: Sequence[float], step_index: int, reduction_digest: str,
    ) -> WeightCheckpoint:
        """Advance a rule epoch checkpoint only if the caller holds the latest revision."""
        now = _utc_now()
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    "UPDATE weight_checkpoints SET revision=?, step_index=?, weights_json=?, reduction_digest=?, updated_at=? "
                    "WHERE rule_epoch=? AND revision=?",
                    (expected_revision + 1, step_index, json.dumps([float(w) for w in new_weights]),
                     reduction_digest, now, rule_epoch, expected_revision),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockError(f"Optimistic lock failed for {rule_epoch}: stale revision {expected_revision}")
            row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
        return self._row_to_checkpoint(row)

    def lookup_batch_receipt(self, batch_id: str, payload_digest: str) -> BatchReceipt | None:
        """Check idempotency receipt; raise BatchConflictError on mismatched payload digest."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
        if not row:
            return None
        if row["payload_digest"] != payload_digest:
            raise BatchConflictError(f"Batch {batch_id} digest mismatch: {row['payload_digest'][:12]} vs {payload_digest[:12]}")
        return BatchReceipt(
            row["batch_id"], row["payload_digest"], row["rule_epoch"], row["shard_id"],
            int(row["checkpoint_revision"]), json.loads(row["response_json"]), True, row["created_at"],
        )

    def commit_batch_transaction(
        self, batch_id: str, payload_digest: str, rule_epoch: str, shard_id: str,
        expected_revision: int, pre_weights: Sequence[float], new_weights: Sequence[float],
        step_index: int, reduction_digest: str, records_payload: list[dict[str, Any]], response_payload: dict[str, Any],
    ) -> tuple[WeightCheckpoint, BatchReceipt]:
        """Atomically persist checkpoint update, idempotency receipt, and shard ledger entry."""
        now, new_rev = _utc_now(), expected_revision + 1
        with self._lock:
            with self._conn:
                existing = self._conn.execute("SELECT payload_digest FROM batch_receipts WHERE batch_id=?", (batch_id,)).fetchone()
                if existing is not None:
                    if existing["payload_digest"] != payload_digest:
                        raise BatchConflictError(f"Batch {batch_id} digest conflict during commit")
                    receipt = self.lookup_batch_receipt(batch_id, payload_digest)
                    ckpt = self.get_checkpoint(rule_epoch)
                    assert receipt is not None and ckpt is not None
                    return ckpt, receipt

                cur = self._conn.execute(
                    "UPDATE weight_checkpoints SET revision=?, step_index=?, weights_json=?, reduction_digest=?, updated_at=? "
                    "WHERE rule_epoch=? AND revision=?",
                    (new_rev, step_index, json.dumps([float(w) for w in new_weights]),
                     reduction_digest, now, rule_epoch, expected_revision),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockError(f"Optimistic lock failed for {rule_epoch}: stale revision {expected_revision}")

                final_response = dict(response_payload, checkpoint_revision=new_rev)
                self._conn.execute(
                    "INSERT INTO batch_receipts VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (batch_id, payload_digest, rule_epoch, shard_id, new_rev, json.dumps(final_response, ensure_ascii=False), now),
                )
                self._conn.execute(
                    "INSERT INTO shard_ledger (shard_id, batch_id, rule_epoch, status, pre_weights_json, records_json, retract_reason, updated_at) "
                    "VALUES (?, ?, ?, 'active', ?, ?, '', ?) "
                    "ON CONFLICT(shard_id) DO UPDATE SET batch_id=excluded.batch_id, status='active', "
                    "pre_weights_json=excluded.pre_weights_json, records_json=excluded.records_json, retract_reason='', updated_at=excluded.updated_at",
                    (shard_id, batch_id, rule_epoch, json.dumps([float(w) for w in pre_weights]),
                     json.dumps(records_payload, ensure_ascii=False), now),
                )
            ckpt_row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
        checkpoint = self._row_to_checkpoint(ckpt_row)
        receipt = BatchReceipt(batch_id, payload_digest, rule_epoch, shard_id, checkpoint.revision, final_response, False, now)
        return checkpoint, receipt

    def mark_shard_retracted(self, shard_id: str, reason: str = "contaminated_bath_retraction") -> tuple[str, list[ShardLedgerEntry]]:
        """Atomically mark a shard retracted and return all remaining active shards in order."""
        now = _utc_now()
        with self._lock:
            with self._conn:
                target = self._conn.execute("SELECT rule_epoch FROM shard_ledger WHERE shard_id=?", (shard_id,)).fetchone()
                if target is None:
                    raise KeyError(f"Unknown conservation tank shard: {shard_id}")
                rule_epoch = str(target["rule_epoch"])
                self._conn.execute(
                    "UPDATE shard_ledger SET status='retracted', retract_reason=?, updated_at=? WHERE shard_id=?",
                    (reason, now, shard_id),
                )
                rows = self._conn.execute(
                    "SELECT * FROM shard_ledger WHERE rule_epoch=? AND status='active' ORDER BY seq_id ASC",
                    (rule_epoch,),
                ).fetchall()
        return rule_epoch, [self._row_to_shard(r) for r in rows]

    def snapshot(self) -> ArchiveSnapshot:
        """Build a read-only summary snapshot of rules, checkpoints, and shards."""
        with self._lock:
            rules = [self._row_to_rule(r) for r in self._conn.execute("SELECT * FROM rule_epochs ORDER BY rule_epoch ASC").fetchall()]
            ckpts = [self._row_to_checkpoint(r) for r in self._conn.execute("SELECT * FROM weight_checkpoints ORDER BY rule_epoch ASC").fetchall()]
            active = tuple(str(r["shard_id"]) for r in self._conn.execute("SELECT shard_id FROM shard_ledger WHERE status='active' ORDER BY seq_id ASC").fetchall())
            retracted = tuple(str(r["shard_id"]) for r in self._conn.execute("SELECT shard_id FROM shard_ledger WHERE status='retracted' ORDER BY seq_id ASC").fetchall())
            batch_count = int(self._conn.execute("SELECT COUNT(*) FROM batch_receipts").fetchone()[0])
        return ArchiveSnapshot(self._journal_mode, tuple(rules), tuple(ckpts), active, retracted, batch_count)

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> RuleEpochRecord:
        return RuleEpochRecord(
            str(row["rule_epoch"]), tuple(float(v) for v in json.loads(row["initial_weights_json"])),
            float(row["learning_rate"]), float(row["l2_penalty"]), float(row["max_grad_norm"]), str(row["created_at"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> WeightCheckpoint:
        return WeightCheckpoint(
            str(row["rule_epoch"]), int(row["revision"]), int(row["step_index"]),
            tuple(float(v) for v in json.loads(row["weights_json"])), str(row["reduction_digest"]), str(row["updated_at"]),
        )

    @staticmethod
    def _row_to_shard(row: sqlite3.Row) -> ShardLedgerEntry:
        return ShardLedgerEntry(
            str(row["shard_id"]), str(row["batch_id"]), str(row["rule_epoch"]), str(row["status"]),
            tuple(float(v) for v in json.loads(row["pre_weights_json"])), json.loads(row["records_json"]),
            str(row["retract_reason"]), str(row["updated_at"]),
        )
