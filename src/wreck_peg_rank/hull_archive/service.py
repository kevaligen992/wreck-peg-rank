"""SQLite WAL archive store with idempotent receipts, optimistic locks, and shard rollback.

The shard ledger is an **append-only batch log**: every successful batch submission
inserts exactly one row keyed by ``batch_id`` (with a monotonic ``seq_id`` commit
order), even when several batches target the same soak slot ``shard_id``.  Retracting
a slot marks *all* of its batch rows ``retracted``; recovery then replays every
remaining ``active`` batch row ordered by ``seq_id``, i.e. the valid batches in their
original order.
"""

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
    LedgerBatchRef,
    OptimisticLockError,
    RuleEpochRecord,
    ShardLedgerEntry,
    ShardRetractedError,
    WeightCheckpoint,
)

_SCHEMA_TABLES_SQL = """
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
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    shard_id TEXT NOT NULL,
    batch_id TEXT NOT NULL UNIQUE,
    rule_epoch TEXT NOT NULL,
    status TEXT NOT NULL,
    pre_weights_json TEXT NOT NULL,
    records_json TEXT NOT NULL,
    retract_reason TEXT NOT NULL DEFAULT '',
    record_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
"""

_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_shard_ledger_shard_seq ON shard_ledger(shard_id, seq_id);
CREATE INDEX IF NOT EXISTS idx_shard_ledger_epoch_status_seq
    ON shard_ledger(rule_epoch, status, seq_id);
CREATE INDEX IF NOT EXISTS idx_batch_receipts_epoch ON batch_receipts(rule_epoch);
"""

# The initial snapshot shipped a ledger with UNIQUE(shard_id) and an upsert that
# collapsed repeated batches of the same slot onto one row.  Detect that legacy shape
# (its CREATE statement contains the unique shard constraint) and rebuild it as the
# append-only batch log while preserving every archived row and its order.
_LEGACY_LEDGER_MARKER = "shard_id TEXT UNIQUE"

_LEDGER_CREATE_SQL = """
CREATE TABLE shard_ledger (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    shard_id TEXT NOT NULL,
    batch_id TEXT NOT NULL UNIQUE,
    rule_epoch TEXT NOT NULL,
    status TEXT NOT NULL,
    pre_weights_json TEXT NOT NULL,
    records_json TEXT NOT NULL,
    retract_reason TEXT NOT NULL DEFAULT '',
    record_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
)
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
            self._conn.executescript(_SCHEMA_TABLES_SQL)
            self._migrate_legacy_ledger_if_needed()
            self._conn.executescript(_INDEX_SQL)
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

    def _ledger_table_sql(self) -> str:
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='shard_ledger'"
        ).fetchone()
        return str(row["sql"] or "") if row else ""

    def _migrate_legacy_ledger_if_needed(self) -> None:
        """Rebuild a pre-fix UNIQUE(shard_id) ledger into the append-only batch log."""
        normalized = " ".join(self._ledger_table_sql().split())
        if _LEGACY_LEDGER_MARKER not in normalized:
            return
        self._conn.executescript(
            "ALTER TABLE shard_ledger RENAME TO shard_ledger_legacy;"
            + _LEDGER_CREATE_SQL + ";"
            + """
            INSERT INTO shard_ledger
                (seq_id, shard_id, batch_id, rule_epoch, status, pre_weights_json,
                 records_json, retract_reason, record_count, updated_at)
            SELECT seq_id, shard_id, batch_id, rule_epoch, status, pre_weights_json,
                   records_json, retract_reason, 0, updated_at
              FROM shard_ledger_legacy
             ORDER BY seq_id ASC;
            DROP TABLE shard_ledger_legacy;
            """
        )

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
        """Check idempotency receipt; raise on digest conflict or a retracted batch."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
            ledger_row = self._conn.execute(
                "SELECT status, shard_id, rule_epoch FROM shard_ledger WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
        if not row:
            return None
        if row["payload_digest"] != payload_digest:
            raise BatchConflictError(f"Batch {batch_id} digest mismatch: {row['payload_digest'][:12]} vs {payload_digest[:12]}")
        if ledger_row is not None and str(ledger_row["status"]) == "retracted":
            raise ShardRetractedError(
                str(ledger_row["shard_id"]), batch_id=batch_id, rule_epoch=str(ledger_row["rule_epoch"]),
            )
        return BatchReceipt(
            row["batch_id"], row["payload_digest"], row["rule_epoch"], row["shard_id"],
            int(row["checkpoint_revision"]), json.loads(row["response_json"]), True, row["created_at"],
        )

    def commit_batch_transaction(
        self, batch_id: str, payload_digest: str, rule_epoch: str, shard_id: str,
        expected_revision: int, pre_weights: Sequence[float], new_weights: Sequence[float],
        step_index: int, reduction_digest: str, records_payload: list[dict[str, Any]], response_payload: dict[str, Any],
    ) -> tuple[WeightCheckpoint, BatchReceipt]:
        """Atomically persist checkpoint update, idempotency receipt, and one append-only ledger row."""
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
                # Every successful submission to a slot gets its own immutable archive row.
                self._conn.execute(
                    "INSERT INTO shard_ledger (shard_id, batch_id, rule_epoch, status, pre_weights_json, "
                    "records_json, retract_reason, record_count, updated_at) "
                    "VALUES (?, ?, ?, 'active', ?, ?, '', ?, ?)",
                    (shard_id, batch_id, rule_epoch, json.dumps([float(w) for w in pre_weights]),
                     json.dumps(records_payload, ensure_ascii=False), len(records_payload), now),
                )
            ckpt_row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE rule_epoch = ?", (rule_epoch,)).fetchone()
        checkpoint = self._row_to_checkpoint(ckpt_row)
        receipt = BatchReceipt(batch_id, payload_digest, rule_epoch, shard_id, checkpoint.revision, final_response, False, now)
        return checkpoint, receipt

    def _begin_retraction(
        self, shard_id: str, reason: str, *, decode_records: bool,
    ) -> tuple[str, list[Any], int]:
        """Atomic slot withdrawal plus the ordered active-batch log and checkpoint revision."""
        now = _utc_now()
        with self._lock:
            with self._conn:
                target = self._conn.execute(
                    "SELECT rule_epoch FROM shard_ledger WHERE shard_id=? ORDER BY seq_id ASC LIMIT 1",
                    (shard_id,),
                ).fetchone()
                if target is None:
                    raise KeyError(f"Unknown conservation tank shard: {shard_id}")
                rule_epoch = str(target["rule_epoch"])
                # A slot withdrawal invalidates ALL batches ever archived under that slot.
                self._conn.execute(
                    "UPDATE shard_ledger SET status='retracted', retract_reason=?, updated_at=? "
                    "WHERE shard_id=? AND status='active'",
                    (reason, now, shard_id),
                )
                if decode_records:
                    rows = self._conn.execute(
                        "SELECT * FROM shard_ledger WHERE rule_epoch=? AND status='active' ORDER BY seq_id ASC",
                        (rule_epoch,),
                    ).fetchall()
                    active_log: list[Any] = [self._row_to_shard(r) for r in rows]
                else:
                    rows = self._conn.execute(
                        "SELECT seq_id, batch_id, shard_id, rule_epoch FROM shard_ledger "
                        "WHERE rule_epoch=? AND status='active' ORDER BY seq_id ASC",
                        (rule_epoch,),
                    ).fetchall()
                    active_log = [
                        LedgerBatchRef(int(r["seq_id"]), str(r["batch_id"]), str(r["shard_id"]), str(r["rule_epoch"]))
                        for r in rows
                    ]
                rev_row = self._conn.execute(
                    "SELECT revision FROM weight_checkpoints WHERE rule_epoch=?", (rule_epoch,)
                ).fetchone()
                expected_revision = int(rev_row["revision"]) if rev_row is not None else 0
        return rule_epoch, active_log, expected_revision

    def begin_shard_retraction(
        self, shard_id: str, reason: str = "contaminated_bath_retraction",
    ) -> tuple[str, list[ShardLedgerEntry], int]:
        """Atomically withdraw a slot and snapshot all active batches with decoded payloads."""
        epoch, entries, revision = self._begin_retraction(shard_id, reason, decode_records=True)
        return epoch, entries, revision

    def begin_shard_retraction_refs(
        self, shard_id: str, reason: str = "contaminated_bath_retraction",
    ) -> tuple[str, list[LedgerBatchRef], int]:
        """Atomic withdrawal returning lightweight ordered batch refs (payloads streamed later)."""
        epoch, refs, revision = self._begin_retraction(shard_id, reason, decode_records=False)
        return epoch, refs, revision

    def mark_shard_retracted(
        self, shard_id: str, reason: str = "contaminated_bath_retraction",
    ) -> tuple[str, list[ShardLedgerEntry]]:
        """Atomically mark a shard retracted and return all remaining active batches in order."""
        rule_epoch, entries, _revision = self.begin_shard_retraction(shard_id, reason=reason)
        return rule_epoch, entries

    def list_active_ledger_refs(self, rule_epoch: str) -> list[LedgerBatchRef]:
        """Return lightweight ordered references to every active batch of one epoch."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq_id, batch_id, shard_id, rule_epoch FROM shard_ledger "
                "WHERE rule_epoch=? AND status='active' ORDER BY seq_id ASC",
                (rule_epoch,),
            ).fetchall()
        return [
            LedgerBatchRef(int(r["seq_id"]), str(r["batch_id"]), str(r["shard_id"]), str(r["rule_epoch"]))
            for r in rows
        ]

    def get_batch_ledger_entry(self, batch_id: str) -> ShardLedgerEntry | None:
        """Return the append-only ledger row for one archived batch."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM shard_ledger WHERE batch_id=?", (batch_id,)
            ).fetchone()
        return self._row_to_shard(row) if row is not None else None

    def get_shard_status(self, shard_id: str) -> str | None:
        """Return ``active``/``retracted`` for a slot, or ``None`` when never archived."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS total, "
                "SUM(CASE WHEN status='active' THEN 1 ELSE 0 END) AS active_count "
                "FROM shard_ledger WHERE shard_id=?",
                (shard_id,),
            ).fetchone()
        if row is None or int(row["total"]) == 0:
            return None
        return "active" if int(row["active_count"] or 0) > 0 else "retracted"

    def list_ledger_entries(
        self,
        rule_epoch: str | None = None,
        status: str | None = None,
        shard_id: str | None = None,
    ) -> list[ShardLedgerEntry]:
        """List ledger rows in original commit order, optionally filtered."""
        sql = "SELECT * FROM shard_ledger WHERE 1=1"
        params: list[Any] = []
        if rule_epoch is not None:
            sql += " AND rule_epoch=?"
            params.append(rule_epoch)
        if status is not None:
            sql += " AND status=?"
            params.append(status)
        if shard_id is not None:
            sql += " AND shard_id=?"
            params.append(shard_id)
        sql += " ORDER BY seq_id ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_shard(r) for r in rows]

    def list_batch_ledger_summary(self) -> list[dict[str, Any]]:
        """Lightweight per-batch archive view without decoding record payloads."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT seq_id, shard_id, batch_id, rule_epoch, status, retract_reason, "
                "record_count, updated_at FROM shard_ledger ORDER BY seq_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def snapshot(self) -> ArchiveSnapshot:
        """Build a read-only summary snapshot of rules, checkpoints, and shards."""
        with self._lock:
            rules = [self._row_to_rule(r) for r in self._conn.execute("SELECT * FROM rule_epochs ORDER BY rule_epoch ASC").fetchall()]
            ckpts = [self._row_to_checkpoint(r) for r in self._conn.execute("SELECT * FROM weight_checkpoints ORDER BY rule_epoch ASC").fetchall()]
            active = tuple(
                str(r["shard_id"]) for r in self._conn.execute(
                    "SELECT shard_id FROM shard_ledger WHERE status='active' "
                    "GROUP BY shard_id ORDER BY MIN(seq_id) ASC"
                ).fetchall()
            )
            retracted = tuple(
                str(r["shard_id"]) for r in self._conn.execute(
                    "SELECT shard_id FROM shard_ledger WHERE status='retracted' "
                    "GROUP BY shard_id ORDER BY MIN(seq_id) ASC"
                ).fetchall()
            )
            batch_count = int(self._conn.execute("SELECT COUNT(*) FROM batch_receipts").fetchone()[0])
            ledger_count = int(self._conn.execute("SELECT COUNT(*) FROM shard_ledger").fetchone()[0])
        return ArchiveSnapshot(
            self._journal_mode, tuple(rules), tuple(ckpts), active, retracted, batch_count,
            ledger_count=ledger_count,
        )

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
            int(row["seq_id"]), int(row["record_count"]) if "record_count" in row.keys() else 0,
        )
