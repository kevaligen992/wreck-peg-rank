"""Contracts for SQLite WAL conservation archive persistence and concurrency errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class BatchConflictError(RuntimeError):
    """Raised when a batch_id is replayed with a different payload digest."""


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint update supplies a stale revision number."""


class ShardRetractedError(BatchConflictError):
    """Raised when a batch retry or new submission targets an already withdrawn soak slot.

    A retracted shard's batches are formally invalidated: their frozen receipts and
    leaderboards must never be served again.  Callers should resubmit the work as a new
    batch against a healthy (non-retracted) slot.  It is a specialized batch conflict,
    so handlers that only catch :class:`BatchConflictError` still reject the retry.
    """

    code = "shard_retracted"

    def __init__(
        self,
        shard_id: str,
        *,
        batch_id: str | None = None,
        rule_epoch: str | None = None,
        message: str | None = None,
    ) -> None:
        self.shard_id = str(shard_id)
        self.batch_id = batch_id
        self.rule_epoch = rule_epoch
        if message is None:
            message = f"Conservation tank shard {self.shard_id!r} has been retracted; its archived batches and leaderboards are invalidated"
            if batch_id:
                message = f"{message} (batch_id={batch_id!r})"
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": str(self),
            "code": self.code,
            "shard_id": self.shard_id,
            "batch_id": self.batch_id,
            "rule_epoch": self.rule_epoch,
        }


# Batch-centric / wording aliases for callers and regression suites that name the
# invalidation condition differently.
BatchRetractedError = ShardRetractedError
ShardWithdrawnError = ShardRetractedError
BatchInvalidatedError = ShardRetractedError
RetractedBatchError = ShardRetractedError
RetractionConflictError = ShardRetractedError


@dataclass(frozen=True)
class RuleEpochRecord:
    """Persisted consolidation rule generation definition."""

    rule_epoch: str
    initial_weights: tuple[float, ...]
    learning_rate: float
    l2_penalty: float
    max_grad_norm: float
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "initial_weights": list(self.initial_weights),
            "learning_rate": self.learning_rate,
            "l2_penalty": self.l2_penalty,
            "max_grad_norm": self.max_grad_norm,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class WeightCheckpoint:
    """Optimistically versioned weight snapshot for one rule epoch."""

    rule_epoch: str
    revision: int
    step_index: int
    weights: tuple[float, ...]
    reduction_digest: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch,
            "revision": self.revision,
            "step_index": self.step_index,
            "weights": [round(w, 12) for w in self.weights],
            "reduction_digest": self.reduction_digest,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class BatchReceipt:
    """Idempotency receipt for an ingested consolidation batch."""

    batch_id: str
    payload_digest: str
    rule_epoch: str
    shard_id: str
    checkpoint_revision: int
    response_payload: dict[str, Any]
    replayed: bool
    created_at: str


@dataclass(frozen=True)
class ShardLedgerEntry:
    """One archived batch submission tracked for potential late retraction.

    A single soak shard (slot) may own many such entries: every successful batch
    submission appends one row, and recovery replays all active rows in ``seq_id``
    order, which is the original commit order.
    """

    shard_id: str
    batch_id: str
    rule_epoch: str
    status: str
    pre_weights: tuple[float, ...]
    records_payload: list[dict[str, Any]]
    retract_reason: str
    updated_at: str
    seq_id: int = 0
    record_count: int = 0


@dataclass(frozen=True)
class LedgerBatchRef:
    """Lightweight ordering reference to one append-only ledger batch (no record payload)."""

    seq_id: int
    batch_id: str
    shard_id: str
    rule_epoch: str


@dataclass(frozen=True)
class ArchiveSnapshot:
    """Read-only summary of archive state across rule epochs, checkpoints, and shards."""

    journal_mode: str
    rule_epochs: tuple[RuleEpochRecord, ...]
    checkpoints: tuple[WeightCheckpoint, ...]
    active_shards: tuple[str, ...]
    retracted_shards: tuple[str, ...]
    batch_count: int
    ledger_count: int = 0
