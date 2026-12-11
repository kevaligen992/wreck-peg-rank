"""End-to-end orchestration pipeline for shipwreck timber PEG consolidation ranking."""

from __future__ import annotations

import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from wreck_peg_rank.conserve_audit.service import compare_rankings, verify_five_state_equivalence
from wreck_peg_rank.decay_gate.contracts import DecayGatePolicy
from wreck_peg_rank.decay_gate.service import apply_decay_gate, default_decay_gate_policy
from wreck_peg_rank.hull_archive.contracts import (
    ArchiveSnapshot,
    LedgerBatchRef,
    OptimisticLockError,
    RuleEpochRecord,
    ShardRetractedError,
    WeightCheckpoint,
)
from wreck_peg_rank.hull_archive.service import HullArchiveStore, compute_payload_digest
from wreck_peg_rank.polymer_norm.service import build_epoch_norm_profile, normalize_batch
from wreck_peg_rank.soak_ranker.contracts import RankerConfig
from wreck_peg_rank.soak_ranker.service import SoakRankerAccumulator, load_ranker_config, rank_gated_vectors
from wreck_peg_rank.timber_intake.contracts import DesaltWindow, TimberPlanRecord
from wreck_peg_rank.timber_intake.service import (
    clip_and_mask_batch,
    default_desalt_window,
    parse_timber_records,
    slice_micro_batches,
)


class WreckPegPipeline:
    """Coordinates intake, normalization, decay gating, micro-batch ranking, and WAL archive.

    A re-entrant operation lock makes each ``process_batch`` commit and each
    ``retract_shard`` recovery a linearizable step against this shared pipeline:
    withdrawals and concurrent submissions to other slots never interleave inside the
    archive log/checkpoint transition.  Submissions still run concurrently at the HTTP
    layer and simply queue on the lock; no slot is blocked or lost.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        window: DesaltWindow | None = None,
        gate_policy: DecayGatePolicy | None = None,
    ) -> None:
        self.store = HullArchiveStore(db_path=db_path)
        self.window = window or default_desalt_window()
        self.gate_policy = gate_policy or default_decay_gate_policy()
        self._op_lock = threading.RLock()
        for epoch in ("peg-v2.1", "peg-v2.2"):
            try:
                self.store.register_rule_epoch(load_ranker_config(epoch))
            except KeyError:
                continue

    def close(self) -> None:
        self.store.close()

    def register_rule_epoch(
        self, rule_epoch: str, initial_weights: Sequence[float],
        learning_rate: float = 0.08, l2_penalty: float = 0.015, max_grad_norm: float = 1.5,
    ) -> RuleEpochRecord:
        cfg = RankerConfig(rule_epoch, tuple(float(w) for w in initial_weights), float(learning_rate), float(l2_penalty), float(max_grad_norm))
        return self.store.register_rule_epoch(cfg)

    def _resolve_epoch_config(self, rule_epoch: str) -> RankerConfig:
        stored = self.store.get_rule_epoch(rule_epoch)
        if stored is not None:
            return RankerConfig(stored.rule_epoch, stored.initial_weights, stored.learning_rate, stored.l2_penalty, stored.max_grad_norm)
        cfg = load_ranker_config(rule_epoch)
        self.store.register_rule_epoch(cfg)
        return cfg

    def _resolve_norm_profile(self, rule_epoch: str):
        try:
            return build_epoch_norm_profile(rule_epoch)
        except KeyError:
            return build_epoch_norm_profile("peg-v2.1")

    def process_batch(
        self, batch_id: str, raw_records: Sequence[TimberPlanRecord | dict[str, Any]],
        rule_epoch: str = "peg-v2.1", shard_id: str | None = None,
        batch_size: int = 8, verify_equivalence: bool = False,
        on_retracted: str = "error",
    ) -> dict[str, Any]:
        """Run one consolidation batch through all stages and persist idempotently.

        Retrying a batch whose soak slot has already been withdrawn raises
        :class:`ShardRetractedError` by default, so a stale frozen leaderboard can
        never be served after retraction.  Pass ``on_retracted="recompute"`` to receive
        a fresh ranking scored from the recovered checkpoint instead (the batch is not
        re-stepped and not re-archived).
        """
        if not batch_id or not batch_id.strip():
            raise ValueError("batch_id must be non-empty")
        if on_retracted not in ("error", "recompute"):
            raise ValueError("on_retracted must be 'error' or 'recompute'")
        with self._op_lock:
            return self._process_batch_locked(
                batch_id, raw_records, rule_epoch, shard_id, batch_size,
                verify_equivalence, on_retracted,
            )

    def _process_batch_locked(
        self,
        batch_id: str,
        raw_records: Sequence[TimberPlanRecord | dict[str, Any]],
        rule_epoch: str,
        shard_id: str | None,
        batch_size: int,
        verify_equivalence: bool,
        on_retracted: str,
    ) -> dict[str, Any]:
        resolved_shard = shard_id or f"shard-{batch_id}"
        records = parse_timber_records(raw_records, default_rule_epoch=rule_epoch, default_shard_id=resolved_shard)
        serialized = [rec.to_dict() for rec in records]
        digest = compute_payload_digest({"rule_epoch": rule_epoch, "shard_id": resolved_shard, "records": serialized})

        try:
            existing = self.store.lookup_batch_receipt(batch_id, digest)
        except ShardRetractedError:
            if on_retracted == "recompute":
                return self._recompute_retracted_batch_view(batch_id)
            raise
        if existing is not None:
            # Idempotent replay of a still-valid batch returns its archived receipt.
            return dict(existing.response_payload, replayed=True)

        # A new batch must not resurrect a slot that withdrawal has already closed.
        if self.store.get_shard_status(resolved_shard) == "retracted":
            raise ShardRetractedError(resolved_shard, batch_id=batch_id, rule_epoch=rule_epoch)

        cfg = self._resolve_epoch_config(rule_epoch)
        ckpt = self.store.get_checkpoint(rule_epoch)
        assert ckpt is not None
        norm_profile = self._resolve_norm_profile(rule_epoch)

        masked, intake_summary = clip_and_mask_batch(records, window=self.window, keep_masked=True)
        partitions = slice_micro_batches(masked, batch_size=max(1, batch_size), active_only=True)
        accumulator = SoakRankerAccumulator(cfg, initial_weights=ckpt.weights, strict_epoch_lock=False)
        all_gated = []
        norm_stats = {"sentinel_replacements": 0, "extreme_compressions": 0, "zero_variance_guarded": 0}
        gate_stats = {"passed_count": 0, "damped_outlier_count": 0, "quarantined_count": 0, "keel_protected_count": 0}

        for part in partitions:
            vecs, norm_rep = normalize_batch(part.records, norm_profile)
            gated, gate_rep = apply_decay_gate(vecs, self.gate_policy)
            accumulator.accumulate_micro_batch(gated, incoming_epoch=rule_epoch, new_config=cfg)
            all_gated.extend(gated)
            norm_stats["sentinel_replacements"] += norm_rep.sentinel_replacements
            norm_stats["extreme_compressions"] += norm_rep.extreme_compressions
            norm_stats["zero_variance_guarded"] += norm_rep.zero_variance_guarded
            gate_stats["passed_count"] += gate_rep.passed_count
            gate_stats["damped_outlier_count"] += gate_rep.damped_outlier_count
            gate_stats["quarantined_count"] += gate_rep.quarantined_count
            gate_stats["keel_protected_count"] += gate_rep.keel_protected_count

        pre_ranked = rank_gated_vectors(all_gated, ckpt.weights, rule_epoch)
        step_res = accumulator.finalize_step()
        post_ranked = rank_gated_vectors(all_gated, step_res.updated_weights, rule_epoch)
        consistency = compare_rankings(pre_ranked, post_ranked)

        response: dict[str, Any] = {
            "batch_id": batch_id, "shard_id": resolved_shard, "rule_epoch": rule_epoch, "replayed": False,
            "intake": asdict(intake_summary), "normalization": norm_stats, "decay_gate": gate_stats,
            "step": {
                "active_count": step_res.active_count, "total_weight": round(step_res.total_weight, 8),
                "mean_loss": round(step_res.mean_loss, 12), "raw_grad_norm": round(step_res.raw_grad_norm, 12),
                "clipped_grad_norm": round(step_res.clipped_grad_norm, 12), "was_clipped": step_res.was_clipped,
                "reduction_digest": step_res.reduction_digest, "score_mean": round(step_res.score_mean, 12),
                "score_variance": round(step_res.score_variance, 12),
            },
            "weights": [round(w, 12) for w in step_res.updated_weights],
            "consistency": consistency.to_dict(),
            "ranked_plans": [item.to_dict() for item in post_ranked],
        }
        if verify_equivalence:
            response["five_state_audit"] = verify_five_state_equivalence(records, rule_epoch, max(1, batch_size)).to_dict()

        new_ckpt, receipt = self.store.commit_batch_transaction(
            batch_id, digest, rule_epoch, resolved_shard, ckpt.revision, ckpt.weights,
            step_res.updated_weights, ckpt.step_index + (1 if step_res.active_count > 0 else 0),
            step_res.reduction_digest, serialized, response,
        )
        return dict(receipt.response_payload, checkpoint_revision=new_ckpt.revision)

    def _recompute_retracted_batch_view(self, batch_id: str) -> dict[str, Any]:
        """Rebuild the current board for an invalidated batch from the recovered snapshot.

        Read-only with respect to weights and the archive: the retracted batch is part
        of the withdrawn slot and must not be stepped or re-inserted.
        """
        entry = self.store.get_batch_ledger_entry(batch_id)
        if entry is None or entry.status != "retracted":
            raise ShardRetractedError(
                entry.shard_id if entry is not None else f"batch:{batch_id}", batch_id=batch_id,
                rule_epoch=entry.rule_epoch if entry is not None else None,
            )
        cfg = self._resolve_epoch_config(entry.rule_epoch)
        norm_profile = self._resolve_norm_profile(entry.rule_epoch)
        ckpt = self.store.get_checkpoint(entry.rule_epoch)
        assert ckpt is not None
        records = parse_timber_records(
            entry.records_payload, default_rule_epoch=entry.rule_epoch, default_shard_id=entry.shard_id,
        )
        masked, _ = clip_and_mask_batch(records, window=self.window, keep_masked=True)
        vecs, _ = normalize_batch(masked, norm_profile)
        gated, _ = apply_decay_gate(vecs, self.gate_policy)
        current_ranked = rank_gated_vectors(gated, ckpt.weights, entry.rule_epoch)
        return {
            "batch_id": batch_id,
            "shard_id": entry.shard_id,
            "rule_epoch": entry.rule_epoch,
            "replayed": True,
            "retracted": True,
            "invalidated": True,
            "retract_reason": entry.retract_reason,
            "checkpoint_revision": ckpt.revision,
            "weights": [round(w, 12) for w in ckpt.weights],
            "ranked_plans": [item.to_dict() for item in current_ranked],
            "message": "Batch belongs to a retracted shard; board recomputed from the recovered valid-batch snapshot",
        }

    def _replay_ledger_entries(
        self,
        refs: Sequence[LedgerBatchRef],
        cfg: RankerConfig,
        norm_profile: Any,
        rule_epoch: str,
    ) -> tuple[tuple[float, ...], int, str, list[str]]:
        """Recompute one epoch's weights by replaying archived batches in seq order.

        This is the single canonical recovery routine shared by shard retraction and the
        read-only recovery oracle.  ``refs`` is the ordered active-batch log; each batch
        payload is decoded one at a time and released immediately so multi-slot recovery
        keeps peak memory proportional to one batch rather than the whole archive.
        The per-batch stage sequence mirrors ``process_batch`` (intake clip -> fixed
        epoch normalization -> decay gate -> fixed-point gradient accumulation -> one
        clipped step), so the result is exactly the ordered recomputation of the valid
        batches and matches a clean pipeline that re-ingests them in the same order.
        """
        accumulator = SoakRankerAccumulator(cfg, initial_weights=cfg.initial_weights, strict_epoch_lock=True)
        replayed_steps = 0
        last_digest = "initial"
        ordered_batch_ids: list[str] = []
        for ref in refs:
            ordered_batch_ids.append(ref.batch_id)
            # Stream the single batch's archived records instead of materializing all
            # ledger payloads of every active slot up front.
            entry = self.store.get_batch_ledger_entry(ref.batch_id)
            if entry is None:  # pragma: no cover - log ref and row are written atomically
                continue
            recs = parse_timber_records(
                entry.records_payload, default_rule_epoch=rule_epoch, default_shard_id=entry.shard_id,
            )
            masked, _ = clip_and_mask_batch(recs, window=self.window, keep_masked=True)
            vecs, _ = normalize_batch(masked, norm_profile)
            gated, _ = apply_decay_gate(vecs, self.gate_policy)
            # Fixed-point integer reduction makes micro-batch grouping irrelevant; the
            # whole archived batch is accumulated then finalized exactly once.
            accumulator.accumulate_micro_batch(gated, incoming_epoch=rule_epoch, new_config=cfg)
            step_res = accumulator.finalize_step()
            if step_res.active_count > 0:
                replayed_steps += 1
                last_digest = step_res.reduction_digest
        return accumulator.weights, replayed_steps, last_digest, ordered_batch_ids

    def retract_shard(self, shard_id: str, reason: str = "contaminated_bath_retraction") -> dict[str, Any]:
        """Withdraw a tank slot atomically and recover weights from ordered valid batches."""
        with self._op_lock:
            return self._retract_shard_locked(shard_id, reason)

    def _retract_shard_locked(self, shard_id: str, reason: str) -> dict[str, Any]:
        last_error: OptimisticLockError | None = None
        for _attempt in range(4):
            # The mark, the ordered active-batch reference log, and the checkpoint
            # revision are produced in one store transaction; the pipeline lock keeps
            # this instance's submissions from interleaving the replay/write transition.
            rule_epoch, refs, expected_revision = self.store.begin_shard_retraction_refs(shard_id, reason=reason)
            cfg = self._resolve_epoch_config(rule_epoch)
            norm_profile = self._resolve_norm_profile(rule_epoch)
            weights, replayed_steps, last_digest, order = self._replay_ledger_entries(
                refs, cfg, norm_profile, rule_epoch,
            )
            try:
                rolled_ckpt: WeightCheckpoint = self.store.update_checkpoint_optimistic(
                    rule_epoch, expected_revision, weights, replayed_steps, last_digest,
                )
            except OptimisticLockError as exc:
                # Another store/pipeline advanced the checkpoint between the atomic
                # retraction snapshot and the rollback write; re-snapshot and replay
                # the now-current valid log instead of losing committed batches.
                last_error = exc
                continue
            remaining_shards = tuple(dict.fromkeys(ref.shard_id for ref in refs))
            return {
                "retracted_shard_id": shard_id,
                "reason": reason,
                "rule_epoch": rule_epoch,
                "remaining_active_shards": list(remaining_shards),
                "archived_batch_count": len(refs),
                "recovery_order": order,
                "ordered_valid_batches": order,
                "replayed_batch_ids": order,
                "replayed_steps": replayed_steps,
                "checkpoint": rolled_ckpt.to_dict(),
            }
        assert last_error is not None
        raise last_error

    def replay_valid_batches(self, rule_epoch: str = "peg-v2.1") -> dict[str, Any]:
        """Read-only oracle: recompute the checkpoint from active batches in original order."""
        with self._op_lock:
            refs = self.store.list_active_ledger_refs(rule_epoch)
            cfg = self._resolve_epoch_config(rule_epoch)
            norm_profile = self._resolve_norm_profile(rule_epoch)
            weights, replayed_steps, last_digest, order = self._replay_ledger_entries(
                refs, cfg, norm_profile, rule_epoch,
            )
            ckpt = self.store.get_checkpoint(rule_epoch)
            rounded = [round(w, 12) for w in weights]
            persisted = list(ckpt.weights) if ckpt is not None else []
            return {
                "rule_epoch": rule_epoch,
                "ordered_batch_ids": order,
                "batch_count": len(refs),
                "replayed_steps": replayed_steps,
                "reduction_digest": last_digest,
                "weights": rounded,
                "persisted_revision": ckpt.revision if ckpt is not None else None,
                "matches_persisted_checkpoint": ckpt is not None
                and [round(w, 12) for w in persisted] == rounded,
            }

    def restore_recovery_snapshot(self, rule_epoch: str = "peg-v2.1") -> dict[str, Any]:
        """Rebuild and persist the epoch checkpoint purely from the ordered active log."""
        with self._op_lock:
            refs = self.store.list_active_ledger_refs(rule_epoch)
            cfg = self._resolve_epoch_config(rule_epoch)
            norm_profile = self._resolve_norm_profile(rule_epoch)
            weights, replayed_steps, last_digest, order = self._replay_ledger_entries(
                refs, cfg, norm_profile, rule_epoch,
            )
            current = self.store.get_checkpoint(rule_epoch)
            assert current is not None
            checkpoint = self.store.update_checkpoint_optimistic(
                rule_epoch, current.revision, weights, replayed_steps, last_digest,
            )
            return {
                "rule_epoch": rule_epoch,
                "ordered_batch_ids": order,
                "batch_count": len(refs),
                "replayed_steps": replayed_steps,
                "checkpoint": checkpoint.to_dict(),
            }

    # Descriptive alias matching the "recovery snapshot" vocabulary of the contract.
    def recover_snapshot(self, rule_epoch: str = "peg-v2.1") -> dict[str, Any]:
        return self.restore_recovery_snapshot(rule_epoch)

    def archive_summary(self) -> dict[str, Any]:
        snap: ArchiveSnapshot = self.store.snapshot()
        ledger_rows = self.store.list_batch_ledger_summary()
        by_shard: dict[str, list[dict[str, Any]]] = {}
        for row in ledger_rows:
            by_shard.setdefault(str(row["shard_id"]), []).append(row)
        shards_view: list[dict[str, Any]] = []
        for shard_id, rows in by_shard.items():
            statuses = {str(r["status"]) for r in rows}
            if statuses == {"retracted"}:
                shard_status = "retracted"
            elif "active" in statuses:
                shard_status = "active"
            else:
                shard_status = sorted(statuses)[0]
            reasons = [str(r["retract_reason"]) for r in rows if r.get("retract_reason")]
            shards_view.append({
                "shard_id": shard_id,
                "status": shard_status,
                "archived_batch_count": len(rows),
                "batch_ids": [str(r["batch_id"]) for r in rows],
                "retract_reason": reasons[-1] if reasons else "",
                "first_seq_id": int(rows[0]["seq_id"]),
                "last_seq_id": int(rows[-1]["seq_id"]),
            })
        shards_view.sort(key=lambda item: int(item["first_seq_id"]))
        return {
            "journal_mode": snap.journal_mode,
            "batch_count": snap.batch_count,
            "ledger_batch_count": snap.ledger_count,
            "active_shards": list(snap.active_shards),
            "retracted_shards": list(snap.retracted_shards),
            "shards": shards_view,
            "batch_ledger": ledger_rows,
            "ledger": ledger_rows,
            "rule_epochs": [r.to_dict() for r in snap.rule_epochs],
            "checkpoints": [c.to_dict() for c in snap.checkpoints],
        }
