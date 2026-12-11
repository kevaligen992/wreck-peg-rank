"""End-to-end orchestration pipeline for shipwreck timber PEG consolidation ranking."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from wreck_peg_rank.conserve_audit.service import compare_rankings, verify_five_state_equivalence
from wreck_peg_rank.decay_gate.contracts import DecayGatePolicy
from wreck_peg_rank.decay_gate.service import apply_decay_gate, default_decay_gate_policy
from wreck_peg_rank.hull_archive.contracts import ArchiveSnapshot, RuleEpochRecord, WeightCheckpoint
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
    """Coordinates intake, normalization, decay gating, micro-batch ranking, and WAL archive."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        window: DesaltWindow | None = None,
        gate_policy: DecayGatePolicy | None = None,
    ) -> None:
        self.store = HullArchiveStore(db_path=db_path)
        self.window = window or default_desalt_window()
        self.gate_policy = gate_policy or default_decay_gate_policy()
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
    ) -> dict[str, Any]:
        """Run one consolidation batch through all stages and persist idempotently."""
        if not batch_id or not batch_id.strip():
            raise ValueError("batch_id must be non-empty")
        resolved_shard = shard_id or f"shard-{batch_id}"
        records = parse_timber_records(raw_records, default_rule_epoch=rule_epoch, default_shard_id=resolved_shard)
        serialized = [rec.to_dict() for rec in records]
        digest = compute_payload_digest({"rule_epoch": rule_epoch, "shard_id": resolved_shard, "records": serialized})

        existing = self.store.lookup_batch_receipt(batch_id, digest)
        if existing is not None:
            return dict(existing.response_payload, replayed=True)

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

    def retract_shard(self, shard_id: str, reason: str = "contaminated_bath_retraction") -> dict[str, Any]:
        """Atomically retract a tank shard and replay remaining active shards from epoch baseline."""
        rule_epoch, remaining = self.store.mark_shard_retracted(shard_id, reason=reason)
        cfg = self._resolve_epoch_config(rule_epoch)
        norm_profile = self._resolve_norm_profile(rule_epoch)
        current_ckpt = self.store.get_checkpoint(rule_epoch)
        assert current_ckpt is not None

        accumulator = SoakRankerAccumulator(cfg, initial_weights=cfg.initial_weights, strict_epoch_lock=True)
        replayed_steps = 0
        last_digest = "initial"
        for entry in remaining:
            recs = parse_timber_records(entry.records_payload, default_rule_epoch=rule_epoch, default_shard_id=entry.shard_id)
            masked, _ = clip_and_mask_batch(recs, window=self.window, keep_masked=True)
            vecs, _ = normalize_batch(masked, norm_profile)
            gated, _ = apply_decay_gate(vecs, self.gate_policy)
            accumulator.accumulate_micro_batch(gated, incoming_epoch=rule_epoch, new_config=cfg)
            step_res = accumulator.finalize_step()
            if step_res.active_count > 0:
                replayed_steps += 1
                last_digest = step_res.reduction_digest

        rolled_ckpt: WeightCheckpoint = self.store.update_checkpoint_optimistic(
            rule_epoch, current_ckpt.revision, accumulator.weights, replayed_steps, last_digest,
        )
        return {
            "retracted_shard_id": shard_id, "reason": reason, "rule_epoch": rule_epoch,
            "remaining_active_shards": [e.shard_id for e in remaining],
            "replayed_steps": replayed_steps, "checkpoint": rolled_ckpt.to_dict(),
        }

    def archive_summary(self) -> dict[str, Any]:
        snap: ArchiveSnapshot = self.store.snapshot()
        return {
            "journal_mode": snap.journal_mode, "batch_count": snap.batch_count,
            "active_shards": list(snap.active_shards), "retracted_shards": list(snap.retracted_shards),
            "rule_epochs": [r.to_dict() for r in snap.rule_epochs], "checkpoints": [c.to_dict() for c in snap.checkpoints],
        }
