"""Consistency auditing, five-state equivalence oracle, and O(N) performance benchmarking."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Any, Sequence

from wreck_peg_rank.bath_combiner.service import reduce_contributions
from wreck_peg_rank.decay_gate.service import apply_decay_gate, default_decay_gate_policy
from wreck_peg_rank.polymer_norm.service import build_epoch_norm_profile, normalize_batch
from wreck_peg_rank.soak_ranker.contracts import RankedPlanItem
from wreck_peg_rank.soak_ranker.service import (
    SoakRankerAccumulator,
    build_plan_contributions,
    load_ranker_config,
    rank_gated_vectors,
)
from wreck_peg_rank.timber_intake.contracts import TimberPlanRecord
from wreck_peg_rank.timber_intake.service import clip_and_mask_batch, slice_micro_batches

from .contracts import BenchmarkPoint, BenchmarkReport, FiveStateAuditReport, RankConsistencyReport


def _plan_key(item: RankedPlanItem) -> tuple[str, str, str]:
    return (item.specimen_id, item.plan_code, item.tank_slot)


def _count_inversions_nlogn(values: list[int]) -> int:
    n = len(values)
    if n <= 1:
        return 0
    mid = n // 2
    left, right = values[:mid], values[mid:]
    inv = _count_inversions_nlogn(left) + _count_inversions_nlogn(right)
    merged: list[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            inv += len(left) - i
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    values[:] = merged
    return inv


def compare_rankings(
    before: Sequence[RankedPlanItem],
    after: Sequence[RankedPlanItem],
    top_k: int = 10,
) -> RankConsistencyReport:
    """Reconcile ranking order, top-K agreement, pairwise inversions, and score residuals."""
    before_keys = [_plan_key(item) for item in before]
    after_keys = [_plan_key(item) for item in after]
    after_set = set(after_keys)
    common_keys = [k for k in before_keys if k in after_set]
    if not common_keys:
        both_empty = (len(before) == 0 and len(after) == 0)
        return RankConsistencyReport(0, both_empty, 0, 1.0 if both_empty else 0.0, 0, 0.0, 0.0)

    before_map = {_plan_key(item): item for item in before}
    after_map = {_plan_key(item): item for item in after}
    after_pos = {k: idx for idx, k in enumerate(after_keys)}
    inversions = _count_inversions_nlogn([after_pos[k] for k in common_keys])
    residuals = [abs(before_map[k].raw_score - after_map[k].raw_score) for k in common_keys]
    k_check = min(top_k, len(before_keys), len(after_keys))
    top_agree = len(set(before_keys[:k_check]) & set(after_keys[:k_check])) / k_check if k_check > 0 else 1.0
    return RankConsistencyReport(
        len(common_keys), before_keys == after_keys, k_check, top_agree,
        inversions, max(residuals), sum(residuals) / len(residuals),
    )


def verify_five_state_equivalence(
    records: Sequence[TimberPlanRecord],
    rule_epoch: str = "peg-v2.1",
    batch_size: int = 4,
    seed: int = 42,
    tolerance: float = 1e-11,
) -> FiveStateAuditReport:
    """Run identical input through single, micro-batch, full, shuffled, and sharded modes."""
    norm_profile = build_epoch_norm_profile(rule_epoch)
    gate_policy = default_decay_gate_policy()
    ranker_cfg = load_ranker_config(rule_epoch)

    def _prepare(raw_seq: Sequence[TimberPlanRecord]):
        masked, _ = clip_and_mask_batch(raw_seq)
        vecs, _ = normalize_batch(masked, norm_profile)
        gated, _ = apply_decay_gate(vecs, gate_policy)
        return masked, gated

    masked_all, gated_full = _prepare(records)
    acc_full = SoakRankerAccumulator(ranker_cfg)
    acc_full.accumulate_micro_batch(gated_full)
    step_full = acc_full.finalize_step()
    rank_full = rank_gated_vectors(gated_full, step_full.updated_weights, rule_epoch)

    acc_single = SoakRankerAccumulator(ranker_cfg)
    for item in gated_full:
        acc_single.accumulate_micro_batch([item])
    step_single = acc_single.finalize_step()
    rank_single = rank_gated_vectors(gated_full, step_single.updated_weights, rule_epoch)

    acc_micro = SoakRankerAccumulator(ranker_cfg)
    for part in slice_micro_batches(masked_all, batch_size=max(1, batch_size), active_only=True):
        part_vecs, _ = normalize_batch(part.records, norm_profile)
        part_gated, _ = apply_decay_gate(part_vecs, gate_policy)
        acc_micro.accumulate_micro_batch(part_gated)
    step_micro = acc_micro.finalize_step()
    rank_micro = rank_gated_vectors(gated_full, step_micro.updated_weights, rule_epoch)

    shuffled_records = list(records)
    random.Random(seed).shuffle(shuffled_records)
    _, gated_shuf = _prepare(shuffled_records)
    acc_shuf = SoakRankerAccumulator(ranker_cfg)
    acc_shuf.accumulate_micro_batch(gated_shuf)
    step_shuf = acc_shuf.finalize_step()
    rank_shuf = rank_gated_vectors(gated_shuf, step_shuf.updated_weights, rule_epoch)

    by_shard: dict[str, list[TimberPlanRecord]] = {}
    for rec in records:
        by_shard.setdefault(rec.shard_id, []).append(rec)
    acc_sharded = SoakRankerAccumulator(ranker_cfg)
    for shard_key in sorted(by_shard, reverse=True):
        _, shard_gated = _prepare(by_shard[shard_key])
        contribs = build_plan_contributions(shard_gated, ranker_cfg.initial_weights, rule_epoch)
        acc_sharded.absorb_shard_reduction(reduce_contributions(contribs, rule_epoch, len(ranker_cfg.initial_weights)))
    step_sharded = acc_sharded.finalize_step()
    rank_sharded = rank_gated_vectors(gated_full, step_sharded.updated_weights, rule_epoch)

    modes = {
        "full_batch": (step_full, rank_full), "single": (step_single, rank_single),
        "micro_batch": (step_micro, rank_micro), "shuffled": (step_shuf, rank_shuf), "sharded": (step_sharded, rank_sharded),
    }
    max_w_diff = max_g_diff = max_s_diff = 0.0
    all_orders_same = True
    digests: dict[str, str] = {}
    for mode_name, (step_res, ranked_list) in modes.items():
        digests[mode_name] = step_res.reduction_digest
        max_w_diff = max(max_w_diff, max((abs(a - b) for a, b in zip(step_full.updated_weights, step_res.updated_weights)), default=0.0))
        max_g_diff = max(max_g_diff, max((abs(a - b) for a, b in zip(step_full.mean_gradients, step_res.mean_gradients)), default=0.0))
        comp = compare_rankings(rank_full, ranked_list)
        max_s_diff = max(max_s_diff, comp.max_score_residual)
        all_orders_same = all_orders_same and comp.exact_order_match

    equivalent = max_w_diff <= tolerance and max_g_diff <= tolerance and max_s_diff <= tolerance and all_orders_same and len(set(digests.values())) == 1
    return FiveStateAuditReport(rule_epoch, step_full.active_count, equivalent, max_w_diff, max_g_diff, max_s_diff, all_orders_same, digests)


def generate_synthetic_specimens(count: int, rule_epoch: str = "peg-v2.1", seed: int = 1418) -> list[TimberPlanRecord]:
    """Generate deterministic waterlogged shipwreck timber candidates for testing and benchmarks."""
    rng = random.Random(seed)
    templates = (("PEG-400-STD", 400.0, 32.0, 26.0), ("PEG-1500-MID", 1500.0, 44.0, 36.0), ("PEG-4000-CAP", 4000.0, 54.0, 44.0))
    records: list[TimberPlanRecord] = []
    for idx in range(count):
        plan_code, mw, base_temp, base_conc = templates[idx % len(templates)]
        shard_num = (idx % 4) + 1
        is_keel = (idx % 19 == 0)
        records.append(TimberPlanRecord(
            specimen_id=f"HULL-{idx // 3 + 1:04d}", plan_code=plan_code, tank_slot=f"TANK-{shard_num:02d}-S{(idx % 24) + 1:02d}",
            desalt_hours=48.0 + (idx % 400), max_moisture_pct=round(180.0 + rng.uniform(0.0, 280.0), 2),
            basic_density_g_cm3=round(0.20 + rng.uniform(0.0, 0.35), 3), peg_molecular_weight=mw,
            bath_temp_c=round(base_temp + rng.uniform(-3.0, 4.0), 2), bath_conc_pct=round(base_conc + rng.uniform(-4.0, 4.0), 2),
            soak_duration_h=round(120.0 + rng.uniform(0.0, 160.0), 1), chloride_ppm=round(35.0 + rng.uniform(0.0, 140.0), 2),
            volume_dm3=round(8.0 + rng.uniform(0.0, 35.0), 2), thickness_mm=210.0 if is_keel else round(45.0 + rng.uniform(0.0, 80.0), 1),
            is_keel_hardwood=is_keel, is_padding=False, target_retention=round(0.55 + rng.uniform(0.0, 0.40), 3),
            rule_epoch=rule_epoch, shard_id=f"tank-shard-{shard_num:02d}",
        ))
    return records


def run_linear_benchmark(specimen_count: int = 600, batch_size: int = 24, rule_epoch: str = "peg-v2.1") -> BenchmarkReport:
    """Measure O(N) scaling throughput, P95 micro-batch latency, and tracemalloc peak memory."""
    half_count = max(60, specimen_count // 2)
    scales = (half_count, max(half_count + 1, specimen_count))
    norm_profile = build_epoch_norm_profile(rule_epoch)
    gate_policy = default_decay_gate_policy()
    ranker_cfg = load_ranker_config(rule_epoch)
    points: list[BenchmarkPoint] = []

    for count in scales:
        records = generate_synthetic_specimens(count=count, rule_epoch=rule_epoch, seed=1418 + count)
        tracemalloc.start()
        t_start = time.perf_counter()
        masked, _ = clip_and_mask_batch(records)
        acc = SoakRankerAccumulator(ranker_cfg)
        all_gated = []
        latencies_ms: list[float] = []
        for part in slice_micro_batches(masked, batch_size=max(1, batch_size), active_only=True):
            b_start = time.perf_counter()
            vecs, _ = normalize_batch(part.records, norm_profile)
            gated, _ = apply_decay_gate(vecs, gate_policy)
            acc.accumulate_micro_batch(gated)
            all_gated.extend(gated)
            latencies_ms.append((time.perf_counter() - b_start) * 1000.0)
        step = acc.finalize_step()
        _ = rank_gated_vectors(all_gated, step.updated_weights, rule_epoch)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        latencies_ms.sort()
        p95_ms = latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))] if latencies_ms else elapsed_ms
        points.append(BenchmarkPoint(count, batch_size, elapsed_ms, count / max(elapsed_ms / 1000.0, 1e-6), p95_ms, peak_bytes / 1024.0))

    size_factor = points[-1].specimens / max(points[0].specimens, 1)
    time_factor = points[-1].elapsed_ms / max(points[0].elapsed_ms, 0.05)
    scaling_ratio = time_factor / max(size_factor, 1.0)
    return BenchmarkReport(tuple(points), scaling_ratio, scaling_ratio <= 2.5)


def run_multi_slot_recovery_benchmark(
    slot_count: int = 12,
    batches_per_slot: int = 3,
    records_per_batch: int = 24,
    rule_epoch: str = "peg-v2.1",
    batch_size: int = 8,
    cap_ratio: float = 1.2,
    seed: int = 7311,
) -> dict[str, Any]:
    """Compare multi-slot retraction recovery against the existing ordered replay.

    Builds a deterministic multi-slot/multi-batch archive through the real pipeline,
    measures the streaming ledger-ordered recovery (``retract_shard`` on one slot),
    and compares both elapsed time and ``tracemalloc`` peak memory against a clean
    pipeline that re-ingests every surviving batch in original order via
    ``process_batch`` (the established ordered-replay oracle).  The acceptance contract
    requires both ratios to stay at or below ``cap_ratio`` (default 1.2).
    """
    from wreck_peg_rank.pipeline import WreckPegPipeline

    total_records = slot_count * batches_per_slot * records_per_batch
    specs = generate_synthetic_specimens(count=total_records, rule_epoch=rule_epoch, seed=seed)
    batches: list[tuple[str, str, list[TimberPlanRecord]]] = []
    cursor = 0
    for slot_idx in range(slot_count):
        shard_id = f"RECOVERY-S{slot_idx:02d}"
        for batch_idx in range(batches_per_slot):
            chunk = list(specs[cursor:cursor + records_per_batch])
            cursor += records_per_batch
            batches.append((f"recovery-{slot_idx:02d}-{batch_idx}", shard_id, chunk))

    target_shard = "RECOVERY-S00"
    live = WreckPegPipeline(db_path=":memory:")
    try:
        for batch_id, shard_id, records in batches:
            live.process_batch(batch_id, records, rule_epoch=rule_epoch, shard_id=shard_id, batch_size=batch_size)

        tracemalloc.start()
        t_start = time.perf_counter()
        recovery_report = live.retract_shard(target_shard, reason="recovery_cost_benchmark")
        recovery_ms = (time.perf_counter() - t_start) * 1000.0
        _current, recovery_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    finally:
        live.close()

    valid_batches = [(bid, sid, recs) for bid, sid, recs in batches if sid != target_shard]
    reference = WreckPegPipeline(db_path=":memory:")
    try:
        tracemalloc.start()
        t_start = time.perf_counter()
        for batch_id, shard_id, records in valid_batches:
            reference.process_batch(batch_id, records, rule_epoch=rule_epoch, shard_id=shard_id, batch_size=batch_size)
        replay_ms = (time.perf_counter() - t_start) * 1000.0
        _current, replay_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    finally:
        reference.close()

    time_ratio = recovery_ms / max(replay_ms, 1e-6)
    memory_ratio = recovery_peak / max(replay_peak, 1)
    return {
        "slot_count": slot_count,
        "batches_per_slot": batches_per_slot,
        "records_per_batch": records_per_batch,
        "total_batches": len(batches),
        "replayed_batches": recovery_report["archived_batch_count"],
        "recovery_elapsed_ms": round(recovery_ms, 3),
        "ordered_replay_elapsed_ms": round(replay_ms, 3),
        "recovery_peak_kb": round(recovery_peak / 1024.0, 2),
        "ordered_replay_peak_kb": round(replay_peak / 1024.0, 2),
        "time_ratio": round(time_ratio, 4),
        "memory_ratio": round(memory_ratio, 4),
        "cap_ratio": cap_ratio,
        "within_cap": time_ratio <= cap_ratio and memory_ratio <= cap_ratio,
    }
