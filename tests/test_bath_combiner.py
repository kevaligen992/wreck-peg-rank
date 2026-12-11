"""Unit tests for bath_combiner fixed-point reduction and shifted-anchor second moments."""

from __future__ import annotations

import random
import unittest

from wreck_peg_rank.bath_combiner import (
    GradientContribution,
    merge_moment_states,
    merge_shard_reductions,
    moment_mean,
    moment_variance,
    reduce_contributions,
    reduce_shifted_moments,
)


def _sample_contributions() -> list[GradientContribution]:
    rng = random.Random(1418)
    items: list[GradientContribution] = []
    for idx in range(16):
        grad = tuple(rng.uniform(-0.7, 0.7) for _ in range(7))
        items.append(
            GradientContribution(
                canonical_key=(f"HULL-{idx:02d}", f"PEG-{idx % 3}", f"TANK-{idx % 4}"),
                shard_id=f"shard-{idx % 4}",
                rule_epoch="peg-v2.1",
                gate_weight=0.5 + (idx % 5) * 0.1,
                loss_value=rng.uniform(0.01, 0.25),
                score_value=rng.uniform(-1.5, 1.5),
                grad_vector=grad,
            )
        )
    return items


class TestBathCombiner(unittest.TestCase):
    def test_fixed_point_reduction_is_bit_identical_across_permutations(self) -> None:
        contribs = _sample_contributions()
        ref = reduce_contributions(contribs, rule_epoch="peg-v2.1", feature_dim=7)

        rng = random.Random(99)
        for _ in range(5):
            perm = list(contribs)
            rng.shuffle(perm)
            got = reduce_contributions(perm, rule_epoch="peg-v2.1", feature_dim=7)
            self.assertEqual(got.grad_sums_fp, ref.grad_sums_fp)
            self.assertEqual(got.loss_sum_fp, ref.loss_sum_fp)
            self.assertEqual(got.weight_sum_fp, ref.weight_sum_fp)
            self.assertEqual(got.canonical_digest, ref.canonical_digest)

    def test_sharded_merge_matches_single_and_full_reduction_exactly(self) -> None:
        contribs = _sample_contributions()
        full = reduce_contributions(contribs, rule_epoch="peg-v2.1", feature_dim=7)

        single_reds = [
            reduce_contributions([item], rule_epoch="peg-v2.1", feature_dim=7)
            for item in contribs
        ]
        merged_single = merge_shard_reductions(single_reds)

        by_shard: dict[str, list[GradientContribution]] = {}
        for item in contribs:
            by_shard.setdefault(item.shard_id, []).append(item)
        shard_reds = [
            reduce_contributions(by_shard[k], rule_epoch="peg-v2.1", feature_dim=7)
            for k in sorted(by_shard, reverse=True)
        ]
        merged_shards = merge_shard_reductions(shard_reds)

        self.assertEqual(merged_single.grad_sums_fp, full.grad_sums_fp)
        self.assertEqual(merged_shards.grad_sums_fp, full.grad_sums_fp)
        self.assertEqual(merged_shards.canonical_digest, full.canonical_digest)

    def test_shifted_moments_resist_large_offset_cancellation(self) -> None:
        base = 1e9
        deltas = [0.001, 0.002, 0.003, 0.004, 0.005]
        values = [base + d for d in deltas]
        state = reduce_shifted_moments(values)
        mean_val = moment_mean(state)
        var_val = moment_variance(state, ddof=0)
        # Verify immunity to 1e9^2 cancellation: exact float64 shifted variance matches to 1e-13.
        exact_centered_mean = sum(v - values[0] for v in values) / len(values)
        exact_var = sum(((v - values[0]) - exact_centered_mean) ** 2 for v in values) / len(values)
        self.assertAlmostEqual(mean_val - base, 0.003, places=6)
        self.assertAlmostEqual(var_val, exact_var, places=13)
        self.assertAlmostEqual(var_val, 2e-6, places=9)

    def test_shifted_moment_shard_merge_is_commutative_on_large_offsets(self) -> None:
        left = reduce_shifted_moments([1e9 + 0.001, 1e9 + 0.004, 1e9 + 0.002])
        right = reduce_shifted_moments([1e9 + 0.005, 1e9 + 0.003])
        lr = merge_moment_states(left, right)
        rl = merge_moment_states(right, left)
        whole = reduce_shifted_moments([1e9 + 0.001, 1e9 + 0.002, 1e9 + 0.003, 1e9 + 0.004, 1e9 + 0.005])
        self.assertEqual(lr.sum_delta_fp, rl.sum_delta_fp)
        self.assertEqual(lr.sum_sq_delta_fp, rl.sum_sq_delta_fp)
        self.assertAlmostEqual(moment_variance(lr), moment_variance(whole), places=11)

    def test_zero_weight_contributions_are_ignored(self) -> None:
        contribs = _sample_contributions()[:3]
        zero_item = GradientContribution(
            canonical_key=("HULL-ZERO", "PEG-0", "TANK-0"),
            shard_id="shard-zero",
            rule_epoch="peg-v2.1",
            gate_weight=0.0,
            loss_value=99.0,
            score_value=99.0,
            grad_vector=(10.0,) * 7,
        )
        r_clean = reduce_contributions(contribs, rule_epoch="peg-v2.1", feature_dim=7)
        r_with_zero = reduce_contributions(contribs + [zero_item], rule_epoch="peg-v2.1", feature_dim=7)
        self.assertEqual(r_clean.grad_sums_fp, r_with_zero.grad_sums_fp)
        self.assertEqual(r_clean.active_count, r_with_zero.active_count)

    def test_mismatched_epoch_merge_raises_value_error(self) -> None:
        c1 = _sample_contributions()[:2]
        r1 = reduce_contributions(c1, rule_epoch="peg-v2.1", feature_dim=7)
        r2 = reduce_contributions([], rule_epoch="peg-v2.2", feature_dim=7)
        with self.assertRaises(ValueError):
            merge_shard_reductions([r1, r2])


if __name__ == "__main__":
    unittest.main()
