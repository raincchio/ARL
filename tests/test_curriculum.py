"""Unit tests for the standalone automatic curriculum module (arl.algorithms.curriculum)."""

from __future__ import annotations

import json
import unittest

from arl.algorithms.curriculum import (
    CurriculumConfig,
    GroupOutcome,
    RoundBudgetController,
    TaskCurriculumScheduler,
    classify_difficulty,
    compute_group_outcomes,
    group_has_signal,
    rewards_have_signal,
)


class CurriculumClassificationTests(unittest.TestCase):
    def test_difficulty_classification_by_first_pass_round(self):
        self.assertEqual(classify_difficulty(0, meta_rounds=4), "easy")
        self.assertEqual(classify_difficulty(1, meta_rounds=4), "medium")
        self.assertEqual(classify_difficulty(2, meta_rounds=4), "medium")
        self.assertEqual(classify_difficulty(3, meta_rounds=4), "hard")
        self.assertEqual(classify_difficulty(None, meta_rounds=4), "unsolved")

    def test_rewards_have_signal(self):
        self.assertFalse(rewards_have_signal([]))
        self.assertFalse(rewards_have_signal([1.0]))
        self.assertFalse(rewards_have_signal([1.0, 1.0, 1.0]))
        self.assertFalse(rewards_have_signal([0.0, 0.0]))
        self.assertTrue(rewards_have_signal([1.0, 0.0]))
        self.assertTrue(rewards_have_signal([0.8, 0.0, 0.8]))


class RoundBudgetControllerTests(unittest.TestCase):
    def test_max_refills_per_slot_caps_replacement_to_one(self):
        # batch_size=2, group_size=2, meta_rounds=4 -> target=16, max_refills_per_slot=1.
        ctrl = RoundBudgetController(
            group_size=2,
            meta_rounds=4,
            early_stop_on_pass=True,
            target_rounds=16,
            max_active_groups=2,
            total_tasks=10,
            max_refills_per_slot=1,
            filter_zero_signal=True,
        )
        self.assertEqual(ctrl.admitted_count, 2)
        self.assertEqual(ctrl.active_groups, {0, 1})

        # Slot 0 finishes early at R0 with signal (1 pass, 1 fail -> 2 rounds) -> draws 1 refill (group 2).
        admitted, cancelled = ctrl.on_group_completed(0, [(0, 1, 0, 1.0), (1, 1, None, 0.0)])
        self.assertEqual(admitted, [2])
        self.assertEqual(cancelled, [])
        self.assertEqual(ctrl.slot_depth[2], 1)
        self.assertEqual(ctrl.effective_completed_rounds, 2)
        self.assertFalse(ctrl.admission_closed)

        # Group 2 (refill, depth=1) ALSO finishes early at R0 -> must NOT draw a 2nd refill!
        admitted, cancelled = ctrl.on_group_completed(2, [(4, 1, 0, 1.0), (5, 1, None, 0.0)])
        self.assertEqual(admitted, [])
        self.assertEqual(cancelled, [])
        self.assertEqual(ctrl.effective_completed_rounds, 4)
        self.assertFalse(ctrl.admission_closed)  # slot 1 (depth 0) is still active

        # Slot 1 finishes early at R0 -> draws its 1 refill (group 3, depth=1); now no depth-0 slots remain!
        admitted, cancelled = ctrl.on_group_completed(1, [(2, 1, 0, 1.0), (3, 1, None, 0.0)])
        self.assertEqual(admitted, [3])
        self.assertEqual(cancelled, [])
        self.assertTrue(ctrl.admission_closed)

        # Group 3 (depth=1) finishes -> no more refills, total admitted strictly capped at 4 (2 * (1 + 1)).
        admitted, cancelled = ctrl.on_group_completed(3, [(6, 1, 0, 1.0), (7, 1, None, 0.0)])
        self.assertEqual(admitted, [])
        self.assertEqual(cancelled, [])
        self.assertEqual(ctrl.admitted_count, 4)
        self.assertEqual(ctrl.refills_dispatched, 2)
        self.assertEqual(ctrl.effective_completed_rounds, 8)

    def test_zero_signal_groups_do_not_consume_effective_budget_and_trigger_refill(self):
        ctrl = RoundBudgetController(
            group_size=2,
            meta_rounds=4,
            early_stop_on_pass=True,
            target_rounds=16,
            max_active_groups=2,
            total_tasks=4,
            max_refills_per_slot=1,
            filter_zero_signal=True,
        )
        # Group 0: all-fail across all 4 rounds -> 8 raw rounds, 0 effective rounds -> triggers 1 refill!
        admitted, cancelled = ctrl.on_group_completed(0, [(0, 4, None, 0.0), (1, 4, None, 0.0)])
        self.assertEqual(admitted, [2])
        self.assertEqual(cancelled, [])
        self.assertEqual(ctrl.raw_completed_rounds, 8)
        self.assertEqual(ctrl.effective_completed_rounds, 0)
        self.assertEqual(ctrl.zero_signal_groups, 1)

        # Group 1: all-pass at R0 -> 2 raw rounds, 0 effective rounds -> triggers 1 refill!
        admitted, cancelled = ctrl.on_group_completed(1, [(2, 1, 0, 1.0), (3, 1, 0, 1.0)])
        self.assertEqual(admitted, [3])
        self.assertEqual(ctrl.raw_completed_rounds, 10)
        self.assertEqual(ctrl.effective_completed_rounds, 0)
        self.assertEqual(ctrl.zero_signal_groups, 2)
        self.assertTrue(ctrl.admission_closed)

    def test_reaching_target_cancels_remaining_active_groups(self):
        ctrl = RoundBudgetController(
            group_size=2,
            meta_rounds=4,
            early_stop_on_pass=True,
            target_rounds=8,
            max_active_groups=2,
            total_tasks=4,
            max_refills_per_slot=1,
            filter_zero_signal=True,
        )
        # Group 0 finishes all 4 rounds with signal -> 8 effective rounds >= target (8) -> cancels group 1!
        admitted, cancelled = ctrl.on_group_completed(0, [(0, 4, 3, 0.512), (1, 4, None, 0.0)])
        self.assertEqual(admitted, [])
        self.assertEqual(cancelled, [1])
        self.assertTrue(ctrl.budget_reached)
        self.assertTrue(ctrl.admission_closed)
        self.assertEqual(ctrl.cancelled_groups, {1})


class TaskCurriculumSchedulerTests(unittest.TestCase):
    def test_mastery_downweighting_and_frontier_priority(self):
        cfg = CurriculumConfig(
            meta_rounds=4,
            max_refills_per_slot=1,
            mastery_decay=0.25,
            partial_r0_decay=0.7,
            frontier_weight=1.5,
            unsolved_weight=1.0,
            min_weight=0.05,
        )
        sched = TaskCurriculumScheduler(n_tasks=6, num_epochs=3, seed=42, cfg=cfg)
        self.assertEqual(sched.total_budget, 18)
        self.assertEqual(sched.candidate_pool_size(batch_size=2), 4)

        candidates = [0, 1, 2, 3]
        outcomes = {
            # Task 0: R0 all-pass -> mastered, weight decays 1.0 -> 0.25
            0: GroupOutcome(0, n_valid=4, n_passed=4, first_pass_round=0, raw_rounds=4,
                            has_signal=False, effective_rounds=0, difficulty="easy"),
            # Task 1: R1 pass -> reflective frontier, weight -> 1.5
            1: GroupOutcome(1, n_valid=4, n_passed=2, first_pass_round=1, raw_rounds=8,
                            has_signal=True, effective_rounds=8, difficulty="medium"),
            # Task 2: all-fail -> unsolved, weight -> 1.0
            2: GroupOutcome(2, n_valid=4, n_passed=0, first_pass_round=None, raw_rounds=16,
                            has_signal=False, effective_rounds=0, difficulty="unsolved"),
        }
        # Group 3 was cancelled -> must NOT be consumed or updated!
        metrics = sched.record_batch_outcomes(
            candidates,
            admitted_groups=4,
            cancelled_groups=[3],
            group_outcomes=outcomes,
            batch_size=2,
        )
        self.assertEqual(sched.tasks_consumed, 3)
        self.assertAlmostEqual(sched.records[0].weight, 0.25)
        self.assertTrue(sched.records[0].mastered)
        self.assertEqual(sched.records[0].r0_mastery_streak, 1)
        self.assertAlmostEqual(sched.records[1].weight, 1.5)
        self.assertFalse(sched.records[1].mastered)
        self.assertAlmostEqual(sched.records[2].weight, 1.0)
        # Task 3 was cancelled so attempts stays 0 and weight stays 1.0.
        self.assertEqual(sched.records[3].attempts, 0)
        self.assertAlmostEqual(sched.records[3].weight, 1.0)
        self.assertAlmostEqual(metrics["curriculum/batch_easy_frac"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["curriculum/batch_medium_frac"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["curriculum/batch_unsolved_frac"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["curriculum/batch_zero_signal_frac"], 2.0 / 3.0)

        # Repeated R0 mastery decays down to min_weight floor.
        for _ in range(5):
            sched.record_batch_outcomes(
                [0], admitted_groups=1, cancelled_groups=[], group_outcomes={0: outcomes[0]}, batch_size=1
            )
        self.assertAlmostEqual(sched.records[0].weight, 0.05)

        # Verify frontier task (weight 1.5) is sampled far more often than mastered task (weight 0.05).
        picked_counts = {0: 0, 1: 0}
        for _ in range(200):
            draw = sched.sample_candidates(batch_size=1)[:1]
            if draw[0] in picked_counts:
                picked_counts[draw[0]] += 1
        self.assertGreater(picked_counts[1], picked_counts[0] * 5)

    def test_checkpoint_state_dict_roundtrip_is_deterministic(self):
        sched1 = TaskCurriculumScheduler(n_tasks=8, num_epochs=2, seed=7)
        sched1.sample_candidates(batch_size=2)
        sched1.record_batch_outcomes(
            [0, 1],
            admitted_groups=2,
            cancelled_groups=[],
            group_outcomes={
                0: GroupOutcome(0, 2, 2, 0, 2, False, 0, "easy"),
                1: GroupOutcome(1, 2, 1, 2, 6, True, 6, "medium"),
            },
            batch_size=2,
        )
        # Round-trip through JSON (like checkpoint loop_state).
        serialized = json.loads(json.dumps(sched1.state_dict()))
        sched2 = TaskCurriculumScheduler(n_tasks=8, num_epochs=2, seed=999)
        sched2.load_state_dict(serialized)
        self.assertEqual(sched1.sample_candidates(batch_size=2), sched2.sample_candidates(batch_size=2))
        self.assertEqual(sched1.tasks_consumed, sched2.tasks_consumed)
        self.assertAlmostEqual(sched1.records[0].weight, sched2.records[0].weight)
        self.assertAlmostEqual(sched1.records[1].weight, sched2.records[1].weight)

    def test_compute_group_outcomes_respects_cancelled_and_zero_signal(self):
        rows = [
            # Group 0: R0 partial pass (has signal)
            (0, "t0", 1.0, 1, 0, True),
            (0, "t0", 0.0, 1, None, False),
            # Group 1: R0 all-pass (zero signal)
            (1, "t1", 1.0, 1, 0, True),
            (1, "t1", 1.0, 1, 0, True),
            # Group 2: cancelled
            (2, "t2", 0.0, 1, None, False),
        ]
        outcomes = compute_group_outcomes(
            rows, meta_rounds=4, cancelled_groups=[2], group_caps={0: 0, 1: 0}, filter_zero_signal=True
        )
        self.assertEqual(set(outcomes), {0, 1})
        self.assertTrue(outcomes[0].has_signal)
        self.assertEqual(outcomes[0].effective_rounds, 2)
        self.assertEqual(outcomes[0].difficulty, "easy")
        self.assertFalse(outcomes[1].has_signal)
        self.assertEqual(outcomes[1].effective_rounds, 0)
        self.assertEqual(outcomes[1].raw_rounds, 2)

    def test_r0_all_pass_is_filtered_even_with_shaped_reward_differences(self):
        # Shaped rewards differ due to think_cost_lambda / format_reward,
        # but every sibling passed at Round 0 -> must still be treated as zero-signal.
        self.assertFalse(
            group_has_signal([1.08, 1.12, 1.07], n_valid=3, pass_rounds=[0, 0, 0], n_passed=3, first_pass_round=0)
        )
        # Partial R0 pass still has signal.
        self.assertTrue(
            group_has_signal([1.08, 0.09], n_valid=2, pass_rounds=[0], n_passed=1, first_pass_round=0)
        )
        # Mixed R0 / R1 pass still has signal.
        self.assertTrue(
            group_has_signal([1.08, 0.88], n_valid=2, pass_rounds=[0, 1], n_passed=2, first_pass_round=0)
        )

        rows = [
            # Group 0: R0 all-pass with different shaped rewards -> filtered (zero signal)
            (0, "t0", 1.08, 1, 0, True),
            (0, "t0", 1.15, 1, 0, True),
            (0, "t0", 1.06, 1, 0, True),
            # Group 1: R0 partial pass -> kept
            (1, "t1", 1.09, 1, 0, True),
            (1, "t1", 0.08, 1, None, False),
            (1, "t1", 1.11, 1, 0, True),
        ]
        outcomes = compute_group_outcomes(rows, meta_rounds=4, group_caps={0: 0, 1: 0}, filter_zero_signal=True)
        self.assertFalse(outcomes[0].has_signal)
        self.assertEqual(outcomes[0].effective_rounds, 0)
        self.assertTrue(outcomes[1].has_signal)
        self.assertEqual(outcomes[1].effective_rounds, 3)

        ctrl = RoundBudgetController(
            group_size=3,
            meta_rounds=4,
            early_stop_on_pass=True,
            target_rounds=24,
            max_active_groups=2,
            total_tasks=4,
            max_refills_per_slot=1,
            filter_zero_signal=True,
        )
        admitted, cancelled = ctrl.on_group_completed(
            0, [(0, 1, 0, 1.08), (1, 1, 0, 1.15), (2, 1, 0, 1.06)]
        )
        self.assertEqual(admitted, [2])
        self.assertEqual(cancelled, [])
        self.assertEqual(ctrl.effective_completed_rounds, 0)
        self.assertEqual(ctrl.zero_signal_groups, 1)

        # When filter_r0_all_pass=False, shaped-reward differences still count as signal.
        self.assertTrue(
            group_has_signal(
                [1.08, 1.12, 1.07],
                n_valid=3,
                pass_rounds=[0, 0, 0],
                n_passed=3,
                first_pass_round=0,
                filter_r0_all_pass=False,
            )
        )
        outcomes_no_r0 = compute_group_outcomes(
            rows, meta_rounds=4, group_caps={0: 0, 1: 0}, filter_zero_signal=True, filter_r0_all_pass=False
        )
        self.assertTrue(outcomes_no_r0[0].has_signal)
        self.assertEqual(outcomes_no_r0[0].effective_rounds, 3)

    def test_all_fail_is_filtered_even_with_shaped_reward_differences(self):
        # Shaped rewards differ due to think_cost_lambda / format_reward,
        # but no sibling passed any round -> must still be treated as zero-signal by default.
        self.assertFalse(
            group_has_signal([0.04, 0.12, 0.08], n_valid=3, pass_rounds=[], n_passed=0, first_pass_round=None)
        )
        # Passing in the final round (R3) for at least one sibling still has signal.
        self.assertTrue(
            group_has_signal([0.55, 0.09], n_valid=2, pass_rounds=[3], n_passed=1, first_pass_round=3)
        )

        rows = [
            # Group 0: R4 all-fail with different shaped rewards -> filtered (zero signal)
            (0, "t0", 0.04, 4, None, False),
            (0, "t0", 0.12, 4, None, False),
            (0, "t0", 0.08, 4, None, False),
            # Group 1: R3 partial pass -> kept
            (1, "t1", 0.56, 4, 3, True),
            (1, "t1", 0.07, 4, None, False),
            (1, "t1", 0.09, 4, None, False),
        ]
        outcomes = compute_group_outcomes(rows, meta_rounds=4, group_caps={1: 3}, filter_zero_signal=True)
        self.assertFalse(outcomes[0].has_signal)
        self.assertEqual(outcomes[0].effective_rounds, 0)
        self.assertEqual(outcomes[0].difficulty, "unsolved")
        self.assertTrue(outcomes[1].has_signal)
        self.assertEqual(outcomes[1].effective_rounds, 12)

        ctrl = RoundBudgetController(
            group_size=3,
            meta_rounds=4,
            early_stop_on_pass=True,
            target_rounds=24,
            max_active_groups=2,
            total_tasks=4,
            max_refills_per_slot=1,
            filter_zero_signal=True,
        )
        admitted, cancelled = ctrl.on_group_completed(
            0, [(0, 4, None, 0.04), (1, 4, None, 0.12), (2, 4, None, 0.08)]
        )
        self.assertEqual(admitted, [2])
        self.assertEqual(cancelled, [])
        self.assertEqual(ctrl.effective_completed_rounds, 0)
        self.assertEqual(ctrl.zero_signal_groups, 1)

        # When filter_all_fail=False, shaped-reward differences still count as signal.
        self.assertTrue(
            group_has_signal(
                [0.04, 0.12, 0.08],
                n_valid=3,
                pass_rounds=[],
                n_passed=0,
                first_pass_round=None,
                filter_all_fail=False,
            )
        )
        outcomes_keep_fail = compute_group_outcomes(
            rows, meta_rounds=4, group_caps={1: 3}, filter_zero_signal=True, filter_all_fail=False
        )
        self.assertTrue(outcomes_keep_fail[0].has_signal)
        self.assertEqual(outcomes_keep_fail[0].effective_rounds, 12)


if __name__ == "__main__":
    unittest.main()
