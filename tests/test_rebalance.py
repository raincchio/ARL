"""Rebalance planning and preservation of per-rank response normalization (CPU)."""
import os
import unittest
from unittest.mock import patch

import torch

from arl.algorithms.loop import _with_resp_weight, plan_rebalance, slice_substeps
from arl.grpo import _should_rebalance_datums_across_ranks
from arl.models.types import Datum, ModelInput, TensorData


def datum(length, active=True):
    return Datum(ModelInput.from_ints([1] * length), {
        "advantages": TensorData.from_torch(torch.ones(length) if active else torch.zeros(length))})


class RebalanceTests(unittest.TestCase):
    def test_every_datum_assigned_once_and_load_reduced(self):
        costs = [[900, 850, 800], [400, 380, 360], [250, 240, 230], [120, 110, 100]]
        assign = plan_rebalance(costs)
        self.assertEqual(sorted(x for xs in assign for x in xs),
                         [(r, i) for r, xs in enumerate(costs) for i in range(len(xs))])
        self.assertLess(max(sum(costs[r][i] for r, i in xs) for xs in assign),
                        max(map(sum, costs)))
        self.assertEqual(assign, plan_rebalance(costs))

    def test_original_response_weights_preserve_objective_after_moving(self):
        batches = [[datum(100), datum(80), datum(60)], [datum(10), datum(10, False)]]
        weighted = [_with_resp_weight(b) for b in batches]
        assign = plan_rebalance([[d.model_input.length for d in b] for b in batches])
        contributions = [[float(d.loss_fn_inputs['advantages'].to_torch().sum()) for d in b]
                         for b in batches]
        original = sum(sum(xs) / sum(bool(x) for x in xs) for xs in contributions)
        moved = sum(contributions[r][i] * float(weighted[r][i].loss_fn_inputs['resp_weight'].to_torch()[0])
                    for xs in assign for r, i in xs)
        self.assertAlmostEqual(original, moved)
        naive = sum(sum(contributions[r][i] for r, i in xs) /
                    max(1, sum(bool(contributions[r][i]) for r, i in xs)) for xs in assign)
        self.assertNotAlmostEqual(original, naive)

    def test_empty_and_zero_signal_ranks(self):
        self.assertEqual(plan_rebalance([[], []]), [[], []])
        self.assertEqual(_with_resp_weight([]), [])
        d = _with_resp_weight([datum(3, False)])[0]
        self.assertEqual(d.loss_fn_inputs['resp_weight'].to_torch().item(), 1.)

    def test_should_rebalance_datums_across_ranks_multi_sp(self):
        # Single-rank never rebalances.
        with patch.dict(os.environ, {"KERNEL_RL_SP_SIZE": "8"}, clear=False):
            self.assertFalse(_should_rebalance_datums_across_ranks(False, 1))
            self.assertFalse(_should_rebalance_datums_across_ranks(True, 1))
        # Static SP: multi-SP-group (world_size > sp_size > 1) enabled; single SP group skips.
        with patch.dict(os.environ, {"KERNEL_RL_SP_SIZE": "8", "KERNEL_RL_REBALANCE": "1",
                                     "KERNEL_RL_DYNAMIC_SP": "0"}, clear=False):
            self.assertTrue(_should_rebalance_datums_across_ranks(False, 16))
            self.assertTrue(_should_rebalance_datums_across_ranks(False, 32))
            self.assertFalse(_should_rebalance_datums_across_ranks(False, 8))
        # Dynamic SP: even world_size == max_sp benefits from rebalancing because short
        # datums run at smaller SP tiers (SP=1 / SP=4).
        with patch.dict(os.environ, {"KERNEL_RL_SP_SIZE": "8", "KERNEL_RL_REBALANCE": "1",
                                     "KERNEL_RL_DYNAMIC_SP": "1"}, clear=False):
            self.assertTrue(_should_rebalance_datums_across_ranks(False, 8))
            self.assertTrue(_should_rebalance_datums_across_ranks(False, 32))
        # KERNEL_RL_REBALANCE=0 disables non-carryover multi-SP rebalance, but carryover still runs.
        with patch.dict(os.environ, {"KERNEL_RL_SP_SIZE": "8", "KERNEL_RL_REBALANCE": "0"}, clear=False):
            self.assertFalse(_should_rebalance_datums_across_ranks(False, 32))
            self.assertTrue(_should_rebalance_datums_across_ranks(True, 32))
        # Non-SP (sp_size == 1) leaves non-carryover rebalancing to loop.rebalance_substep.
        with patch.dict(os.environ, {"KERNEL_RL_SP_SIZE": "1", "KERNEL_RL_SP16": "0", "KERNEL_RL_REBALANCE": "1"}, clear=False):
            self.assertFalse(_should_rebalance_datums_across_ranks(False, 16))
            self.assertTrue(_should_rebalance_datums_across_ranks(True, 16))

    def test_slice_substeps_never_emits_remainder_substep(self):
        self.assertEqual(slice_substeps([], 2), [])
        self.assertEqual(slice_substeps([1], 2), [[1]])
        self.assertEqual(slice_substeps([1, 2, 3, 4], 2), [[1, 2], [3, 4]])
        # Odd count previously produced 3 substeps ([1,2], [3,4], [5]); must stay 2.
        self.assertEqual(slice_substeps([1, 2, 3, 4, 5], 2), [[1, 2, 3], [4, 5]])
        self.assertEqual(slice_substeps([1, 2, 3, 4, 5, 6, 7], 3), [[1, 2, 3], [4, 5], [6, 7]])


if __name__ == '__main__':
    unittest.main()
