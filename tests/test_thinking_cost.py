"""CPU coverage for thinking-only cost and both multi-turn rollout paths."""
import asyncio
from types import SimpleNamespace as NS
import unittest

from arl.algorithms.thinking_cost import thinking_cost, validate_thinking_cost


class Tokenizer:
    def encode(self, text, **kw):
        return {'</think>': [90, 91], '<think>': [89]}[text]


def response(tokens, mask=None):
    return NS(tokens=tokens, maybe_mask=mask)


class ThinkingCostTests(unittest.TestCase):
    def test_disabled_does_not_need_tokenizer(self):
        self.assertEqual(thinking_cost(None, None, 0), (0, 0.))

    def test_code_and_tags_are_excluded(self):
        n,c=thinking_cost(response([89,1,2,3,90,91,4,5]),Tokenizer(),.2)
        self.assertEqual(n,3)
        self.assertAlmostEqual(c,.2*3/8192)

    def test_injected_transition_is_excluded(self):
        n,c=thinking_cost(response([1,2,3,8,8,90,91,4,5],
                                 [1,1,1,0,0,0,0,1,1]),Tokenizer(),.2)
        self.assertEqual(n,3)
        self.assertAlmostEqual(c,.2*3/8192)

    def test_unclosed_prefix_and_empty_thinking(self):
        self.assertEqual(thinking_cost(response([1]*8192),Tokenizer(),.15),(8192,.15))
        self.assertEqual(thinking_cost(response([90,91,4,5]),Tokenizer(),.15),(0,0.))
        with self.assertRaises(ValueError):
            thinking_cost(response([1,2],[1]),Tokenizer(),.1)

    def test_free_allowance_boundary_and_validation(self):
        for n in (0, 4096, 8192, 8193, 16384):
            count, cost=thinking_cost(response([1]*n+[90,91,4]),Tokenizer(),.15,8192)
            self.assertEqual(count,n)
            self.assertAlmostEqual(cost,.15*max(0,n-8192)/8192)
        for free in (-1, .5, float('nan'), True):
            with self.assertRaises(ValueError):
                validate_thinking_cost(NS(think_cost_lambda=0,think_cost_free_tokens=free))

    def test_config_validation(self):
        validate_thinking_cost(NS(think_cost_lambda=0))
        validate_thinking_cost(NS(think_cost_lambda=.15, enable_thinking=True))
        validate_thinking_cost(NS(think_cost_lambda=-.15, enable_thinking=True))
        for lam in (float('-inf'), float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                validate_thinking_cost(NS(think_cost_lambda=lam, enable_thinking=True))
        with self.assertRaises(ValueError):
            validate_thinking_cost(NS(think_cost_lambda=.15, enable_thinking=False))

    def test_negative_lambda_rewards_only_tokens_above_each_reply_allowance(self):
        from arl.agent.rollout import _Traj
        traj = _Traj(env=None, group=0, tid=0, task_key='example', reward=1.)
        for tokens, expected in [(4096, 0.), (8192, 0.), (16384, -.001)]:
            _, cost = thinking_cost(response([1] * tokens), Tokenizer(), -.001, free_tokens=8192)
            self.assertAlmostEqual(cost, expected)
            traj.think_cost += cost
        self.assertAlmostEqual(traj.shaped_reward, 1.001)

    def test_trajectory_thinking_cost_and_trim_recomputation(self):
        from arl.algorithms.thinking_cost import trajectory_thinking_cost
        from arl.agent.rollout import _Traj, _trim_traj_to_round

        # 3 turns of 1000 valid think tokens each -> 3000 total; free_tokens=2048 deducted ONCE per task.
        self.assertAlmostEqual(
            trajectory_thinking_cost(3000, -0.01, free_tokens=2048),
            -0.01 * (3000 - 2048) / 8192.0,
        )
        self.assertEqual(trajectory_thinking_cost(2000, -0.01, free_tokens=2048), 0.0)

        # Trimming a multi-round trajectory recomputes trajectory-level think_cost from remaining rounds.
        traj = _Traj(env=None, group=0, tid=0, task_key='example', reward=1.0)
        traj.resp_lens = [10, 10, 10]
        traj.prompt_lens = [20, 30, 40]
        traj.turn_metrics = [{'format_ok': 1}, {'format_ok': 1}, {'format_ok': 1}]
        traj.turn_round_info = [
            (0, False, 1500, 1500, False, False, False),
            (0, True,  1000, 1000, False, False, False),
            (1, False, 2000, 2000, False, False, False),
        ]
        traj.think_tokens = 4500
        traj.billable_think_tokens = 4500
        traj.think_cost = trajectory_thinking_cost(4500, -0.05, free_tokens=2000)
        _trim_traj_to_round(traj, cap=0, format_reward_weight=0.0, think_cost_lambda=-0.05, think_cost_free_tokens=2000)
        # Only round 0 solve turn (1500 tokens) remains -> <= free_tokens=2000 -> cost becomes 0.0!
        self.assertEqual(traj.think_tokens, 1500)
        self.assertEqual(traj.billable_think_tokens, 1500)
        self.assertEqual(traj.think_cost, 0.0)


if __name__ == '__main__':
    unittest.main()
