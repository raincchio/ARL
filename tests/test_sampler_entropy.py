"""Tests for rollout/sampler_entropy tracking and reduction."""

from __future__ import annotations

import asyncio
import math
from unittest.mock import patch

import pytest

from arl.agent.rollout import (
    RolloutParams,
    _Traj,
    _apply_carryover_to_traj,
    _extract_traj_carryover,
    _rollback_traj_turns,
    _rollout_metrics,
    _trim_traj_to_round,
    _turn_neg_lp,
    run_agent_rollout,
)
from arl.models.types import SampledSequence


class _DummyEnv:
    def __init__(self, first_pass_round=None, rounds_completed=2):
        self.first_pass_round = first_pass_round
        self.rounds_completed = rounds_completed
        self._trimmed_rounds = 0

    def summary(self):
        return {}

    def truncate_to_round(self, cap: int):
        self._trimmed_rounds = max(0, self.rounds_completed - cap - 1)
        return 1.0, {"meta/rounds_completed": cap + 1}

    def export_round_checkpoint(self, include_done: bool = False):
        if include_done:
            return {"done": True}
        return {
            "phase": "reflect",
            "keep_max_round": 0,
            "keep_reflect_at_max": False,
            "completed_rounds": 1,
        }


def test_turn_neg_lp_basic_and_mask_and_nonfinite():
    assert _turn_neg_lp(None, None) == (0.0, 0)
    assert _turn_neg_lp([], None) == (0.0, 0)

    neg_sum, cnt = _turn_neg_lp([-0.2, -0.8, -0.5], None)
    assert cnt == 3
    assert math.isclose(neg_sum, 1.5, rel_tol=1e-6)

    # Forced think_force_ids tokens have loss_mask=0.0 and placeholder logprob=0.0 -> excluded.
    neg_sum, cnt = _turn_neg_lp([-0.2, 0.0, 0.0, -0.6], [1.0, 0.0, 0.0, 1.0])
    assert cnt == 2
    assert math.isclose(neg_sum, 0.8, rel_tol=1e-6)

    # Non-finite logprobs are ignored safely.
    neg_sum, cnt = _turn_neg_lp([-0.4, float("nan"), float("-inf"), -0.6], [1.0, 1.0, 1.0, 1.0])
    assert cnt == 2
    assert math.isclose(neg_sum, 1.0, rel_tol=1e-6)


def test_rollout_metrics_sampler_entropy_single_rank_and_filtering():
    t_ok = _Traj(env=_DummyEnv(), group=0, tid=0, task_key="a")
    t_ok.resp_lens = [2, 3]
    t_ok.turn_neg_lp = [(0.6, 2), (1.2, 3)]  # sum=1.8, tok=5

    # Truncated trajectory dropped for training still counts toward rollout/sampler_entropy.
    t_trunc = _Traj(env=_DummyEnv(), group=0, tid=1, task_key="a", dropped="truncated")
    t_trunc.resp_lens = [5]
    t_trunc.n_truncated = 1
    t_trunc.turn_neg_lp = [(2.2, 5)]  # sum=2.2, tok=5

    # Extra/buffered trajectories in _DROPPED_EXCLUDED are excluded.
    t_extra = _Traj(env=_DummyEnv(), group=0, tid=2, task_key="a", dropped="extra_sample")
    t_extra.resp_lens = [10]
    t_extra.turn_neg_lp = [(99.0, 10)]

    t_buf = _Traj(env=_DummyEnv(), group=1, tid=3, task_key="b", dropped="tail_extra_buffered")
    t_buf.resp_lens = [10]
    t_buf.turn_neg_lp = [(99.0, 10)]

    m = _rollout_metrics([t_ok, t_trunc, t_extra, t_buf], 0, 0, 0, 1, 0, 1.0, world_size=1)
    assert math.isclose(m["rollout/sampler_entropy"], (1.8 + 2.2) / (5 + 5), rel_tol=1e-6)


def test_rollout_metrics_omits_sampler_entropy_when_no_logprobs():
    t = _Traj(env=_DummyEnv(), group=0, tid=0, task_key="a")
    t.resp_lens = [4]
    t.turn_neg_lp = [(0.0, 0)]
    m = _rollout_metrics([t], 0, 0, 0, 0, 0, 1.0, world_size=1)
    assert "rollout/sampler_entropy" not in m


def test_rollout_metrics_multirank_token_weighted_even_on_empty_rank():
    # Rank 0 has 0 trajectories; remote ranks contribute 2 trunc / 10 resp, neg_lp_sum=6.0, lp_tok=20.
    with patch(
        "arl.agent.rollout.dist_utils.all_reduce_sum_list_gloo",
        return_value=[2.0, 10.0, 6.0, 20.0],
    ) as mock_ar:
        m = _rollout_metrics([], 0, 0, 0, 0, 0, 1.0, world_size=4)
    mock_ar.assert_called_once_with([0.0, 0.0, 0.0, 0.0])
    assert math.isclose(m["rollout/truncated_rate"], 0.2, rel_tol=1e-6)
    assert math.isclose(m["rollout/sampler_entropy"], 0.3, rel_tol=1e-6)


def test_trim_rollback_and_carryover_preserve_turn_neg_lp():
    t = _Traj(env=_DummyEnv(rounds_completed=2), group=0, tid=0, task_key="a")
    t.resp_lens = [10, 20, 30]
    t.prompt_lens = [100, 120, 150]
    t.turn_metrics = [{"format_ok": 1.0}, {"format_ok": 1.0}, {"format_ok": 1.0}]
    t.turn_round_info = [
        (0, False, 5, 5, False, False, False),
        (0, True, 5, 5, False, False, False),
        (1, False, 5, 5, False, False, False),
    ]
    t.turn_neg_lp = [(2.0, 10), (6.0, 20), (15.0, 30)]
    t.turns = 3

    # Rollback to round 0 solve only.
    _rollback_traj_turns(t, keep_max_round=0, keep_reflect_at_max=False)
    assert t.turn_neg_lp == [(2.0, 10)]

    # Carryover extract & restore on completed trajectory.
    t.done = True
    co = _extract_traj_carryover(t)
    assert co is not None
    assert co.turn_neg_lp == [(2.0, 10)]
    t2 = _Traj(env=_DummyEnv(), group=0, tid=0, task_key="a")
    _apply_carryover_to_traj(t2, co)
    assert t2.turn_neg_lp == [(2.0, 10)]

    # Trim to round 0 solve on multi-round trajectory.
    t3 = _Traj(env=_DummyEnv(rounds_completed=2), group=0, tid=1, task_key="a")
    t3.resp_lens = [10, 20, 30]
    t3.prompt_lens = [100, 120, 150]
    t3.turn_metrics = [{}, {}, {}]
    t3.turn_round_info = [
        (0, False, 5, 5, False, False, False),
        (0, True, 5, 5, False, False, False),
        (1, False, 5, 5, False, False, False),
    ]
    t3.turn_neg_lp = [(2.0, 10), (6.0, 20), (15.0, 30)]
    _trim_traj_to_round(t3, cap=0)
    assert t3.turn_neg_lp == [(2.0, 10)]


def test_run_agent_rollout_end_to_end_sampler_entropy():
    from test_swe_env import Renderer, Source, ce, record

    class EntropySampler:
        async def submit_and_poll(self, requests, **kwargs):
            await asyncio.sleep(0)
            out = []
            for r in requests:
                rid = r.extras["req_id"]
                if rid.endswith(":0"):
                    # Turn 0: truncated (masked out of PPO loss under truncated_turn="mask")
                    # AND includes an injected think_force token (loss_mask=0, lp=0.0).
                    # Genuine sampled tokens: -0.4, -0.6 -> neg_lp_sum=1.0, cnt=2.
                    seq = SampledSequence(
                        tokens=[10, 11, 12],
                        logprobs=[-0.4, 0.0, -0.6],
                        stop_reason="length",
                        loss_mask=[1.0, 0.0, 1.0],
                    )
                else:
                    # Turn 1: normal stop with 2 tokens (-0.2, -0.8 -> neg_lp_sum=1.0, cnt=2).
                    seq = SampledSequence(
                        tokens=[13, 14],
                        logprobs=[-0.2, -0.8],
                        stop_reason="stop",
                        loss_mask=[1.0, 1.0],
                    )
                out.append((rid, seq))
            return out

    result = asyncio.run(
        run_agent_rollout(
            [ce.SweTask.from_record(record())],
            Source(),
            EntropySampler(),
            Renderer(),
            RolloutParams(gen_cap=10, prompt_budget=100, group_size=2, truncated_turn="mask"),
            train=True,
        )
    )
    # Each trajectory has turn 0 (neg_lp=1.0, cnt=2) + turn 1 (neg_lp=1.0, cnt=2) -> mean=0.5.
    assert "rollout/sampler_entropy" in result.metrics
    assert math.isclose(result.metrics["rollout/sampler_entropy"], 0.5, rel_tol=1e-6)

