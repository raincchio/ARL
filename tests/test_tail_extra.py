"""Tests for multi-node tail-wait extra rollout + off-policy round-boundary carry-over."""

from __future__ import annotations

import asyncio
from collections import deque
import os
from pathlib import Path
import socket
import tempfile
import unittest

import numpy as np
import torch.distributed as dist
import torch.multiprocessing as mp

from arl.algorithms.curriculum import GroupOutcome, TaskCurriculumScheduler, CurriculumConfig
from arl.algorithms.tail_extra import (
    PrimaryCutoffController,
    ReadyExtraGroup,
    SuspendedGroup,
    TailExtraController,
    node_local_siblings,
    rebalance_datums_across_ranks,
)
from arl.grpo import (
    GRPOConfig,
    _merge_ready_groups_into_result,
    _prepare_tail_extra_step,
)
from arl.harnesses.meta_reflective import MetaHarnessConfig, MetaHarnessEnv
from arl.models.sampling_rpc import _GroupSelection, _RolloutBarrier


class _FakeInnerEnv:
    """Minimal multi-turn inner env with optional per-step delay for testing."""

    def __init__(
        self,
        *,
        round_idx: int,
        injected_context: str = "",
        reward: float = 0.0,
        turns_to_submit: int = 1,
        step_delay: float = 0.0,
    ):
        self.round_idx = round_idx
        self.injected_context = injected_context
        self._reward = reward
        self._turns_to_submit = turns_to_submit
        self._step_delay = step_delay
        self._turns = 0
        self.done = False
        self.closed = False
        self.tools = []
        self._msgs = [{"role": "user", "content": f"round={round_idx}\n{injected_context}"}]

    async def reset(self):
        return None

    def messages(self, aggressiveness: int = 0):
        return list(self._msgs)

    async def step(self, text: str, *, truncated: bool = False):
        if self._step_delay > 0:
            await asyncio.sleep(self._step_delay)
        self._turns += 1
        self._msgs.append({"role": "assistant", "content": text})
        done = self._turns >= self._turns_to_submit
        self.done = done
        from types import SimpleNamespace

        return SimpleNamespace(
            reward=self._reward if done else 0.0,
            done=done,
            tool_results=[],
            metrics={"resolved": float(self._reward >= 1.0)} if done else {},
            infra_error=False,
        )

    async def finish(self, reason: str = ""):
        self.done = True
        from types import SimpleNamespace

        return SimpleNamespace(
            reward=0.0,
            done=True,
            tool_results=[],
            metrics={"resolved": 0.0},
            infra_error=False,
        )

    def summary(self):
        return {
            "exit_status": "Submitted" if self.done else "aborted",
            "turns": self._turns,
            "grade": {"resolved": self._reward >= 1.0, "rl_feedback": f"r{self.round_idx} fb"},
        }

    async def close(self):
        self.closed = True


class _FakeRenderer:
    tokenizer = None

    def stop_token_ids(self):
        return []

    def fit(self, env, prompt_budget, max_aggressiveness):
        msgs = env.messages(0)
        text = "\n".join(m["content"] for m in msgs)
        # Distinct deterministic prefix per round so prefix-merge separates rounds cleanly.
        ids = [100 + len(text) % 50, 200 + len(msgs)]
        return ids, text, 0

    def continue_prompt(self, env, prev_ids, prev_text, last_resp_ids, prompt_budget):
        msgs = env.messages(0)
        text = "\n".join(m["content"] for m in msgs)
        if text.startswith(prev_text):
            return list(prev_ids) + list(last_resp_ids) + [9], text
        return None

    def decode(self, tokens):
        return "<summary>Status: FAILED\nTried: x\nFeedback: y\nFindings: z</summary>"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _multinode_tail_extra_worker(rank: int, world_size: int, port: int, mode: str, out_dir: str):
    """Run a real 2-node (2-rank, LOCAL_WORLD_SIZE=1) Gloo + sampling_rpc rollout."""
    import pickle
    from arl.agent.rollout import RolloutParams, run_agent_rollout
    from arl.algorithms.ppo_data import finalize_ppo_data
    from arl.algorithms.rollout_data import validate_rollout
    from arl.models.dist_sampling import DistributedSamplingClient
    from arl.models.types import SampledSequence
    from arl.utils import distributed as dist_utils

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"
    os.environ["LOCAL_WORLD_SIZE"] = "1"
    os.environ["GROUP_RANK"] = str(rank)
    os.environ["GROUP_WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["KERNEL_RL_BARRIER_POLL_SEC"] = "0.1"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{os.path.join(out_dir, 'rdzv')}",
        rank=rank,
        world_size=world_size,
    )
    dist_utils.gloo_group()

    class _FakeDistClient(DistributedSamplingClient):
        def __init__(self):
            self.engine = object()  # Every node leader owns a local engine.
            self._rank = rank
            self._world_size = world_size
            self._inflight = {}
            self._affinity_namespace = "ns"
            self._affinity_scope_seq = 0
            self._scope_affinities = {}
            self._request_scopes = {}
            self._per_node_engines = True

        async def _one(self, request):
            toks = [11, 12]
            seq_len = len(request.prompt_ids) + len(toks)
            routing = np.arange(seq_len * 2, dtype=np.int16).reshape(seq_len, 2)
            return SampledSequence(
                tokens=toks,
                logprobs=[-0.2, -0.3],
                stop_reason="stop",
                routed_experts=routing,
            )

    opened_rounds: list[tuple[str, int, str]] = []

    class _Source:
        def __init__(self, step_tag: str):
            self.step_tag = step_tag

        def task_key(self, task):
            return task

        def make_env(self, task, uid):
            sib = int(uid.rsplit("-", 1)[-1])
            cfg = MetaHarnessConfig(num_rounds=4, reward_gamma=0.8, early_stop_on_pass=True)

            def make_inner(r: int, inj: str):
                opened_rounds.append((task, r, self.step_tag))
                # Primary task-0:
                #   sibling 0 (on Node 0, rank 0) is a slow long-tail straggler (fails R0..R3 slowly)
                #   sibling 1 (on Node 1, rank 1) finishes fast (fails R0..R3 quickly -> Node 1 becomes idle!)
                if task == "primary-0":
                    if sib == 0:
                        return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=1.0 if r == 3 else 0.0, turns_to_submit=2, step_delay=0.12)
                    return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=0.0, turns_to_submit=1, step_delay=0.005)
                # Extra task-A: fast whole group on Node 1 -> completes fully before primary-0 finishes!
                if task == "extra-A":
                    rw = 1.0 if (sib == 0 and r == 0) else 0.0
                    return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=rw, turns_to_submit=1, step_delay=0.005)
                # Extra task-B: completes R0 quickly on Node 1, then hangs in R1 -> gets frozen at R0 boundary!
                if task == "extra-B":
                    if self.step_tag == "step0":
                        delay = 0.005 if r == 0 else 5.0
                        return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=0.0, turns_to_submit=1, step_delay=delay)
                    # On step1 resume: finish R1 cleanly with signal!
                    rw = 1.0 if (sib == 0 and r == 1) else 0.0
                    return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=rw, turns_to_submit=1, step_delay=0.005)
                # Primary task-1 in step1 (or fast primary tasks in cutoff mode)
                if task == "straggler-3":
                    if self.step_tag == "step0":
                        delay = 0.005 if r == 0 else 5.0
                        return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=0.0, turns_to_submit=1, step_delay=delay)
                    rw = 1.0 if (sib == 0 and r == 1) else 0.0
                    return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=rw, turns_to_submit=1, step_delay=0.005)
                rw = 1.0 if (sib == 0 and r == 0) else 0.0
                return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=rw, turns_to_submit=1, step_delay=0.005)

            return MetaHarnessEnv(make_inner, cfg, inner_harness_name="mini_swe_agent")

    async def _run():
        client = _FakeDistClient()
        renderer = _FakeRenderer()
        if mode == "cutoff":
            import time as _t
            t0 = _t.monotonic()
            params0 = RolloutParams(
                gen_cap=64,
                prompt_budget=4096,
                group_size=2,
                extra_samples=0,
                poll_seconds=0.01,
                shard_trajectories=True,
                meta_early_stop=True,
                meta_rounds=4,
                curriculum_filter_zero_signal=True,
                tail_extra_enabled=False,
                tail_cutoff_min_completed_ratio=0.75,
                tail_cutoff_grace_sec=0.08,
                tail_extra_step_idx=0,
                tail_extra_task_indices=[100, 101, 102, 103],
            )
            res0 = await run_agent_rollout(
                ["fast-0", "fast-1", "fast-2", "straggler-3"],
                _Source("step0"),
                client,
                renderer,
                params0,
                train=True,
                uid_prefix="c0-",
            )
            wall0 = _t.monotonic() - t0
            validate_rollout(res0)
            assert wall0 < 3.5, f"cutoff did not interrupt 5s straggler (wall={wall0:.2f}s)"
            assert res0.metrics.get("rollout/tail_cutoff/fired") == 1.0
            assert 3 in res0.cancelled_groups
            assert [g.task_idx for g in res0.extra_suspended_groups] == [103]
            sg = res0.extra_suspended_groups[0]
            assert sg.owner_node == -1
            assert sg.origin_step == 0
            assert sg.node_counts == {0: 1, 1: 1}, f"unexpected node_counts: {sg.node_counts}"
            assert (3,) not in set(res0.groups)

            # Step 1: resume globally-sharded straggler-3 across BOTH nodes from Round 1!
            params1 = RolloutParams(
                gen_cap=64,
                prompt_budget=4096,
                group_size=2,
                extra_samples=0,
                poll_seconds=0.01,
                shard_trajectories=True,
                meta_early_stop=True,
                meta_rounds=4,
                curriculum_filter_zero_signal=True,
                tail_extra_enabled=False,
                tail_cutoff_min_completed_ratio=0.75,
                tail_cutoff_grace_sec=0.0,
                tail_extra_resumed_groups={0: sg},
                tail_extra_step_idx=1,
                tail_extra_task_indices=[103, 104],
            )
            res1 = await run_agent_rollout(
                ["straggler-3", "fast-4"],
                _Source("step1"),
                client,
                renderer,
                params1,
                train=True,
                uid_prefix="c1-",
            )
            validate_rollout(res1)
            step1_s3_rounds = [r for (tk, r, st) in opened_rounds if tk == "straggler-3" and st == "step1"]
            assert step1_s3_rounds == [1], f"rank {rank} expected straggler-3 to resume at R1 only, got {step1_s3_rounds}"
            data, _ = finalize_ppo_data(
                res1.datums, res1.returns, whiten=True, groups=res1.groups, units=res1.units,
                group_adv_std=False, whiten_std=False, distributed_groups=True,
                response_correctness=res1.correctness,
            )
            from arl.algorithms.loop import _make_dummy_datum
            balanced = rebalance_datums_across_ranks(
                data, num_substeps=2, pad_datum_fn=lambda: _make_dummy_datum(0)
            )
            for d in balanced:
                if "routed_experts" in d.loss_fn_inputs:
                    assert d.loss_fn_inputs["routed_experts"].to_numpy().shape[0] == d.model_input.length
            report = {
                "rank": rank,
                "wall0": wall0,
                "step1_s3_rounds": step1_s3_rounds,
                "step0_suspended_tids": [g.task_idx for g in res0.extra_suspended_groups],
                "step1_groups": sorted(set(res1.groups)),
            }
            with open(os.path.join(out_dir, f"rank{rank}.pkl"), "wb") as f:
                pickle.dump(report, f)
            return

        off_policy = mode == "off_policy"
        params0 = RolloutParams(
            gen_cap=64,
            prompt_budget=4096,
            group_size=2,
            extra_samples=0,
            poll_seconds=0.01,
            shard_trajectories=True,
            meta_early_stop=True,
            meta_rounds=4,
            curriculum_filter_zero_signal=True,
            tail_extra_enabled=True,
            tail_extra_off_policy=off_policy,
            tail_extra_max_groups_per_node=1,
            tail_extra_max_extra_groups=4,
            tail_extra_primary_count=1,
            tail_extra_step_idx=0,
            tail_extra_task_indices=[10, 20, 30],
        )
        res0 = await run_agent_rollout(
            ["primary-0", "extra-A", "extra-B"],
            _Source("step0"),
            client,
            renderer,
            params0,
            train=True,
            uid_prefix="b0-",
        )
        validate_rollout(res0)

        report = {
            "rank": rank,
            "step0_groups": sorted(set(res0.groups)),
            "step0_extra_completed": list(res0.extra_completed_groups),
            "step0_extra_ready_tids": [g.task_idx for g in res0.extra_ready_groups],
            "step0_extra_suspended_tids": [g.task_idx for g in res0.extra_suspended_groups],
            "step0_extra_aborted": list(res0.extra_aborted_groups),
            "step0_metrics": dict(res0.metrics),
        }

        if off_policy:
            assert res0.extra_completed_groups == [1], f"expected extra-A (gi=1) completed, got {res0.extra_completed_groups}"
            assert [g.task_idx for g in res0.extra_ready_groups] == [20]
            assert [g.task_idx for g in res0.extra_suspended_groups] == [30]
            # Primary batch of step 0 must contain ONLY primary-0 (gi=0), NOT extra-A!
            assert all(g[0] == 0 for g in res0.groups), f"unexpected step0 groups: {res0.groups}"

            # Now run Step 1: resume extra-B (task_idx=30) from Round 1 + fresh primary-1,
            # AND merge extra-A (ready_group task_idx=20) into Step 1 training data!
            sg = res0.extra_suspended_groups[0]
            rg = res0.extra_ready_groups[0]
            params1 = RolloutParams(
                gen_cap=64,
                prompt_budget=4096,
                group_size=2,
                extra_samples=0,
                poll_seconds=0.01,
                shard_trajectories=True,
                meta_early_stop=True,
                meta_rounds=4,
                curriculum_filter_zero_signal=True,
                tail_extra_enabled=True,
                tail_extra_off_policy=True,
                tail_extra_max_groups_per_node=1,
                tail_extra_max_extra_groups=4,
                tail_extra_primary_count=2,
                tail_extra_resumed_groups={0: sg},
                tail_extra_step_idx=1,
                tail_extra_task_indices=[30, 40],
            )
            res1 = await run_agent_rollout(
                ["extra-B", "primary-1"],
                _Source("step1"),
                client,
                renderer,
                params1,
                train=True,
                uid_prefix="b1-",
            )
            validate_rollout(res1)
            # extra-B MUST NOT have re-run Round 0 in step1!
            step1_b_rounds = [r for (tk, r, st) in opened_rounds if tk == "extra-B" and st == "step1"]
            assert 0 not in step1_b_rounds, f"extra-B re-ran Round 0 on resume: {step1_b_rounds}"
            if rank == 1:
                assert 1 in step1_b_rounds, f"Node 1 should resume extra-B at Round 1: {step1_b_rounds}"

            added = _merge_ready_groups_into_result(res1, [rg])
            validate_rollout(res1)
            data, adv_metrics = finalize_ppo_data(
                res1.datums,
                res1.returns,
                whiten=True,
                groups=res1.groups,
                units=res1.units,
                group_adv_std=False,
                whiten_std=False,
                distributed_groups=True,
                response_correctness=res1.correctness,
            )
            from arl.algorithms.loop import _make_dummy_datum, slice_substeps
            balanced = rebalance_datums_across_ranks(
                data, num_substeps=2, pad_datum_fn=lambda: _make_dummy_datum(0)
            )
            # Check router_replay alignment and unbiased per-substep resp_weight!
            for chunk in slice_substeps(balanced, 2):
                local_wsum = sum(
                    float(d.loss_fn_inputs["resp_weight"].to_torch()[0])
                    for d in chunk
                    if bool((d.loss_fn_inputs["advantages"].to_torch() != 0).any())
                )
                global_wsum = dist_utils.all_reduce_sum_list_gloo([local_wsum])[0]
                if global_wsum > 0:
                    assert abs(global_wsum - float(world_size)) < 1e-6, f"biased resp_weight sum {global_wsum}"
            for d in balanced:
                if "routed_experts" in d.loss_fn_inputs:
                    rr = d.loss_fn_inputs["routed_experts"].to_numpy()
                    assert rr.shape[0] == d.model_input.length
            report.update(
                step1_ready_added=added,
                step1_before_rebalance=len(data),
                step1_after_rebalance=len(balanced),
                step1_b_rounds=step1_b_rounds,
                step1_adv_zero_frac=adv_metrics["ppo/adv_zero_frac"],
            )
        else:
            # On-policy mode: extra-A (gi=1) joins Step 0's training datums directly!
            assert res0.extra_completed_groups == [1]
            assert res0.extra_ready_groups == []
            assert res0.extra_suspended_groups == []
            assert res0.extra_aborted_groups == [2]
            if rank == 1:
                assert (1,) in set(res0.groups), f"on-policy extra-A missing from Node 1 datums: {res0.groups}"

        with open(os.path.join(out_dir, f"rank{rank}.pkl"), "wb") as f:
            pickle.dump(report, f)

    try:
        asyncio.run(_run())
    finally:
        dist_utils.destroy()


def _cutoff_early_finisher_worker(rank: int, port: int, straggler_gi: int, out_dir: str):
    """4-rank single-node Gloo + sampling_rpc rollout where 2 ranks finish ALL groups
    before primary cutoff fires on the other 2 ranks' straggler group.

    With 4 ranks, 4 tasks, n_per=2:
      ranks 0,1 own groups 0 and 2; ranks 2,3 own groups 1 and 3.
    - straggler_gi=2 -> ranks 2,3 finish early and wait at _RolloutBarrier before cutoff.
    - straggler_gi=3 -> ranks 0,1 (incl. rank 0 coordinator!) finish early before cutoff.
    """
    import pickle
    from arl.agent.rollout import RolloutParams, run_agent_rollout
    from arl.algorithms.rollout_data import validate_rollout
    from arl.models.dist_sampling import DistributedSamplingClient
    from arl.models.types import SampledSequence
    from arl.utils import distributed as dist_utils

    world_size = 4
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    os.environ["GROUP_RANK"] = "0"
    os.environ["GROUP_WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["KERNEL_RL_BARRIER_POLL_SEC"] = "0.05"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{os.path.join(out_dir, 'rdzv')}",
        rank=rank,
        world_size=world_size,
    )
    dist_utils.gloo_group()

    class _FakeDistClient(DistributedSamplingClient):
        def __init__(self):
            self.engine = object() if rank == 0 else None
            self._rank = rank
            self._world_size = world_size
            self._inflight = {}
            self._affinity_namespace = "ns"
            self._affinity_scope_seq = 0
            self._scope_affinities = {}
            self._request_scopes = {}
            self._per_node_engines = False

        async def _one(self, request):
            toks = [11, 12]
            return SampledSequence(tokens=toks, logprobs=[-0.2, -0.3], stop_reason="stop")

    class _Source:
        def task_key(self, task):
            return task

        def make_env(self, task, uid):
            sib = int(uid.rsplit("-", 1)[-1])
            cfg = MetaHarnessConfig(num_rounds=4, reward_gamma=0.8, early_stop_on_pass=True)

            def make_inner(r: int, inj: str):
                if task == f"task-{straggler_gi}":
                    delay = 0.005 if r == 0 else 5.0
                    return _FakeInnerEnv(
                        round_idx=r, injected_context=inj, reward=0.0, turns_to_submit=1, step_delay=delay
                    )
                rw = 1.0 if (sib == 0 and r == 0) else 0.0
                return _FakeInnerEnv(
                    round_idx=r, injected_context=inj, reward=rw, turns_to_submit=1, step_delay=0.005
                )

            return MetaHarnessEnv(make_inner, cfg, inner_harness_name="mini_swe_agent")

    async def _run():
        client = _FakeDistClient()
        renderer = _FakeRenderer()
        params = RolloutParams(
            gen_cap=64,
            prompt_budget=4096,
            group_size=2,
            extra_samples=0,
            poll_seconds=0.01,
            shard_trajectories=True,
            meta_early_stop=True,
            meta_rounds=4,
            curriculum_filter_zero_signal=True,
            tail_extra_enabled=False,
            tail_cutoff_min_completed_ratio=0.75,
            tail_cutoff_grace_sec=0.15,
            tail_extra_step_idx=0,
            tail_extra_task_indices=[200, 201, 202, 203],
        )
        res = await run_agent_rollout(
            ["task-0", "task-1", "task-2", "task-3"],
            _Source(),
            client,
            renderer,
            params,
            train=True,
            uid_prefix="early-",
        )
        validate_rollout(res)
        report = {
            "rank": rank,
            "cancelled_groups": list(res.cancelled_groups),
            "suspended_tids": [g.task_idx for g in res.extra_suspended_groups],
            "outcome_keys": sorted(res.group_outcomes.keys()),
            "cutoff_fired": res.metrics.get("rollout/tail_cutoff/fired"),
            "cutoff_frozen": res.metrics.get("rollout/tail_cutoff/frozen_groups"),
        }
        with open(os.path.join(out_dir, f"rank{rank}.pkl"), "wb") as f:
            pickle.dump(report, f)

    try:
        asyncio.run(_run())
    finally:
        dist_utils.destroy()


class TailExtraTests(unittest.IsolatedAsyncioTestCase):
    async def test_meta_env_round_checkpoint_solve_reflect_and_cap_resume(self):
        opened_rounds: list[int] = []
        cfg = MetaHarnessConfig(num_rounds=4, reward_gamma=0.8, early_stop_on_pass=True)

        def make_env(reward_by_round: dict[int, float]):
            def make_inner(r: int, inj: str):
                opened_rounds.append(r)
                return _FakeInnerEnv(
                    round_idx=r,
                    injected_context=inj,
                    reward=reward_by_round.get(r, 0.0),
                    turns_to_submit=1,
                )

            return MetaHarnessEnv(make_inner, cfg, inner_harness_name="mini_swe_agent")

        # 1) Mid-Round-0 solve -> cannot checkpoint (returns None).
        env0 = make_env({0: 0.0, 1: 0.0, 2: 1.0})
        await env0.reset()
        self.assertIsNone(env0.export_round_checkpoint())

        # Finish Round 0 solve -> enters reflect phase (container already closed!).
        out = await env0.step("attempt R0")
        self.assertFalse(out.done)
        self.assertEqual(env0._phase, "reflect")
        ckpt_reflect = env0.export_round_checkpoint()
        self.assertIsNotNone(ckpt_reflect)
        self.assertEqual(ckpt_reflect["phase"], "reflect")
        self.assertEqual(ckpt_reflect["round"], 0)
        self.assertEqual(ckpt_reflect["completed_rounds"], 1)

        # Resume into reflect phase on a fresh MetaHarnessEnv -> must NOT re-open Round 0!
        opened_rounds.clear()
        env1 = make_env({0: 0.0, 1: 0.0, 2: 1.0})
        env1.restore_round_checkpoint(ckpt_reflect)
        await env1.reset()
        self.assertEqual(opened_rounds, [])
        self.assertEqual(env1._phase, "reflect")

        # Run reflection -> opens Round 1 solve!
        out = await env1.step("<summary>R0 summary</summary>")
        self.assertFalse(out.done)
        self.assertEqual(opened_rounds, [1])
        self.assertEqual(env1._phase, "solve")
        self.assertEqual(env1._round, 1)

        # Freeze mid-Round-1 solve -> exports phase="solve", round=1, keeping Round 0 summary!
        await env1.close()
        ckpt_solve = env1.export_round_checkpoint()
        self.assertIsNotNone(ckpt_solve)
        self.assertEqual(ckpt_solve["phase"], "solve")
        self.assertEqual(ckpt_solve["round"], 1)
        self.assertEqual(ckpt_solve["keep_max_round"], 0)
        self.assertTrue(ckpt_solve["keep_reflect_at_max"])
        self.assertEqual(len(ckpt_solve["summaries"]), 1)

        # Resume from Round 1 solve -> opens Round 1 with R0 summary injected, then passes R2!
        opened_rounds.clear()
        env2 = make_env({1: 0.0, 2: 1.0})
        env2.restore_round_checkpoint(ckpt_solve)
        await env2.reset()
        self.assertEqual(opened_rounds, [1])
        self.assertIn("R0 summary", env2.messages(0)[0]["content"])
        await env2.step("attempt R1")
        await env2.step("<summary>R1 summary</summary>")
        final_out = await env2.step("attempt R2")
        self.assertTrue(final_out.done)
        self.assertAlmostEqual(final_out.reward, 0.8 ** 2)
        self.assertEqual(env2.first_pass_round, 2)

        # 2) Resume when group_cap is already locked to 0 -> finishes immediately in reset()!
        opened_rounds.clear()
        env3 = make_env({1: 0.0})
        env3.bind_group_cap_hooks(get_round_cap=lambda: 0)
        env3.restore_round_checkpoint(ckpt_solve)
        await env3.reset()
        self.assertEqual(opened_rounds, [])
        self.assertTrue(env3.done)
        self.assertEqual(env3.stopped_by_cap, 0)

    def test_tail_extra_controller_multi_node_dispatch_and_single_node_noop(self):
        # 2 nodes, 2 ranks (rank 0 -> node 0, rank 1 -> node 1), 1 primary group (n_per=2), 3 reserve tasks.
        ctrl = TailExtraController(
            primary_count=1,
            total_tasks=4,
            n_per=2,
            world_size=2,
            rank_to_node={0: 0, 1: 1},
            sharded=True,
            max_groups_per_node=1,
            off_policy=True,
            max_extra_groups=3,
        )
        ctrl.register_primary_group(0)
        self.assertEqual(ctrl.node_primary_remaining, {0: 1, 1: 1})
        self.assertEqual(ctrl.maybe_dispatch_extra(), [])

        # Node 1 finishes its primary traj while Node 0 is still running -> Node 1 gets gi=1!
        dispatched = ctrl.on_primary_traj_completed(0, origin_rank=1)
        self.assertEqual(dispatched, [(1, 1)])
        self.assertEqual(ctrl.extra_active_groups, {1})
        self.assertEqual(ctrl.extra_owner[1], 1)

        # Node 1 finishes extra group 1 -> immediately claims gi=2!
        dispatched2 = ctrl.on_extra_group_completed(1)
        self.assertEqual(dispatched2, [(1, 2)])
        self.assertEqual(ctrl.extra_completed_groups, [1])
        self.assertEqual(ctrl.extra_active_groups, {2})

        # Node 0 finishes primary group 0 -> primary_done, extra group 2 interrupted!
        dispatched3, interrupted = ctrl.on_primary_group_finished(0, admission_closed=True)
        self.assertEqual(dispatched3, [])
        self.assertEqual(interrupted, [2])
        self.assertTrue(ctrl.primary_done)
        self.assertEqual(ctrl.extra_interrupted_groups, [2])

        # Single-node cluster must never dispatch extra groups.
        ctrl1 = TailExtraController(
            primary_count=1,
            total_tasks=4,
            n_per=2,
            world_size=2,
            rank_to_node={0: 0, 1: 0},
            sharded=True,
            max_groups_per_node=1,
            off_policy=True,
        )
        ctrl1.register_primary_group(0)
        self.assertEqual(ctrl1.on_primary_traj_completed(0, origin_rank=0), [])
        self.assertEqual(ctrl1.maybe_dispatch_extra(), [])

        # Node-local sibling rotation distributes evenly across local ranks.
        sibs_g0 = [node_local_siblings(0, 4, lr, 8) for lr in range(8)]
        sibs_g1 = [node_local_siblings(1, 4, lr, 8) for lr in range(8)]
        self.assertEqual(sorted(j for row in sibs_g0 for j in row), [0, 1, 2, 3])
        self.assertEqual(sorted(j for row in sibs_g1 for j in row), [0, 1, 2, 3])
        self.assertEqual([i for i, r in enumerate(sibs_g0) if r], [0, 1, 2, 3])
        self.assertEqual([i for i, r in enumerate(sibs_g1) if r], [4, 5, 6, 7])

    async def test_group_selection_wait_extra_idempotent_and_interrupt(self):
        sel = _GroupSelection(
            group_size=2,
            total=2,
            sharded=True,
            early_stop_on_pass=True,
            meta_rounds=4,
            total_tasks=3,
            tail_extra_enabled=True,
            tail_extra_primary_count=1,
            tail_extra_max_groups_per_node=1,
            tail_extra_off_policy=True,
            rank_to_node={0: 0, 1: 1},
            world_size=2,
        )
        w_node0 = asyncio.create_task(sel.dispatch("wait_extra", [0, 0], 0))
        w_node1 = asyncio.create_task(sel.dispatch("wait_extra", [1, 0], 1))
        await asyncio.sleep(0)
        self.assertFalse(w_node1.done())

        # Node 1 finishes primary traj (tid=1) -> Node 1 wakes up with gi=1!
        await sel.dispatch("complete", [0, 1, True, 1, None, 0.0], 1)
        msg1 = await asyncio.wait_for(w_node1, timeout=1.0)
        self.assertEqual(msg1["group"], 1)
        self.assertEqual(msg1["seq"], 1)
        # Idempotent re-read of seq=0 by another rank on Node 1 returns same gi=1.
        msg1_dup = await sel.dispatch("wait_extra", [1, 0], 1)
        self.assertEqual(msg1_dup["group"], 1)

        # Wait on decision of extra group 1 while Node 0 finishes primary traj (tid=0).
        w_extra_dec = asyncio.create_task(sel.dispatch("wait", [1], 1))
        await asyncio.sleep(0)
        await sel.dispatch("complete", [0, 0, True, 1, 0, 1.0], 0)

        dec = await asyncio.wait_for(w_extra_dec, timeout=1.0)
        self.assertEqual(dec["reason"], "tail_extra_freeze")
        self.assertEqual(dec["keep"], [])
        msg0 = await asyncio.wait_for(w_node0, timeout=1.0)
        self.assertIsNone(msg0["group"])
        self.assertTrue(msg0["primary_done"])

    def test_prepare_tail_extra_step_staleness_and_priority(self):
        oc = GroupOutcome(0, 2, 1, 0, 2, True, 2, "easy", "t")
        ready = deque([
            ReadyExtraGroup(task_idx=1, task_key="t1", owner_node=1, origin_step=0, group_cap=None, outcome=oc),  # stale at step 2
            ReadyExtraGroup(task_idx=2, task_key="t2", owner_node=1, origin_step=1, group_cap=None, outcome=oc),  # staleness=1 at step 2
        ])
        susp = deque([
            SuspendedGroup(task_idx=3, task_key="t3", owner_node=1, origin_step=1, group_cap=None),
        ])
        step_ready, step_susp, stale = _prepare_tail_extra_step(
            ready, susp, batch_size=2, step_idx=2, max_staleness=1
        )
        self.assertEqual(stale, 1)
        self.assertEqual([g.task_idx for g in step_ready], [2])
        self.assertEqual([g.task_idx for g in step_susp], [3])

    async def test_rollout_barrier_long_poll_and_wakeup(self):
        b = _RolloutBarrier(world_size=2)
        # First rank arrives, short poll times out cleanly without blocking forever.
        st0 = await b.poll(0, had_error=False, wait_sec=0.03)
        self.assertFalse(st0["done"])
        # Second poll wakes up immediately when rank 1 arrives.
        waiter = asyncio.create_task(b.poll(0, had_error=False, wait_sec=5.0))
        await asyncio.sleep(0.01)
        st1 = await b.poll(1, had_error=True, wait_sec=5.0)
        st0_done = await asyncio.wait_for(waiter, timeout=1.0)
        self.assertTrue(st1["done"])
        self.assertTrue(st0_done["done"])
        self.assertTrue(st0_done["any_failed"])

    async def test_primary_cutoff_controller_and_timers(self):
        ctrl = PrimaryCutoffController(
            initial_admitted=4,
            min_completed_ratio=0.75,
            grace_sec=0.05,
            max_wall_sec=0.0,
            require_signal=True,
        )
        # 3 zero-signal groups must NOT fire cutoff (require_signal=True).
        self.assertEqual(ctrl.on_group_completed(0, has_signal=False), "none")
        self.assertEqual(ctrl.on_group_completed(1, has_signal=False), "none")
        self.assertEqual(ctrl.on_group_completed(2, has_signal=False), "none")
        self.assertFalse(ctrl.armed)

        # Now test with _GroupSelection + grace timer firing on straggler group 3.
        sel = _GroupSelection(
            group_size=2,
            total=2,
            sharded=True,
            early_stop_on_pass=True,
            meta_rounds=4,
            total_tasks=4,
            tail_cutoff_min_completed_ratio=0.75,
            tail_cutoff_grace_sec=0.05,
        )
        w3 = asyncio.create_task(sel.dispatch("wait", [3], 0))
        await asyncio.sleep(0)
        for gi in (0, 1, 2):
            await sel.dispatch("complete", [gi, gi * 2, True, 1, 0, 1.0], 0)
            await sel.dispatch("complete", [gi, gi * 2 + 1, True, 1, None, 0.0], 0)
        # Grace timer fires shortly after 3/4 complete and freezes group 3!
        dec3 = await asyncio.wait_for(w3, timeout=1.0)
        self.assertEqual(dec3["reason"], "tail_cutoff_freeze")
        self.assertEqual(dec3["keep"], [])
        self.assertEqual(sel.summary()["cutoff_frozen_groups"], [3])
        self.assertTrue(sel.summary()["cutoff_fired"])
        sel.close()

        # Test hard wall-clock timeout cutoff.
        sel_w = _GroupSelection(
            group_size=2,
            total=2,
            sharded=True,
            early_stop_on_pass=True,
            meta_rounds=4,
            total_tasks=2,
            tail_cutoff_max_wall_sec=0.05,
        )
        w1 = asyncio.create_task(sel_w.dispatch("wait", [1], 0))
        # Complete group 0 with signal; group 1 stalls -> wall timer freezes group 1!
        await sel_w.dispatch("complete", [0, 0, True, 1, 0, 1.0], 0)
        await sel_w.dispatch("complete", [0, 1, True, 1, None, 0.0], 0)
        dec1 = await asyncio.wait_for(w1, timeout=1.0)
        self.assertEqual(dec1["reason"], "tail_cutoff_freeze")
        self.assertEqual(sel_w.summary()["cutoff_frozen_groups"], [1])
        sel_w.close()

    def test_switch_defaults_off_and_swe10_cli_wiring(self):
        from script import swe10

        cfg = GRPOConfig(model_name="m", log_path="/tmp/x")
        self.assertFalse(cfg.tail_extra_rollout)
        self.assertTrue(cfg.tail_extra_off_policy)
        self.assertEqual(cfg.tail_extra_max_groups_per_node, 1)
        self.assertEqual(cfg.tail_extra_max_staleness, 1)
        self.assertEqual(cfg.tail_cutoff_min_completed_ratio, 0.0)
        self.assertEqual(cfg.tail_cutoff_grace_sec, 0.0)
        self.assertEqual(cfg.tail_cutoff_max_wall_sec, 0.0)

        args_default = swe10.parser().parse_args(swe10.normalize_key_values([]))
        self.assertFalse(args_default.tail_extra_rollout)
        self.assertEqual(args_default.tail_cutoff_min_completed_ratio, 0.0)

        args_on = swe10.parser().parse_args(
            swe10.normalize_key_values([
                "TAIL_EXTRA_ROLLOUT=1",
                "tail_extra_off_policy=False",
                "tail_extra_max_groups_per_node=2",
                "tail_extra_max_staleness=2",
                "TAIL_CUTOFF_MIN_COMPLETED_RATIO=0.9",
                "TAIL_CUTOFF_GRACE_SEC=300",
                "TAIL_CUTOFF_MAX_WALL_SEC=2400",
            ])
        )
        self.assertTrue(args_on.tail_extra_rollout)
        self.assertFalse(args_on.tail_extra_off_policy)
        self.assertEqual(args_on.tail_extra_max_groups_per_node, 2)
        self.assertEqual(args_on.tail_extra_max_staleness, 2)
        self.assertAlmostEqual(args_on.tail_cutoff_min_completed_ratio, 0.9)
        self.assertAlmostEqual(args_on.tail_cutoff_grace_sec, 300.0)
        self.assertAlmostEqual(args_on.tail_cutoff_max_wall_sec, 2400.0)

        with tempfile.TemporaryDirectory() as tmp:
            args_on.model = tmp
            args_on.train_instance_ids = "a,b"
            args_on.task_limit = 2
            args_on.max_model_len = 8192
            args_on.max_tokens = 1024
            Path(tmp, "config.json").write_text('{"max_position_embeddings": 8192}')
            cfgs = swe10.configurations(args_on, Path(tmp))
            self.assertTrue(cfgs["train"]["train"]["options"]["tail_extra_rollout"])
            self.assertFalse(cfgs["train"]["train"]["options"]["tail_extra_off_policy"])
            self.assertEqual(cfgs["train"]["train"]["options"]["tail_extra_max_groups_per_node"], 2)
            self.assertAlmostEqual(cfgs["train"]["train"]["options"]["tail_cutoff_min_completed_ratio"], 0.9)
            self.assertAlmostEqual(cfgs["train"]["train"]["options"]["tail_cutoff_grace_sec"], 300.0)
            self.assertAlmostEqual(cfgs["train"]["train"]["options"]["tail_cutoff_max_wall_sec"], 2400.0)
            self.assertNotIn("tail_extra_rollout", cfgs["baseline"]["evaluate"]["options"])
            self.assertNotIn("tail_cutoff_min_completed_ratio", cfgs["baseline"]["evaluate"]["options"])

    def test_curriculum_exclude_and_external_outcomes(self):
        sched = TaskCurriculumScheduler(
            6, num_epochs=1, seed=0, cfg=CurriculumConfig(max_refills_per_slot=1)
        )
        cands = sched.sample_candidates(2, extra_count=2, exclude_indices={0, 1})
        self.assertEqual(len(cands), 4)
        self.assertNotIn(0, cands)
        self.assertNotIn(1, cands)
        oc = GroupOutcome(0, 2, 2, 0, 2, False, 0, "easy", "t0")
        metrics = sched.record_batch_outcomes(
            cands,
            admitted_groups=1,
            cancelled_groups=[],
            group_outcomes={},
            batch_size=2,
            external_outcomes=[(0, oc)],
        )
        self.assertEqual(sched.tasks_consumed, 2)
        self.assertTrue(sched.records[0].mastered)
        self.assertEqual(metrics["curriculum/batch_consumed_tasks"], 2.0)

    def test_validate_rollout_accepts_merged_tail_ready_and_rejects_corrupt_tail_ready(self):
        from dataclasses import replace
        import torch
        from arl.agent.rollout import RolloutResult
        from arl.algorithms.rollout_data import validate_rollout
        from arl.models import types as tinker

        def _make_datum(toks=(1, 2), lps=(-0.1, -0.2), mask=(1.0, 1.0)):
            return tinker.Datum(
                model_input=tinker.ModelInput.from_ints(list(toks)),
                loss_fn_inputs={
                    "target_tokens": tinker.TensorData.from_torch(torch.tensor(toks, dtype=torch.int64)),
                    "logprobs": tinker.TensorData.from_torch(torch.tensor(lps, dtype=torch.float32)),
                    "mask": tinker.TensorData.from_torch(torch.tensor(mask, dtype=torch.float32)),
                },
            )

        oc = GroupOutcome(1, 2, 2, 1, 1, True, 0, "medium", "t42")
        rg = ReadyExtraGroup(
            task_idx=42,
            task_key="t42",
            owner_node=1,
            origin_step=0,
            group_cap=None,
            outcome=oc,
            local_datums=[_make_datum(), _make_datum()],
            local_returns=[1.0, 1.0],
            local_units=[(10, 0), (10, 0)],
            local_correctness=[True, True],
            local_n_trajs=1,
            local_completed_rounds=1,
        )
        res = RolloutResult(
            datums=[], returns=[], groups=[], units=[], trajs=[],
            metrics={"rollout/n_trajs": 0.0}, correctness=[],
        )
        added = _merge_ready_groups_into_result(res, [rg])
        self.assertEqual(added, 2)
        validate_rollout(res)

        # Mismatched group idx or non-tail_ready group must still fail.
        with self.assertRaisesRegex(ValueError, "tail_ready"):
            validate_rollout(replace(res, groups=[("tail_ready", 1, 42)] * 2))
        with self.assertRaisesRegex(ValueError, "tail_ready"):
            validate_rollout(replace(res, groups=[(42,)] * 2))
        # Inconsistent returns within the same buffered trajectory unit must still fail.
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            validate_rollout(replace(res, returns=[1.0, 0.0]))
        # Non-finite logprobs or all-zero mask on buffered datums must still fail.
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            validate_rollout(replace(res, datums=[_make_datum(lps=(float("nan"), -0.2)), _make_datum()]))
        with self.assertRaisesRegex(ValueError, "no sampled action tokens"):
            validate_rollout(replace(res, datums=[_make_datum(mask=(0.0, 0.0)), _make_datum()]))

    def test_real_two_node_off_policy_carryover_and_on_policy_rollout(self):
        import pickle

        for mode in ("off_policy", "on_policy", "cutoff"):
            with tempfile.TemporaryDirectory() as out_dir:
                port = _free_port()
                mp.spawn(
                    _multinode_tail_extra_worker,
                    args=(2, port, mode, out_dir),
                    nprocs=2,
                    join=True,
                )
                r0 = pickle.loads(Path(out_dir, "rank0.pkl").read_bytes())
                r1 = pickle.loads(Path(out_dir, "rank1.pkl").read_bytes())
                if mode == "cutoff":
                    self.assertEqual(r0["step0_suspended_tids"], [103])
                    self.assertEqual(r1["step0_suspended_tids"], [103])
                    self.assertEqual(r0["step1_s3_rounds"], [1])
                    self.assertEqual(r1["step1_s3_rounds"], [1])
                    self.assertIn((0,), r0["step1_groups"])
                    self.assertIn((0,), r1["step1_groups"])
                elif mode == "off_policy":
                    self.assertEqual(r0["step0_extra_completed"], [1])
                    self.assertEqual(r1["step0_extra_completed"], [1])
                    self.assertEqual(r0["step0_extra_suspended_tids"], [30])
                    self.assertEqual(r1["step0_extra_suspended_tids"], [30])
                    # After rebalance, both ranks get balanced datums in step 1!
                    self.assertGreater(r0["step1_after_rebalance"], 0)
                    self.assertGreater(r1["step1_after_rebalance"], 0)
                    self.assertLessEqual(
                        abs(r0["step1_after_rebalance"] - r1["step1_after_rebalance"]), 1
                    )
                    # Both siblings of extra-B (group_size=2) resumed directly at Round 1 without re-running Round 0!
                    self.assertEqual(r1["step1_b_rounds"], [1, 1])
                else:
                    self.assertEqual(r0["step0_extra_completed"], [1])
                    self.assertEqual(r0["step0_extra_aborted"], [2])
                    self.assertIn((1,), r1["step0_groups"])

    def test_cutoff_early_finishing_ranks_share_post_barrier_summary(self):
        import pickle

        for straggler_gi in (2, 3):
            with tempfile.TemporaryDirectory() as out_dir:
                port = _free_port()
                mp.spawn(
                    _cutoff_early_finisher_worker,
                    args=(port, straggler_gi, out_dir),
                    nprocs=4,
                    join=True,
                )
                expected_outcomes = sorted(g for g in range(4) if g != straggler_gi)
                for r in range(4):
                    rep = pickle.loads(Path(out_dir, f"rank{r}.pkl").read_bytes())
                    self.assertEqual(rep["cancelled_groups"], [straggler_gi], f"rank {r}: {rep}")
                    self.assertEqual(rep["suspended_tids"], [200 + straggler_gi], f"rank {r}: {rep}")
                    self.assertEqual(rep["outcome_keys"], expected_outcomes, f"rank {r}: {rep}")
                    self.assertEqual(rep["cutoff_fired"], 1.0, f"rank {r}: {rep}")
                    self.assertEqual(rep["cutoff_frozen"], 1.0, f"rank {r}: {rep}")


if __name__ == "__main__":
    unittest.main()
