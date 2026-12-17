"""多轮工具调用轨迹的异步采样。

共享 vLLM 的 rollout 逐条轨迹推进，只在批次边界同步。
超额采样通过异步完成通知选出每组最先完成的 G 条有效轨迹。

token 序列是 harness 式的**追加**: 环境历史不改写时, 下一轮 prompt = 上一轮 prompt +
本轮采样 token + 新增部分 (见 ``render.AgentRenderer.continue_prompt``), 整条轨迹前缀递增,
收尾时 ``trajectory_to_data`` 把它合成**一个** datum (prompt / 工具结果 mask 掉, 每轮回复
训练)。历史被压缩 (超预算) 的那一轮起前缀断开, 自动另起一个 datum。奖励是轨迹终局标量,
给这条轨迹的每个 datum (adv_unit=trajectory)。
"""

from __future__ import annotations

import asyncio
from collections import deque
import gzip
import json
import logging
import math
import os
from pathlib import Path
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from arl.algorithms.completers import TokensWithLogprobs
from arl.algorithms.curriculum import compute_group_outcomes
from arl.algorithms.ppo_data import base_datums_for_response
from arl.algorithms.tail_extra import (
    ReadyExtraGroup,
    SuspendedGroup,
    TrajCarryOver,
    node_local_siblings,
)
from arl.algorithms.thinking_cost import thinking_cost, trajectory_thinking_cost
from arl.algorithms.rl_types import Trajectory, Transition
from arl.models import tinker_compat as tinker
from arl.models.dist_sampling import SampleRequest, DistributedSamplingClient
from arl.models.sampling_rpc import _GroupSelection, rollout_sampler
from arl.utils import distributed as dist_utils
from arl.utils.ml_log import warn_on_write_error

from .protocol import PROMPT_OVER_BUDGET
from .render import AgentRenderer

logger = logging.getLogger(__name__)


@dataclass
class RolloutParams:
    gen_cap: int                  # 每轮生成上限 (含 <think>)
    prompt_budget: int            # 每轮 prompt 上限 (超了就压历史, 压到底还超 -> 提前收尾)
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = -1
    group_size: int = 8
    extra_samples: int = 0        # 组内超额采样: 每题多采几条, 先完成的 G 条留下
    truncated_turn: str = "mask"  # "mask" | "train" | "drop_traj" (见 GRPOConfig)
    poll_seconds: float = 10.0
    max_aggressiveness: int = 4
    think_cost_lambda: float = 0.0
    think_cost_free_tokens: int = 0
    think_cost_cap: float = 0.0
    think_cost_correct_only: bool = False
    think_budget: int = 0
    think_force_ids: list[int] | None = None
    think_end_ids: list[int] | None = None
    progress_path: str = ""      # optional per-rank live status, independent of trajectory logging
    shard_trajectories: bool = False  # tasks is global; distribute individual siblings across ranks
    format_reward_weight: float = 0.0
    on_turn_returned: Callable[[], None] | None = None
    on_trajectory_done: Callable[[_Traj], None] | None = None
    task_concurrency: int | None = None  # standalone evaluation, measured in whole groups
    traj_retries: int = 0          # evaluate 阶段单条轨迹出错 (infra/env/sampling) 后的重试次数
    meta_config: dict[str, Any] | None = None  # optional meta-harness settings (e.g. mini_swe_meta)
    meta_early_stop: bool = False  # set by meta-harness runner when early_stop_on_pass is active
    meta_rounds: int = 1           # set by meta-harness runner
    refill_target_rounds: int = 0  # >0: refill task groups until global valid rounds >= target
    refill_max_active_groups: int = 0  # concurrent task-group cap during refill (0 = all tasks)
    curriculum_max_refills: int = 1    # max replacement draws per initial slot (default: 1)
    curriculum_filter_zero_signal: bool = True  # Layer 3: exclude zero-adv groups from budget & training datums
    curriculum_filter_r0_all_pass: bool = True  # Treat R0 all-pass groups as zero-signal even with reward shaping
    curriculum_filter_all_fail: bool = True  # Treat all-fail groups as zero-signal even with reward shaping
    # Multi-node tail-wait extra rollout + optional off-policy round-boundary carry-over (default OFF).
    tail_extra_enabled: bool = False
    tail_extra_off_policy: bool = True
    tail_extra_max_groups_per_node: int = 1
    tail_extra_max_extra_groups: int = 0
    tail_extra_primary_count: int = 0
    tail_extra_resumed_groups: dict[int, Any] | None = None
    tail_extra_step_idx: int = 0
    tail_extra_task_indices: list[int] | None = None
    # Primary straggler cutoff + round-boundary carry-over (default OFF).
    tail_cutoff_min_completed_ratio: float = 0.0
    tail_cutoff_grace_sec: float = 0.0
    tail_cutoff_max_wall_sec: float = 0.0


def slot_owner_rank(slot: int, world_size: int, num_nodes: int = 1) -> int:
    """Map a global trajectory ``slot`` to its owner rank.

    When ``num_nodes > 1`` and ``world_size`` divides evenly into contiguous
    node blocks (``local_world = world_size // num_nodes``), consecutive slots
    alternate across nodes (``node = pos % num_nodes``, ``local_rank = pos //
    num_nodes``) so a task's siblings are interleaved evenly across nodes
    (e.g. 4+4 on 2 nodes for 8 siblings) instead of piling all siblings of one
    task onto a single node.
    """
    if world_size <= 1:
        return 0
    pos = int(slot) % int(world_size)
    n_nodes = max(1, int(num_nodes))
    if n_nodes > 1 and world_size % n_nodes == 0:
        local_world = world_size // n_nodes
        return (pos % n_nodes) * local_world + (pos // n_nodes)
    return pos


def rank_slot_offset(rank: int, world_size: int, num_nodes: int = 1) -> int:
    """Inverse of :func:`slot_owner_rank` on ``0 .. world_size - 1``."""
    if world_size <= 1:
        return 0
    r = int(rank) % int(world_size)
    n_nodes = max(1, int(num_nodes))
    if n_nodes > 1 and world_size % n_nodes == 0:
        local_world = world_size // n_nodes
        node, local_rank = divmod(r, local_world)
        return local_rank * n_nodes + node
    return r


def trajectory_slots(n_tasks: int, n_per: int, rank: int, world_size: int,
                     shard: bool = False, num_nodes: int = 1) -> list[tuple[int, int]]:
    """Return (global task position, sibling index), exactly once across ranks."""
    if not shard:
        return [divmod(slot, n_per) for slot in range(n_tasks * n_per)]
    offset = rank_slot_offset(rank, world_size, num_nodes)
    return [divmod(slot, n_per) for slot in range(offset, n_tasks * n_per, world_size)]


@dataclass
class _Traj:
    env: Any
    group: int
    tid: int
    task_key: str
    sibling: int = 0
    attempt: int = 0
    datums: list = field(default_factory=list)
    transitions: list = field(default_factory=list)
    prompt_ids: list[int] | None = None
    prompt_text: str | None = None
    last_resp_ids: list[int] | None = None
    n_appended: int = 0           # 走追加路径的轮数 (第 0 轮之后)
    n_rerendered: int = 0         # 走重渲染路径的轮数 (第 0 轮之后)
    done: bool = False
    inflight: bool = False
    proc: asyncio.Task | None = None
    turns: int = 0                # 已走完的轮数 (生成 + env.step)
    dropped: str = ""             # 非空 = 不进训练的原因
    reward: float = 0.0
    think_tokens: int = 0
    billable_think_tokens: int = 0
    think_cost: float = 0.0
    n_think_forced: int = 0
    infra: bool = False
    n_truncated: int = 0
    n_masked: int = 0
    resp_lens: list[int] = field(default_factory=list)
    prompt_lens: list[int] = field(default_factory=list)
    episode_metrics: dict = field(default_factory=dict)
    turn_metrics: list[dict] = field(default_factory=list)
    turn_log: list[dict] = field(default_factory=list)
    # Aligned 1:1 with resp_lens/prompt_lens/turn_metrics (and transitions when train=True):
    # (meta_round, is_reflect, n_think, billable_think, truncated, masked, think_forced)
    turn_round_info: list[tuple[int, bool, int, int, bool, bool, bool]] = field(default_factory=list)
    # Aligned 1:1 with resp_lens: per-turn (sum(-logprob), n_sampled_tokens) for rollout/sampler_entropy.
    turn_neg_lp: list[tuple[float, int]] = field(default_factory=list)
    trimmed_rounds: int = 0
    format_reward: float = 0.0

    @property
    def shaped_reward(self) -> float:
        return self.reward + self.format_reward - self.think_cost


def _is_traj_correct(t: _Traj) -> bool:
    if t.infra:
        return False
    label = t.episode_metrics.get("correct")
    if label is not None:
        return bool(label)
    for key in ("meta/passed", "resolved", "passed"):
        val = t.episode_metrics.get(key)
        if val is not None:
            return bool(val) if isinstance(val, bool) else float(val) >= 0.5
    if getattr(t.env, "first_pass_round", None) is not None:
        return True
    return float(t.reward) > 0.0


def _compute_traj_think_cost(
    t: _Traj,
    lam: float,
    free_tokens: int = 0,
    cap: float = 0.0,
    correct_only: bool = False,
    *,
    final: bool = False,
) -> float:
    if not lam:
        return 0.0
    if final and correct_only and not _is_traj_correct(t):
        return 0.0
    return trajectory_thinking_cost(t.billable_think_tokens, lam, free_tokens, cap=cap)


def _traj_round_returns(t: _Traj) -> list[float] | None:
    """Return per-round discounted returns ``[G_0, G_1, ...]`` for meta-harness episodes."""
    n_rounds = int(t.episode_metrics.get("meta/rounds_completed", 0))
    if n_rounds <= 0 or "meta/r0_return" not in t.episode_metrics:
        return None
    return [float(t.episode_metrics.get(f"meta/r{k}_return", 0.0)) for k in range(n_rounds)]


def _build_traj_training_records(
    t: _Traj,
    p: RolloutParams,
) -> tuple[list[tinker.Datum], list[float], list[tuple], list[tuple], list[bool | None]]:
    """Build ``(datums, returns, groups, units, correctness)`` for one trajectory.

    For multi-round meta-harness trajectories, splits transitions by attribution
    round (solve turns in round ``r`` -> ``r``; reflection turn after round ``r``
    -> ``min(r + 1, n_rounds - 1)``), assigning each round its own discounted
    return-to-go ``G_r`` (plus per-round format/thinking shaping) and GRPO group
    ``(t.group,)`` for Round 0 or ``(t.group, r)`` for Round ``r >= 1``.
    """
    round_returns = _traj_round_returns(t)
    if (
        round_returns is None
        or len(round_returns) <= 1
        or len(t.turn_round_info) != len(t.transitions)
    ):
        t_datums = [
            d for d in base_datums_for_response(
                Trajectory(transitions=t.transitions, final_ob=tinker.ModelInput.empty())
            )
            if float(d.loss_fn_inputs["mask"].to_torch().sum()) > 0
        ]
        if not t_datums:
            return [], [], [], [], []
        label = t.episode_metrics.get("correct")
        corr = None if label is None else bool(label)
        return (
            t_datums,
            [t.shaped_reward] * len(t_datums),
            [(t.group,)] * len(t_datums),
            [(t.tid, 0)] * len(t_datums),
            [corr] * len(t_datums),
        )

    n_rounds = len(round_returns)
    by_round: dict[int, list[int]] = {}
    for i, info in enumerate(t.turn_round_info):
        meta_round, is_reflect = int(info[0]), bool(info[1])
        attr_r = min(meta_round + 1, n_rounds - 1) if is_reflect else max(0, min(meta_round, n_rounds - 1))
        by_round.setdefault(attr_r, []).append(i)

    raw_label = t.episode_metrics.get("correct")
    has_turn_metrics = len(t.turn_metrics) == len(t.transitions)
    out_datums: list[tinker.Datum] = []
    out_returns: list[float] = []
    out_groups: list[tuple] = []
    out_units: list[tuple] = []
    out_correct: list[bool | None] = []

    for attr_r in sorted(by_round):
        idxs = by_round[attr_r]
        r_transitions = [t.transitions[i] for i in idxs]
        r_datums = [
            d for d in base_datums_for_response(
                Trajectory(transitions=r_transitions, final_ob=tinker.ModelInput.empty())
            )
            if float(d.loss_fn_inputs["mask"].to_torch().sum()) > 0
        ]
        if not r_datums:
            continue
        base_ret = round_returns[attr_r]
        if raw_label is None:
            r_correct: bool | None = None
        else:
            future_resolved = any(
                float(t.episode_metrics.get(f"meta/r{m}_resolved", 0.0)) >= 0.5
                for m in range(attr_r, n_rounds)
            )
            r_correct = bool(future_resolved and base_ret > 0.0)
        r_fmt = 0.0
        if p.format_reward_weight and has_turn_metrics:
            scores = [t.turn_metrics[i]["format_ok"] for i in idxs if "format_ok" in t.turn_metrics[i]]
            if scores:
                r_fmt = p.format_reward_weight * (sum(scores) / len(scores))
        r_think_cost = 0.0
        if p.think_cost_lambda:
            if not (p.think_cost_correct_only and not r_correct):
                r_billable = sum(int(t.turn_round_info[i][3]) for i in idxs)
                r_think_cost = trajectory_thinking_cost(
                    r_billable,
                    p.think_cost_lambda,
                    p.think_cost_free_tokens,
                    cap=p.think_cost_cap,
                )
        r_shaped = base_ret + r_fmt - r_think_cost
        gkey = (t.group,) if attr_r == 0 else (t.group, attr_r)
        ukey = (t.tid, attr_r)
        out_datums.extend(r_datums)
        out_returns.extend([r_shaped] * len(r_datums))
        out_groups.extend([gkey] * len(r_datums))
        out_units.extend([ukey] * len(r_datums))
        out_correct.extend([r_correct] * len(r_datums))

    return out_datums, out_returns, out_groups, out_units, out_correct


def _release_superseded_routing(prev: Transition, next_prompt_ids: list[int]) -> None:
    """Drop previous turn's routed_experts when next_prompt_ids extends it.

    Mirrors ``trajectory_to_data``'s prefix-merge rule: when turn k extends
    turn k-1's full sequence (prompt + response), both merge into one Datum
    whose ``routed_experts`` comes exclusively from the last turn in that
    segment. Freeing superseded routing immediately prevents 50-250 turn
    long-context trajectories from retaining tens of GBs of dead arrays.
    """
    if getattr(prev.ac, "maybe_routing", None) is None:
        return
    prev_ob = prev.ob.to_ints()
    prev_toks = prev.ac.tokens
    n_ob, n_tok = len(prev_ob), len(prev_toks)
    if (
        len(next_prompt_ids) >= n_ob + n_tok
        and next_prompt_ids[:n_ob] == prev_ob
        and next_prompt_ids[n_ob : n_ob + n_tok] == prev_toks
    ):
        prev.ac.maybe_routing = None


def _release_trajectory_routing(t: _Traj) -> None:
    for tr in t.transitions:
        if getattr(tr.ac, "maybe_routing", None) is not None:
            tr.ac.maybe_routing = None


def _trim_traj_to_round(
    t: _Traj,
    cap: int,
    format_reward_weight: float = 0.0,
    think_cost_lambda: float = 0.0,
    think_cost_free_tokens: int = 0,
    think_cost_cap: float = 0.0,
    think_cost_correct_only: bool = False,
) -> int:
    """Trim a trajectory's turns, transitions, and metrics back to meta round ``<= cap``.

    Drops reflection turns at round ``>= cap`` and all turns in rounds ``> cap``,
    preserving ``routed_experts`` for router replay if the preceding solve turn's
    routing was superseded by a reflection turn.
    """
    cap = int(cap)
    trimmed_turns = False
    if t.turn_round_info:
        keep_idx = [
            i for i, info in enumerate(t.turn_round_info)
            if info[0] < cap or (info[0] == cap and not info[1])
        ]
        if len(keep_idx) < len(t.turn_round_info):
            trimmed_turns = True
            keep_set = set(keep_idx)
            if t.transitions and len(t.transitions) == len(t.turn_round_info):
                if keep_idx:
                    last_k = keep_idx[-1]
                    last_tr = t.transitions[last_k]
                    if (
                        getattr(last_tr.ac, "maybe_routing", None) is None
                        and last_k + 1 < len(t.transitions)
                    ):
                        next_tr = t.transitions[last_k + 1]
                        next_routing = getattr(next_tr.ac, "maybe_routing", None)
                        if next_routing is not None:
                            prev_len = len(last_tr.ob.to_ints()) + len(last_tr.ac.tokens)
                            if next_routing.shape[0] >= prev_len:
                                last_tr.ac.maybe_routing = next_routing[:prev_len].copy()
                for idx, tr in enumerate(t.transitions):
                    if idx not in keep_set and getattr(tr.ac, "maybe_routing", None) is not None:
                        tr.ac.maybe_routing = None
                t.transitions = [t.transitions[i] for i in keep_idx]
            t.resp_lens = [t.resp_lens[i] for i in keep_idx]
            t.prompt_lens = [t.prompt_lens[i] for i in keep_idx]
            t.turn_metrics = [t.turn_metrics[i] for i in keep_idx]
            t.turn_round_info = [t.turn_round_info[i] for i in keep_idx]
            if t.turn_neg_lp:
                t.turn_neg_lp = [t.turn_neg_lp[i] for i in keep_idx if i < len(t.turn_neg_lp)]
            if t.turn_log and len(t.turn_log) >= len(keep_idx):
                t.turn_log = [t.turn_log[i] for i in keep_idx if i < len(t.turn_log)]
            t.think_tokens = sum(info[2] for info in t.turn_round_info)
            t.billable_think_tokens = sum(int(info[3]) for info in t.turn_round_info)
            t.n_truncated = sum(int(info[4]) for info in t.turn_round_info)
            t.n_masked = sum(int(info[5]) for info in t.turn_round_info)
            t.n_think_forced = sum(int(info[6]) for info in t.turn_round_info)
            t.turns = len(t.turn_round_info)
            if format_reward_weight and not t.dropped and not t.infra:
                scores = [m["format_ok"] for m in t.turn_metrics if "format_ok" in m]
                t.format_reward = (
                    format_reward_weight * (sum(scores) / len(scores)) if scores else 0.0
                )
            else:
                t.format_reward = 0.0

    truncated_env = False
    if hasattr(t.env, "truncate_to_round"):
        new_reward, new_metrics = t.env.truncate_to_round(cap)
        if not t.infra:
            t.reward = float(new_reward)
        t.episode_metrics = dict(new_metrics)
        t.trimmed_rounds = int(getattr(t.env, "_trimmed_rounds", 0))
        truncated_env = True
    if think_cost_lambda and (trimmed_turns or truncated_env):
        if t.dropped or t.infra:
            t.think_cost = 0.0
        else:
            t.think_cost = _compute_traj_think_cost(
                t,
                think_cost_lambda,
                think_cost_free_tokens,
                think_cost_cap,
                think_cost_correct_only,
                final=True,
            )
    return t.trimmed_rounds


def _rollback_traj_turns(
    t: _Traj,
    keep_max_round: int,
    keep_reflect_at_max: bool,
    format_reward_weight: float = 0.0,
    think_cost_lambda: float = 0.0,
    think_cost_free_tokens: int = 0,
    think_cost_cap: float = 0.0,
) -> None:
    """Keep turns up to ``keep_max_round`` (optionally including its reflection turn)."""
    keep_max_round = int(keep_max_round)
    if not t.turn_round_info:
        return
    keep_idx = [
        i for i, info in enumerate(t.turn_round_info)
        if info[0] < keep_max_round
        or (info[0] == keep_max_round and (keep_reflect_at_max or not info[1]))
    ]
    if len(keep_idx) >= len(t.turn_round_info):
        return
    keep_set = set(keep_idx)
    if t.transitions and len(t.transitions) == len(t.turn_round_info):
        if keep_idx:
            last_k = keep_idx[-1]
            last_tr = t.transitions[last_k]
            if (
                getattr(last_tr.ac, "maybe_routing", None) is None
                and last_k + 1 < len(t.transitions)
            ):
                next_tr = t.transitions[last_k + 1]
                next_routing = getattr(next_tr.ac, "maybe_routing", None)
                if next_routing is not None:
                    prev_len = len(last_tr.ob.to_ints()) + len(last_tr.ac.tokens)
                    if next_routing.shape[0] >= prev_len:
                        last_tr.ac.maybe_routing = next_routing[:prev_len].copy()
        for idx, tr in enumerate(t.transitions):
            if idx not in keep_set and getattr(tr.ac, "maybe_routing", None) is not None:
                tr.ac.maybe_routing = None
        t.transitions = [t.transitions[i] for i in keep_idx]
    t.resp_lens = [t.resp_lens[i] for i in keep_idx]
    t.prompt_lens = [t.prompt_lens[i] for i in keep_idx]
    t.turn_metrics = [t.turn_metrics[i] for i in keep_idx]
    t.turn_round_info = [t.turn_round_info[i] for i in keep_idx]
    if t.turn_neg_lp:
        t.turn_neg_lp = [t.turn_neg_lp[i] for i in keep_idx if i < len(t.turn_neg_lp)]
    if t.turn_log and len(t.turn_log) >= len(keep_idx):
        t.turn_log = [t.turn_log[i] for i in keep_idx if i < len(t.turn_log)]
    t.think_tokens = sum(info[2] for info in t.turn_round_info)
    t.billable_think_tokens = sum(int(info[3]) for info in t.turn_round_info)
    t.think_cost = trajectory_thinking_cost(
        t.billable_think_tokens, think_cost_lambda, think_cost_free_tokens, cap=think_cost_cap
    )
    t.n_truncated = sum(int(info[4]) for info in t.turn_round_info)
    t.n_masked = sum(int(info[5]) for info in t.turn_round_info)
    t.n_think_forced = sum(int(info[6]) for info in t.turn_round_info)
    t.turns = len(t.turn_round_info)
    if format_reward_weight and not t.dropped and not t.infra:
        scores = [m["format_ok"] for m in t.turn_metrics if "format_ok" in m]
        t.format_reward = format_reward_weight * (sum(scores) / len(scores)) if scores else 0.0
    else:
        t.format_reward = 0.0


def _extract_traj_carryover(
    t: _Traj,
    format_reward_weight: float = 0.0,
    think_cost_lambda: float = 0.0,
    think_cost_free_tokens: int = 0,
    think_cost_cap: float = 0.0,
) -> TrajCarryOver | None:
    """Extract a round-boundary (or completed) carry-over snapshot from ``t``."""
    if t.infra or (t.dropped and t.dropped not in ("tail_extra_freeze", "tail_cutoff_freeze")):
        return None
    if t.done and not t.dropped:
        env_ckpt = (
            t.env.export_round_checkpoint(include_done=True)
            if hasattr(t.env, "export_round_checkpoint")
            else None
        )
        return TrajCarryOver(
            sibling=t.sibling,
            tid=t.tid,
            task_key=t.task_key,
            completed=True,
            reward=float(t.reward),
            format_reward=float(t.format_reward),
            think_tokens=int(t.think_tokens),
            think_cost=float(t.think_cost),
            n_think_forced=int(t.n_think_forced),
            n_truncated=int(t.n_truncated),
            n_masked=int(t.n_masked),
            n_appended=int(t.n_appended),
            n_rerendered=int(t.n_rerendered),
            trimmed_rounds=int(t.trimmed_rounds),
            turns=int(t.turns),
            transitions=list(t.transitions),
            resp_lens=list(t.resp_lens),
            prompt_lens=list(t.prompt_lens),
            turn_metrics=list(t.turn_metrics),
            turn_log=list(t.turn_log),
            turn_round_info=list(t.turn_round_info),
            turn_neg_lp=list(t.turn_neg_lp),
            episode_metrics=dict(t.episode_metrics),
            first_pass_round=getattr(t.env, "first_pass_round", None),
            rounds_completed=int(getattr(t.env, "rounds_completed", 1)),
            env_checkpoint=env_ckpt,
            env_summary=t.env.summary() if hasattr(t.env, "summary") else {},
        )
    if not hasattr(t.env, "export_round_checkpoint"):
        return None
    ckpt = t.env.export_round_checkpoint()
    if ckpt is None:
        return None
    if not t.turn_round_info or (t.transitions and len(t.transitions) != len(t.turn_round_info)):
        return None
    keep_max = int(ckpt["keep_max_round"])
    keep_reflect = bool(ckpt["keep_reflect_at_max"])
    # Verify turn_round_info actually contains the completed round(s) matching ckpt
    # (guards against cancellation between env.step() and t.transitions.append()).
    if ckpt["phase"] == "reflect":
        has_solve_turn = any(info[0] == keep_max and not info[1] for info in t.turn_round_info)
        if not has_solve_turn:
            return None
    elif ckpt["phase"] == "solve":
        has_reflect_turn = any(info[0] == keep_max and info[1] for info in t.turn_round_info)
        if not has_reflect_turn:
            return None
    _rollback_traj_turns(
        t, keep_max, keep_reflect, format_reward_weight, think_cost_lambda, think_cost_free_tokens, think_cost_cap
    )
    if not t.turn_round_info:
        return None
    return TrajCarryOver(
        sibling=t.sibling,
        tid=t.tid,
        task_key=t.task_key,
        completed=False,
        reward=float(t.reward),
        format_reward=float(t.format_reward),
        think_tokens=int(t.think_tokens),
        think_cost=float(t.think_cost),
        n_think_forced=int(t.n_think_forced),
        n_truncated=int(t.n_truncated),
        n_masked=int(t.n_masked),
        n_appended=int(t.n_appended),
        n_rerendered=int(t.n_rerendered),
        trimmed_rounds=int(t.trimmed_rounds),
        turns=int(t.turns),
        transitions=list(t.transitions),
        resp_lens=list(t.resp_lens),
        prompt_lens=list(t.prompt_lens),
        turn_metrics=list(t.turn_metrics),
        turn_log=list(t.turn_log),
        turn_round_info=list(t.turn_round_info),
        turn_neg_lp=list(t.turn_neg_lp),
        episode_metrics=dict(t.episode_metrics),
        first_pass_round=ckpt.get("first_pass_round"),
        rounds_completed=int(ckpt.get("completed_rounds", 0)),
        env_checkpoint=ckpt,
        env_summary={},
    )


def _apply_carryover_to_traj(t: _Traj, co: TrajCarryOver) -> None:
    """Restore saved transitions and metrics onto a freshly created ``_Traj``."""
    t.transitions = list(co.transitions)
    t.resp_lens = list(co.resp_lens)
    t.prompt_lens = list(co.prompt_lens)
    t.turn_metrics = list(co.turn_metrics)
    t.turn_log = list(co.turn_log)
    t.turn_round_info = list(co.turn_round_info)
    t.turn_neg_lp = list(co.turn_neg_lp)
    t.think_tokens = int(co.think_tokens)
    t.billable_think_tokens = sum(int(info[3]) for info in t.turn_round_info)
    t.think_cost = float(co.think_cost)
    t.n_think_forced = int(co.n_think_forced)
    t.n_truncated = int(co.n_truncated)
    t.n_masked = int(co.n_masked)
    t.n_appended = int(co.n_appended)
    t.n_rerendered = int(co.n_rerendered)
    t.trimmed_rounds = int(co.trimmed_rounds)
    t.turns = int(co.turns)
    t.format_reward = float(co.format_reward)
    t.reward = float(co.reward)
    t.episode_metrics = dict(co.episode_metrics)
    t.prompt_ids = None
    t.prompt_text = None
    t.last_resp_ids = None
    if co.completed:
        t.done = True


@dataclass
class RolloutResult:
    datums: list                  # 本 rank 进训练的 datum (advantage 待填)
    returns: list[float]          # 与 datums 平行: 所在轨迹的终局奖励
    groups: list[tuple]           # 与 datums 平行: (题,)
    units: list[tuple]            # 与 datums 平行: (轨迹, 0)
    trajs: list[_Traj]
    metrics: dict[str, float]
    correctness: list[bool | None] = field(default_factory=list)  # 与 datums 平行，终局标签
    admitted_groups: int = 0
    cancelled_groups: list[int] = field(default_factory=list)
    completed_rounds: int = 0
    group_caps: dict[int, int] = field(default_factory=dict)
    group_outcomes: dict[int, Any] = field(default_factory=dict)
    effective_completed_rounds: int = 0
    filtered_zero_signal_groups: int = 0
    extra_completed_groups: list[int] = field(default_factory=list)
    extra_ready_groups: list[Any] = field(default_factory=list)
    extra_suspended_groups: list[Any] = field(default_factory=list)
    extra_aborted_groups: list[int] = field(default_factory=list)


async def run_agent_rollout(tasks: list, source, sampling_client, renderer: AgentRenderer,
                            p: RolloutParams, *, train: bool = True, uid_prefix: str = "",
                            log_turns: bool = False) -> RolloutResult:
    owned, workers = [], set()
    affinity_scope = (sampling_client.begin_affinity_scope()
                      if isinstance(sampling_client, DistributedSamplingClient) else None)
    try:
        return await _run_agent_rollout(tasks, source, sampling_client, renderer, p,
            train=train, uid_prefix=uid_prefix, log_turns=log_turns, owned=owned, workers=workers,
            affinity_scope=affinity_scope)
    finally:
        for task in workers:
            if not task.done():
                task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        # Sandboxed environments own containers. Also release them on sampler
        # errors and cancellation, before the next rollout can need their slots.
        await asyncio.gather(*(_close_env(env) for env in owned))
        if affinity_scope is not None:
            await sampling_client.end_affinity_scope(affinity_scope)


async def _close_env(env):
    if hasattr(env, "close"):
        try:
            await env.close()
        except Exception as e:
            logger.warning("[rollout] environment cleanup failed: %s", e)


async def _run_agent_rollout(tasks, source, sampling_client, renderer, p, *,
                             train, uid_prefix, log_turns, owned, workers, affinity_scope=None):
    """COLLECTIVE: 所有 rank 都要进 (本 rank 没有题也要进, 空手陪跑)。"""
    rank, world_size, local_rank = dist_utils.dist_info()
    my_node = dist_utils.node_rank()
    node_lws = dist_utils.local_world_size()
    stop = renderer.stop_token_ids()

    trajs: list[_Traj] = []
    if p.traj_retries < 0:
        raise ValueError("traj_retries must be non-negative")
    max_traj_retries = 0 if train else int(p.traj_retries)
    retryable_drops = ("infra_error", "env_error", "sampling_failed")
    n_per = p.group_size + (p.extra_samples if train else 0)
    tail_extra_mode = bool(train and p.tail_extra_enabled and len(tasks) > 0)
    cutoff_mode = bool(
        train
        and (p.tail_cutoff_min_completed_ratio > 0 or p.tail_cutoff_max_wall_sec > 0)
        and len(tasks) > 0
    )
    carryover_mode = bool(tail_extra_mode or cutoff_mode)
    primary_count = (
        min(len(tasks), max(0, int(p.tail_extra_primary_count)))
        if tail_extra_mode and p.tail_extra_primary_count > 0
        else len(tasks)
    )
    resumed_map: dict[int, SuspendedGroup] = (
        {
            int(k): v
            for k, v in (p.tail_extra_resumed_groups or {}).items()
            if 0 <= int(k) < primary_count
        }
        if carryover_mode
        else {}
    )
    refill_mode = bool(train and p.refill_target_rounds > 0 and primary_count > 0)
    use_coordinator = bool(
        train and (p.extra_samples > 0 or p.meta_early_stop or refill_mode or carryover_mode)
    )
    refill_max_active = (
        (p.refill_max_active_groups or primary_count) if refill_mode else primary_count
    )
    initial_admitted = (
        min(refill_max_active, primary_count) if refill_mode else primary_count
    )

    slots = trajectory_slots(
        primary_count, n_per, rank, world_size, p.shard_trajectories,
        num_nodes=dist_utils.num_nodes(),
    )
    slot_groups: dict[int, list[int]] = {}
    for gi, j in slots:
        slot_groups.setdefault(gi, []).append(j)
    if resumed_map:
        for gi, sg in resumed_map.items():
            if (sg.owner_node < 0 or my_node == sg.owner_node) and sg.local_siblings:
                slot_groups[gi] = list(sg.local_siblings)
            else:
                slot_groups.pop(gi, None)
    waiting = deque() if (refill_mode or carryover_mode) else deque(slot_groups.items())
    by_group: dict[int, list[_Traj]] = {}
    extra_local_siblings: dict[int, list[int]] = {}
    extra_frozen_groups: dict[int, list[_Traj]] = {}
    task_capacity = p.task_concurrency or len(waiting)
    next_progress = 0.0

    # Group round-cap hooks (populated by _run_independently / _run_waves, or local fallback).
    local_group_caps: dict[int, int] = {}
    for gi, sg in resumed_map.items():
        if sg.group_cap is not None:
            local_group_caps[gi] = int(sg.group_cap)
    pending_pass_reports: list[tuple[int, int]] = []
    get_group_cap_impl: Callable[[int], Any] | None = None
    report_group_pass_impl: Callable[[int, int], Any] | None = None

    async def _query_group_cap(gi: int) -> int | None:
        if not p.meta_early_stop:
            return None
        local_cap = local_group_caps.get(gi)
        if get_group_cap_impl is not None:
            remote_cap = get_group_cap_impl(gi)
            if asyncio.iscoroutine(remote_cap):
                remote_cap = await remote_cap
            if remote_cap is not None:
                remote_cap = int(remote_cap)
                local_cap = remote_cap if local_cap is None else min(local_cap, remote_cap)
                local_group_caps[gi] = local_cap
        return local_cap

    async def _publish_group_pass(gi: int, passed_round: int) -> int | None:
        if not p.meta_early_stop:
            return None
        passed_round = int(passed_round)
        prev = local_group_caps.get(gi)
        cap = passed_round if prev is None else min(prev, passed_round)
        local_group_caps[gi] = cap
        pending_pass_reports.append((gi, passed_round))
        if report_group_pass_impl is not None:
            remote_cap = report_group_pass_impl(gi, passed_round)
            if asyncio.iscoroutine(remote_cap):
                remote_cap = await remote_cap
            if remote_cap is not None:
                cap = min(cap, int(remote_cap))
                local_group_caps[gi] = cap
        return cap

    def _should_retry(t: _Traj) -> bool:
        return (
            max_traj_retries > 0
            and t.attempt < max_traj_retries
            and (t.infra or t.dropped in retryable_drops)
        )

    def completed(t):
        return (
            bool(t.done or t.dropped)
            and not _should_retry(t)
            and not t.inflight
            and (t.proc is None or t.proc.done())
        )

    def report_progress(status="running", *, force=False):
        nonlocal next_progress
        if not p.progress_path or (not force and time.monotonic() < next_progress):
            return
        next_progress = time.monotonic() + 2
        value = dict(pid=os.getpid(), hostname=socket.gethostname(), rank=rank,
            updated_at=time.time(), batch=uid_prefix, status=status,
            batch_size=len(slot_groups), samples_per_task=n_per, total=len(slots),
            shard_trajectories=p.shard_trajectories,
            initialized=len(trajs), completed=sum(completed(t) for t in trajs),
            generating=sum(t.inflight for t in trajs),
            environment=sum(not t.inflight and not completed(t) and t.proc is not None for t in trajs),
            dropped=sum(bool(t.dropped) for t in trajs),
            turns_completed=sum(len(t.turn_metrics) for t in trajs),
            generated_tokens=sum(sum(t.resp_lens) for t in trajs))
        if p.task_concurrency is not None:
            value.update(tasks_waiting=len(waiting),
                         tasks_active=sum(not all(completed(t) for t in group) for group in by_group.values()))
        try:
            from arl.experiments.artifacts import write_json
            Path(p.progress_path).parent.mkdir(parents=True, exist_ok=True)
            write_json(p.progress_path, value)
        except OSError as exc:
            logger.warning("could not write rollout progress: %s", exc)

    report_progress("initializing", force=True)

    async def admit_group(gi: int, siblings: list[int], status: str = "running") -> list[_Traj]:
        if not siblings or gi in by_group:
            return []
        task = tasks[gi]
        key = source.task_key(task)
        sg = resumed_map.get(gi)
        group = by_group[gi] = []
        for j in siblings:
            co = sg.local_trajs.get(j) if sg is not None else None
            env = source.make_env(task, uid=f"{uid_prefix}r{rank}-g{gi}-{j}")
            if p.meta_early_stop and hasattr(env, "bind_group_cap_hooks"):
                env.bind_group_cap_hooks(get_round_cap=lambda g=gi: _query_group_cap(g))
            owned.append(env)
            if (
                co is not None
                and co.env_checkpoint is not None
                and hasattr(env, "restore_round_checkpoint")
            ):
                env.restore_round_checkpoint(co.env_checkpoint)
            t = _Traj(env=env, group=gi, tid=gi * n_per + j, task_key=key, sibling=j)
            if co is not None and co.completed:
                _apply_carryover_to_traj(t, co)
                t.done = True
            else:
                await env.reset()
                if co is not None:
                    _apply_carryover_to_traj(t, co)
                    t.done = False
                if getattr(env, "done", False):
                    # Resumed env hit an already-locked group_cap during reset().
                    t.done = True
                    out = await env.finish("cap_reached")
                    t.reward, t.infra = float(out.reward), bool(out.infra_error)
                    t.episode_metrics = dict(out.metrics or {})
                    cap_hit = getattr(env, "stopped_by_cap", None)
                    if cap_hit is not None:
                        _trim_traj_to_round(
                            t,
                            int(cap_hit),
                            p.format_reward_weight,
                            p.think_cost_lambda,
                            p.think_cost_free_tokens,
                            p.think_cost_cap,
                            p.think_cost_correct_only,
                        )
            group.append(t)
            trajs.append(t)
            report_progress(status)
        return group

    async def admit_groups(status="running"):
        admitted = []
        for gi, siblings in list(by_group.items()):
            if all(completed(t) for t in siblings):
                del by_group[gi]
        while waiting and len(by_group) < task_capacity:
            gi, siblings = waiting.popleft()
            admitted.extend(await admit_group(gi, siblings, status=status))
        return admitted

    if refill_mode or carryover_mode:
        for gi in range(initial_admitted):
            siblings = slot_groups.get(gi)
            if siblings:
                await admit_group(gi, siblings, status="initializing")
    else:
        await admit_groups("initializing")

    pending: list[SampleRequest] = []
    req_meta: dict[str, _Traj] = {}
    procs = workers
    outstanding = 0
    n_ctx_overflow = n_sample_fail = n_env_error = n_traj_retries = 0

    def _replace_traj(old_t: _Traj, new_t: _Traj) -> None:
        for i, item in enumerate(trajs):
            if item is old_t:
                trajs[i] = new_t
                break
        group = by_group.get(old_t.group)
        if group is not None:
            for i, item in enumerate(group):
                if item is old_t:
                    group[i] = new_t
                    break

    async def _prepare_retry(t: _Traj) -> _Traj:
        nonlocal n_traj_retries, n_env_error
        n_traj_retries += 1
        reason = t.dropped or ("infra_error" if t.infra else "error")
        detail = str(t.episode_metrics.get("infra_error_detail") or "")
        suffix = f" ({detail[:200]})" if detail else ""
        logger.warning(
            "traj %s (%s) attempt %d/%d failed with %s%s; retrying",
            t.tid, t.task_key, t.attempt + 1, max_traj_retries + 1, reason, suffix,
        )
        _release_trajectory_routing(t)
        await _close_env(t.env)
        try:
            owned.remove(t.env)
        except ValueError:
            pass
        next_attempt = t.attempt + 1
        env = source.make_env(
            tasks[t.group],
            uid=f"{uid_prefix}r{rank}-g{t.group}-{t.sibling}-r{next_attempt}",
        )
        owned.append(env)
        new_t = _Traj(
            env=env,
            group=t.group,
            tid=t.tid,
            task_key=t.task_key,
            sibling=t.sibling,
            attempt=next_attempt,
        )
        _replace_traj(t, new_t)
        try:
            await env.reset()
        except Exception as e:  # noqa: BLE001
            n_env_error += 1
            logger.warning(
                "traj %s (%s) retry %d: env.reset failed (%s: %s); trajectory dropped",
                new_t.tid, new_t.task_key, next_attempt, type(e).__name__, e,
            )
            new_t.done, new_t.dropped = True, "env_error"
            await _close_env(env)
        report_progress()
        return new_t

    def settle(t: _Traj) -> None:
        if not t.dropped and not t.infra:
            if p.format_reward_weight:
                scores = [m["format_ok"] for m in t.turn_metrics if "format_ok" in m]
                if scores:
                    t.format_reward = p.format_reward_weight * (sum(scores) / len(scores))
            if p.think_cost_lambda:
                t.think_cost = _compute_traj_think_cost(
                    t,
                    p.think_cost_lambda,
                    p.think_cost_free_tokens,
                    p.think_cost_cap,
                    p.think_cost_correct_only,
                    final=True,
                )
        if p.on_trajectory_done is not None:
            p.on_trajectory_done(t)

    async def _end(t: _Traj, reason: str, *, auto_settle: bool = True) -> None:
        """训练器要求提前收尾: 奖励照常结算 (env.finish), 轨迹到此为止。"""
        t.done = True
        try:
            out = await t.env.finish(reason)
            t.reward, t.infra = float(out.reward), bool(out.infra_error)
            t.episode_metrics = dict(out.metrics or {})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"traj {t.tid} ({t.task_key}): env.finish failed: {e}")
            t.dropped = t.dropped or "env_error"
        finally:
            await _close_env(t.env)
        if auto_settle:
            settle(t)

    async def _request_for(t: _Traj, *, auto_settle: bool = True) -> SampleRequest | None:
        nonlocal n_ctx_overflow
        cont = None
        if t.turns > 0 and t.prompt_ids is not None and t.last_resp_ids is not None:
            cont = renderer.continue_prompt(t.env, t.prompt_ids, t.prompt_text or "",
                                            t.last_resp_ids, p.prompt_budget)
        if cont is not None:
            ids, text = cont
            t.n_appended += 1
        else:
            ids, text, _a = renderer.fit(t.env, p.prompt_budget, p.max_aggressiveness)
            if ids is None:
                n_ctx_overflow += 1
                await _end(t, f"{PROMPT_OVER_BUDGET} {p.prompt_budget} at every compression level",
                           auto_settle=auto_settle)
                return None
            t.n_rerendered += int(t.turns > 0)
        t.prompt_ids, t.prompt_text = ids, text
        tid_tag = f"{t.tid}.r{t.attempt}" if t.attempt else f"{t.tid}"
        rid = (f"{affinity_scope}.{tid_tag}:{t.turns}" if affinity_scope is not None
               else f"{tid_tag}:{t.turns}")
        aff_extras: dict[str, Any] = {}
        if affinity_scope is not None:
            aff_extras["affinity_scope"] = affinity_scope
            aff_extras["affinity_key"] = f"{affinity_scope}:{t.tid}"
            if (
                len(tasks) > 1
                and os.environ.get("KERNEL_RL_GROUP_AFFINITY", "0").strip().lower() in ("1", "true", "yes")
            ):
                aff_extras["affinity_group"] = f"{affinity_scope}:g{t.group}"
        return SampleRequest(
            prompt_ids=ids, num_samples=1, max_tokens=p.gen_cap,
            temperature=p.temperature, top_p=p.top_p, top_k=p.top_k,
            stop=stop, extras={"req_id": rid, **aff_extras}, think_budget=p.think_budget,
            think_force_ids=p.think_force_ids, think_end_ids=p.think_end_ids)

    def _enqueue(t: _Traj, request: SampleRequest | None) -> None:
        if request is not None:
            req_meta[request.extras['req_id']] = t
            t.inflight = True
            pending.append(request)

    async def _finish_turn(t: _Traj, seq, prompt_ids: list[int], *, auto_settle: bool = True) -> SampleRequest | None:
        nonlocal n_env_error
        try:
            if train:
                from arl.algorithms.rollout_data import validate_sample
                try:
                    validate_sample(seq)
                except ValueError as exc:
                    logger.warning('traj %s: invalid on-policy trace: %s', t.tid, exc)
                    t.done, t.dropped = True, 'invalid_trace'
                    return
            resp = TokensWithLogprobs(tokens=seq.tokens, maybe_logprobs=seq.logprobs,
                                      stop_reason=seq.stop_reason,
                                      maybe_mask=getattr(seq, "loss_mask", None),
                                      maybe_routing=getattr(seq, "routed_experts", None))
            truncated = resp.stop_reason == "length"
            n_think, _ = thinking_cost(resp, renderer.tokenizer, p.think_cost_lambda, 0)
            think_forced = bool(getattr(seq, "think_forced", False))
            t.n_think_forced += int(think_forced)
            t.think_tokens += n_think
            text = renderer.decode(resp.tokens)
            t.resp_lens.append(len(resp.tokens))
            t.prompt_lens.append(len(prompt_ids))
            t.turn_neg_lp.append(_turn_neg_lp(resp.maybe_logprobs, resp.maybe_mask))
            t.n_truncated += int(truncated)
            if p.on_turn_returned is not None:
                p.on_turn_returned()
            try:
                out = await t.env.step(text, truncated=truncated)
            except Exception as e:  # noqa: BLE001 -- 单条轨迹的环境异常不拖垮整批
                n_env_error += 1
                logger.warning(f"traj {t.tid} ({t.task_key}) turn {t.turns}: env.step raised "
                               f"{type(e).__name__}: {e}; trajectory dropped")
                t.done, t.dropped = True, "env_error"
                if auto_settle:
                    settle(t)
                return
            turn_metrics = dict(out.metrics or {})
            t.turn_metrics.append(turn_metrics)
            valid_think = 0 if turn_metrics.get("format_ok") == 0 else n_think
            prev_cost = t.think_cost
            t.billable_think_tokens += valid_think
            t.think_cost = trajectory_thinking_cost(
                t.billable_think_tokens, p.think_cost_lambda, p.think_cost_free_tokens, cap=p.think_cost_cap
            )
            cost = t.think_cost - prev_cost
            meta_round = int(turn_metrics.get("meta/round", 0))
            is_reflect = bool(turn_metrics.get("meta/phase_reflect", 0.0) >= 0.5)
            masked_turn = bool(train and truncated and p.truncated_turn == "mask")
            t.turn_round_info.append((
                meta_round, is_reflect, n_think, valid_think, truncated, masked_turn, think_forced
            ))
            if log_turns:
                t.turn_log.append({"turn": t.turns, "response": text, "stop_reason": resp.stop_reason,
                                   "tool_results": list(getattr(out, "tool_results", []) or []),
                                   "prompt_tokens": len(prompt_ids), "response_tokens": len(resp.tokens)})
                if p.think_cost_lambda:
                    t.turn_log[-1].update(think_tokens=n_think, think_cost=cost)

            t.last_resp_ids = list(resp.tokens)
            if train:
                if truncated and p.truncated_turn == "drop_traj":
                    t.dropped = "truncated"
                if masked_turn:
                    # 留在序列里 (后面的轮次以它为前缀), 只是不进 loss
                    resp = TokensWithLogprobs(tokens=resp.tokens, maybe_logprobs=resp.maybe_logprobs,
                                              stop_reason=resp.stop_reason,
                                              maybe_mask=[0.0] * len(resp.tokens), maybe_routing=resp.maybe_routing)
                    t.n_masked += 1
                if t.transitions and not is_reflect:
                    _release_superseded_routing(t.transitions[-1], prompt_ids)
                t.transitions.append(Transition(ob=tinker.ModelInput.from_ints(prompt_ids), ac=resp,
                                                reward=0.0, episode_done=False, metrics={}))

            if out.done:
                t.done = True
                t.reward, t.infra = float(out.reward), bool(out.infra_error)
                t.episode_metrics = dict(out.metrics or {})
                if p.meta_early_stop and not t.dropped and not t.infra:
                    stopped_cap = getattr(t.env, "stopped_by_cap", None)
                    if stopped_cap is not None:
                        _trim_traj_to_round(
                            t,
                            int(stopped_cap),
                            p.format_reward_weight,
                            p.think_cost_lambda,
                            p.think_cost_free_tokens,
                            p.think_cost_cap,
                            p.think_cost_correct_only,
                        )
                    pass_round = getattr(t.env, "first_pass_round", None)
                    if pass_round is not None:
                        await _publish_group_pass(t.group, int(pass_round))
                if auto_settle:
                    settle(t)
            elif t.dropped:
                _release_trajectory_routing(t)
                await _end(t, "dropped", auto_settle=auto_settle)
            else:
                t.turns += 1
                return await _request_for(t, auto_settle=auto_settle)
        finally:
            if t.dropped:
                _release_trajectory_routing(t)
            if t.done or t.dropped:
                await _close_env(t.env)
            t.proc = None
        return None

    async def _retry_in_wave(t: _Traj) -> None:
        while _should_retry(t):
            t = await _prepare_retry(t)
            if not t.done:
                req = await _request_for(t, auto_settle=False)
                if req is not None:
                    _enqueue(t, req)
                    return
        settle(t)

    async def _start_or_settle_wave(t: _Traj) -> None:
        if t.done or t.dropped:
            settle(t)
            return
        req = await _request_for(t, auto_settle=False)
        if req is not None:
            _enqueue(t, req)
            return
        if _should_retry(t):
            await _retry_in_wave(t)
        else:
            settle(t)

    async def _handle_wave_sample_fail(t: _Traj) -> None:
        try:
            await _end(t, "sampling failed", auto_settle=False)
            if _should_retry(t):
                await _retry_in_wave(t)
            else:
                settle(t)
        finally:
            t.proc = None

    async def _finish_and_enqueue(t: _Traj, seq, prompt_ids: list[int]) -> None:
        req = await _finish_turn(t, seq, prompt_ids, auto_settle=False)
        if req is not None:
            _enqueue(t, req)
            return
        if not (t.done or t.dropped):
            return
        if _should_retry(t):
            await _retry_in_wave(t)
        else:
            settle(t)

    async def _run_trajectory(t: _Traj, sample) -> _Traj:
        nonlocal n_sample_fail
        while True:
            if not t.done:
                t.proc = asyncio.current_task()
                request = await _request_for(t, auto_settle=False)
                while request is not None:
                    t.inflight = True
                    try:
                        seq = await sample(request)
                    finally:
                        t.inflight = False
                    t.proc = asyncio.current_task()
                    if seq is None:
                        n_sample_fail += 1
                        t.dropped = 'sampling_failed'
                        await _end(t, 'sampling failed', auto_settle=False)
                        break
                    request = await _finish_turn(t, seq, request.prompt_ids, auto_settle=False)
            if not _should_retry(t):
                settle(t)
                return t
            t = await _prepare_retry(t)

    coord_summary: dict[str, Any] = {}
    n_extra_dropped = 0
    n_refill_cancelled = 0

    async def _run_independently() -> None:
        nonlocal n_extra_dropped, n_refill_cancelled, coord_summary
        nonlocal get_group_cap_impl, report_group_pass_impl
        selection_options = (
            (p.group_size, n_per, p.shard_trajectories) if use_coordinator else None
        )
        resumed_caps = {
            gi: int(sg.group_cap)
            for gi, sg in resumed_map.items()
            if sg.group_cap is not None
        }
        resumed_owners = {gi: int(sg.owner_node) for gi, sg in resumed_map.items()}
        resumed_node_counts = {
            gi: dict(sg.node_counts)
            for gi, sg in resumed_map.items()
            if sg.node_counts
        }
        rollout_options = (
            dict(
                early_stop_on_pass=p.meta_early_stop,
                meta_rounds=p.meta_rounds,
                target_rounds=p.refill_target_rounds if refill_mode else 0,
                max_active_groups=refill_max_active,
                total_tasks=len(tasks),
                max_refills_per_slot=p.curriculum_max_refills,
                filter_zero_signal=p.curriculum_filter_zero_signal,
                filter_r0_all_pass=p.curriculum_filter_r0_all_pass,
                filter_all_fail=p.curriculum_filter_all_fail,
                tail_extra_enabled=tail_extra_mode,
                tail_extra_primary_count=primary_count,
                tail_extra_max_groups_per_node=p.tail_extra_max_groups_per_node,
                tail_extra_off_policy=p.tail_extra_off_policy,
                tail_extra_max_extra_groups=p.tail_extra_max_extra_groups,
                tail_extra_resumed_caps=resumed_caps,
                tail_extra_resumed_owners=resumed_owners,
                tail_extra_resumed_node_counts=resumed_node_counts,
                tail_cutoff_min_completed_ratio=p.tail_cutoff_min_completed_ratio if cutoff_mode else 0.0,
                tail_cutoff_grace_sec=p.tail_cutoff_grace_sec if cutoff_mode else 0.0,
                tail_cutoff_max_wall_sec=p.tail_cutoff_max_wall_sec if cutoff_mode else 0.0,
                world_size=world_size,
            )
            if use_coordinator
            else None
        )
        async with rollout_sampler(
            sampling_client,
            selection_options=selection_options,
            rollout_options=rollout_options,
            summary_out=coord_summary if selection_options is not None else None,
        ) as (sample, select):
            if selection_options is not None and p.meta_early_stop:
                get_group_cap_impl = lambda g: select('get_cap', g)
                report_group_pass_impl = lambda g, r: select('report_pass', g, r)

            async def run_and_report(t):
                t = await _run_trajectory(t, sample)
                if selection_options is not None:
                    eligible = bool(t.done and not t.dropped and not t.infra)
                    rounds_done = int(getattr(t.env, "rounds_completed", 1))
                    pass_round = getattr(t.env, "first_pass_round", None) if eligible else None
                    reward = float(t.shaped_reward) if eligible else None
                    await select('complete', t.group, t.tid, eligible, rounds_done, pass_round, reward)

            trajectories = {t.tid: asyncio.create_task(run_and_report(t)) for t in trajs}
            newly_spawned: list[asyncio.Task] = []

            async def stop_extras(group, siblings):
                nonlocal n_extra_dropped, n_refill_cancelled
                decision = await select('wait', group)
                if decision.get('failed'):
                    raise RuntimeError('async rollout failed before oversample selection')
                if decision['keep'] is None:
                    return
                keep = set(decision['keep'])
                reason = decision.get('reason') or 'extra_sample'
                extras = [t for t in siblings if t.tid not in keep]
                if reason in ('tail_extra_freeze', 'tail_cutoff_freeze'):
                    for t in extras:
                        task = trajectories.get(t.tid)
                        if task is not None and not task.done():
                            task.cancel()
                    await asyncio.gather(
                        *(trajectories[t.tid] for t in extras if t.tid in trajectories),
                        return_exceptions=True,
                    )
                    await asyncio.gather(*(_close_env(t.env) for t in extras))
                    extra_frozen_groups[group] = list(siblings)
                    return
                if reason == 'refill_budget_reached':
                    n_refill_cancelled += len(extras)
                elif reason != 'tail_extra_abort':
                    n_extra_dropped += len(extras)
                for t in extras:
                    t.dropped, t.done = reason, True
                    _release_trajectory_routing(t)
                    trajectories[t.tid].cancel()
                await asyncio.gather(*(trajectories[t.tid] for t in extras), return_exceptions=True)
                await asyncio.gather(*(_close_env(t.env) for t in extras))

            async def admit_watcher():
                next_gi = initial_admitted
                while True:
                    msg = await select('wait_admit', next_gi)
                    if msg.get('failed'):
                        raise RuntimeError('async rollout failed while waiting for refill admission')
                    gi = msg.get('group')
                    if gi is None:
                        return
                    next_gi = int(gi) + 1
                    siblings = slot_groups.get(int(gi))
                    if not siblings:
                        continue
                    group_trajs = await admit_group(int(gi), siblings, status="running")
                    for t in group_trajs:
                        worker = asyncio.create_task(run_and_report(t))
                        trajectories[t.tid] = worker
                        workers.add(worker)
                        newly_spawned.append(worker)
                    if selection_options is not None and group_trajs:
                        stopper = asyncio.create_task(stop_extras(int(gi), group_trajs))
                        workers.add(stopper)
                        newly_spawned.append(stopper)

            async def extra_watcher():
                seq = 0
                while True:
                    msg = await select('wait_extra', my_node, seq)
                    if msg.get('failed'):
                        raise RuntimeError('async rollout failed while waiting for tail extra admission')
                    gi = msg.get('group')
                    if gi is None:
                        return
                    seq = int(msg.get('seq', seq + 1))
                    siblings = node_local_siblings(int(gi), n_per, local_rank, node_lws)
                    extra_local_siblings[int(gi)] = list(siblings)
                    if not siblings:
                        continue
                    group_trajs = await admit_group(int(gi), siblings, status="running")
                    for t in group_trajs:
                        worker = asyncio.create_task(run_and_report(t))
                        trajectories[t.tid] = worker
                        workers.add(worker)
                        newly_spawned.append(worker)
                    if selection_options is not None and group_trajs:
                        stopper = asyncio.create_task(stop_extras(int(gi), group_trajs))
                        workers.add(stopper)
                        newly_spawned.append(stopper)

            local = set(trajectories.values())
            if selection_options is not None:
                local.update(asyncio.create_task(stop_extras(group, siblings))
                             for group, siblings in by_group.items())
            if refill_mode:
                local.add(asyncio.create_task(admit_watcher()))
            if tail_extra_mode:
                local.add(asyncio.create_task(extra_watcher()))
            workers.update(local)
            report_progress(force=True)
            try:
                while local:
                    done, local = await asyncio.wait(local, timeout=2,
                                                     return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        if not task.cancelled():
                            task.result()
                        workers.discard(task)
                    if newly_spawned:
                        local.update(newly_spawned)
                        newly_spawned.clear()
                    if done and waiting:
                        for t in await admit_groups():
                            worker = asyncio.create_task(run_and_report(t))
                            workers.add(worker)
                            local.add(worker)
                    report_progress()
                report_progress(force=True)
            except Exception:
                if selection_options is not None:
                    try:
                        await select('abort')
                    except Exception:
                        logger.exception('could not abort async rollout selection')
                raise
            finally:
                get_group_cap_impl = None
                report_group_pass_impl = None
                for task in local:
                    task.cancel()
                await asyncio.gather(*local, return_exceptions=True)

    dropped_rids: set[str] = set()
    abort_rids: list[str] = []
    wave = 0

    def _complete(t: _Traj) -> bool:
        return (
            not t.inflight
            and (t.proc is None or t.proc.done())
            and (t.done or bool(t.dropped))
            and not _should_retry(t)
        )

    async def _run_waves() -> None:
        nonlocal outstanding, n_sample_fail, n_extra_dropped, n_refill_cancelled, abort_rids, wave
        nonlocal coord_summary, get_group_cap_impl, report_group_pass_impl
        wave_rank_to_node = None
        if tail_extra_mode:
            if world_size > 1:
                nodes_list = dist_utils.all_gather_object(my_node, group=dist_utils.gloo_group())
                wave_rank_to_node = {r_idx: int(nid) for r_idx, nid in enumerate(nodes_list)}
            else:
                wave_rank_to_node = {0: my_node}
        wave_coord = (
            _GroupSelection(
                p.group_size,
                n_per,
                p.shard_trajectories,
                early_stop_on_pass=p.meta_early_stop,
                meta_rounds=p.meta_rounds,
                target_rounds=p.refill_target_rounds if refill_mode else 0,
                max_active_groups=refill_max_active,
                total_tasks=len(tasks),
                max_refills_per_slot=p.curriculum_max_refills,
                filter_zero_signal=p.curriculum_filter_zero_signal,
                filter_r0_all_pass=p.curriculum_filter_r0_all_pass,
                filter_all_fail=p.curriculum_filter_all_fail,
                tail_extra_enabled=tail_extra_mode,
                tail_extra_primary_count=primary_count,
                tail_extra_max_groups_per_node=p.tail_extra_max_groups_per_node,
                tail_extra_off_policy=p.tail_extra_off_policy,
                tail_extra_max_extra_groups=p.tail_extra_max_extra_groups,
                tail_extra_resumed_caps={
                    gi: int(sg.group_cap)
                    for gi, sg in resumed_map.items()
                    if sg.group_cap is not None
                },
                tail_extra_resumed_owners={gi: int(sg.owner_node) for gi, sg in resumed_map.items()},
                tail_extra_resumed_node_counts={
                    gi: dict(sg.node_counts) for gi, sg in resumed_map.items() if sg.node_counts
                },
                tail_cutoff_min_completed_ratio=p.tail_cutoff_min_completed_ratio if cutoff_mode else 0.0,
                tail_cutoff_grace_sec=p.tail_cutoff_grace_sec if cutoff_mode else 0.0,
                tail_cutoff_max_wall_sec=p.tail_cutoff_max_wall_sec if cutoff_mode else 0.0,
                rank_to_node=wave_rank_to_node,
                world_size=world_size,
            )
            if use_coordinator
            else None
        )
        local_extra_seq = 0
        if wave_coord is not None and p.meta_early_stop:
            def _wave_key(g: int):
                return g if p.shard_trajectories else (rank, g)

            get_group_cap_impl = lambda g: wave_coord.group_caps.get(_wave_key(g))

            def _wave_report_pass(g: int, r: int):
                key = _wave_key(g)
                entry = wave_coord.groups.get(key)
                if entry is None or not entry[0].done():
                    return wave_coord._update_cap(key, r)
                return wave_coord.group_caps.get(key)

            report_group_pass_impl = _wave_report_pass

        reported_complete: set[int] = set()
        handled_decided: set = set()
        local_admitted_count = initial_admitted if refill_mode else len(tasks)

        try:
            for t in list(trajs):
                await _start_or_settle_wave(t)
            report_progress(force=True)
            while True:
                to_submit = list(pending)
                pending.clear()
                outstanding += len(to_submit)
                got = await sampling_client.submit_and_poll(to_submit, timeout=p.poll_seconds,
                                                            abort=abort_rids)
                abort_rids = []
                wave += 1
                for rid, seq in got:
                    t = req_meta.pop(rid, None)
                    if t is None:
                        if rid not in dropped_rids:
                            logger.warning(f"received a req_id not belonging to this rollout {rid}, discarding")
                        continue
                    outstanding -= 1
                    t.inflight = False
                    if seq is None:
                        n_sample_fail += 1
                        t.dropped = 'sampling_failed'
                        t.proc = asyncio.create_task(_handle_wave_sample_fail(t))
                    else:
                        t.proc = asyncio.create_task(_finish_and_enqueue(t, seq, t.prompt_ids or []))
                    procs.add(t.proc)
                for pr in [pr for pr in procs if pr.done()]:
                    procs.discard(pr)
                    if not pr.cancelled():
                        pr.result()
                if wave_coord is not None:
                    local_passes = list(pending_pass_reports)
                    pending_pass_reports.clear()
                    local_completes = []
                    for t in trajs:
                        if (
                            t.tid in reported_complete
                            or t.dropped in ("extra_sample", "refill_budget_reached")
                            or not _complete(t)
                        ):
                            continue
                        reported_complete.add(t.tid)
                        eligible = bool(t.done and not t.dropped and not t.infra)
                        rounds_done = int(getattr(t.env, "rounds_completed", 1))
                        pass_round = getattr(t.env, "first_pass_round", None) if eligible else None
                        reward = float(t.shaped_reward) if eligible else None
                        local_completes.append((t.group, t.tid, eligible, rounds_done, pass_round, reward, rank))
                    if (p.shard_trajectories or tail_extra_mode) and world_size > 1:
                        gathered = dist_utils.all_gather_object(
                            (local_passes, local_completes), group=dist_utils.gloo_group()
                        )
                    else:
                        gathered = [(local_passes, local_completes)]
                    for passes, _ in gathered:
                        for gi, pr in passes:
                            cap = await wave_coord.dispatch('report_pass', [gi, pr], rank)
                            if cap is not None:
                                prev = local_group_caps.get(gi)
                                local_group_caps[gi] = cap if prev is None else min(prev, cap)
                    all_completes = sorted(
                        (rec for _, comps in gathered for rec in comps),
                        key=lambda rec: rec[1],
                    )
                    for gi, tid, eligible, rounds_done, pass_round, reward, origin_r in all_completes:
                        await wave_coord.dispatch(
                            'complete', [gi, tid, eligible, rounds_done, pass_round, reward], origin_r
                        )
                    cancelled: list[asyncio.Task] = []
                    newly: list[_Traj] = []
                    for key, (decision, _, _) in list(wave_coord.groups.items()):
                        if not decision.done() or key in handled_decided:
                            continue
                        handled_decided.add(key)
                        dec = decision.result()
                        if dec.get('keep') is None:
                            continue
                        keep = set(dec['keep'])
                        reason = dec.get('reason') or 'extra_sample'
                        gi = key if isinstance(key, int) else key[1]
                        if reason in ('tail_extra_freeze', 'tail_cutoff_freeze'):
                            group_list = list(by_group.get(gi, []))
                            for t in group_list:
                                if t.tid in keep:
                                    continue
                                newly.append(t)
                                if t.proc is not None and not t.proc.done():
                                    t.proc.cancel()
                                    cancelled.append(t.proc)
                            if group_list:
                                extra_frozen_groups[gi] = group_list
                            continue
                        for t in by_group.get(gi, []):
                            if t.tid in keep or t.dropped in _DROPPED_EXCLUDED:
                                continue
                            newly.append(t)
                            t.dropped, t.done = reason, True
                            _release_trajectory_routing(t)
                            if t.proc is not None and not t.proc.done():
                                t.proc.cancel()
                                cancelled.append(t.proc)
                            if reason == 'refill_budget_reached':
                                n_refill_cancelled += 1
                            elif reason != 'tail_extra_abort':
                                n_extra_dropped += 1
                    if newly:
                        newly_set = {t.tid for t in newly}
                        pending_rids = {r.extras["req_id"] for r in pending}
                        for rid, t in list(req_meta.items()):
                            if t.tid not in newly_set:
                                continue
                            del req_meta[rid]
                            dropped_rids.add(rid)
                            t.inflight = False
                            if rid in pending_rids:
                                continue
                            abort_rids.append(rid)
                            outstanding -= 1
                        pending[:] = [r for r in pending if r.extras["req_id"] in req_meta]
                        if cancelled:
                            await asyncio.gather(*cancelled, return_exceptions=True)
                            for pr in cancelled:
                                procs.discard(pr)
                        await asyncio.gather(*(_close_env(t.env) for t in newly))
                    if refill_mode:
                        while local_admitted_count < wave_coord.admitted_count:
                            gi = local_admitted_count
                            local_admitted_count += 1
                            siblings = slot_groups.get(gi)
                            if siblings:
                                for t in await admit_group(gi, siblings, status="running"):
                                    await _start_or_settle_wave(t)
                    if tail_extra_mode and wave_coord.tail_extra is not None:
                        wave_coord._notify_tail_dispatched(wave_coord.tail_extra.maybe_dispatch_extra())
                        node_log = wave_coord.tail_extra.node_dispatch_log.get(my_node, [])
                        while local_extra_seq < len(node_log):
                            egi = int(node_log[local_extra_seq])
                            local_extra_seq += 1
                            siblings = node_local_siblings(egi, n_per, local_rank, node_lws)
                            extra_local_siblings[egi] = list(siblings)
                            if siblings:
                                for t in await admit_group(egi, siblings, status="running"):
                                    if not t.done:
                                        await _start_or_settle_wave(t)
                if waiting:
                    for t in await admit_groups():
                        await _start_or_settle_wave(t)
                more_admit = bool(
                    (refill_mode and wave_coord is not None and local_admitted_count < wave_coord.admitted_count)
                    or (
                        tail_extra_mode
                        and wave_coord is not None
                        and wave_coord.tail_extra is not None
                        and local_extra_seq < len(wave_coord.tail_extra.node_dispatch_log.get(my_node, ()))
                    )
                )
                local = float(outstanding + len(procs) + len(pending) + bool(abort_rids) + bool(waiting) + more_admit)
                remaining = (dist_utils.all_reduce_sum_list_gloo([local])[0] if world_size > 1 else local)
                report_progress()
                if remaining <= 0:
                    break
                # 非 rank0 让出事件循环, 让工具/评测任务真的跑起来 (ARM 同款论证)
                if world_size > 1 and rank != 0:
                    await asyncio.sleep(p.poll_seconds * 0.5)
                else:
                    await asyncio.sleep(0)
            if wave_coord is not None:
                coord_summary = wave_coord.summary(rank)
                if p.extra_samples or refill_mode:
                    await asyncio.sleep(0.1)   # 让最后一波的中止送达 rank0
        finally:
            if wave_coord is not None:
                wave_coord.close()
            get_group_cap_impl = None
            report_group_pass_impl = None

    t_wall0 = time.time()
    if isinstance(sampling_client, DistributedSamplingClient):
        await _run_independently()
    else:
        await _run_waves()
    t_wall = time.time() - t_wall0
    report_progress("complete", force=True)

    # ── 收尾: 若启用 meta 早停, 全局同步每组最终 round cap 并回溯裁切超跑轮次 ──
    admitted_groups = (
        int(coord_summary.get("admitted_count", initial_admitted))
        if refill_mode
        else primary_count
    )
    cancelled_groups = (
        list(coord_summary.get("cancelled_groups", []))
        if refill_mode
        else []
    )
    cancelled_set = set(cancelled_groups)
    extra_completed_groups = (
        [int(g) for g in coord_summary.get("extra_completed_groups", ())]
        if tail_extra_mode
        else []
    )
    extra_interrupted_groups = (
        [int(g) for g in coord_summary.get("extra_interrupted_groups", ())]
        if tail_extra_mode
        else []
    )
    extra_owners = (
        {int(gi): int(nid) for gi, nid in coord_summary.get("extra_owners", ())}
        if tail_extra_mode
        else {}
    )
    extra_completed_set = set(extra_completed_groups)
    extra_interrupted_set = set(extra_interrupted_groups)
    cutoff_frozen_groups = (
        [int(g) for g in coord_summary.get("cutoff_frozen_groups", ())]
        if cutoff_mode
        else []
    )
    cutoff_frozen_set = set(cutoff_frozen_groups)
    for gi in cutoff_frozen_groups:
        if gi not in cancelled_set:
            cancelled_groups.append(gi)
            cancelled_set.add(gi)
    all_frozen_set = extra_interrupted_set | cutoff_frozen_set
    final_group_caps: dict[int, int] = {}
    if p.meta_early_stop:
        for gi, cap in coord_summary.get("group_caps", ()):
            if int(gi) not in cancelled_set or int(gi) in cutoff_frozen_set:
                final_group_caps[int(gi)] = int(cap)
        local_kept_passes = []
        for t in trajs:
            if t.dropped or t.infra or (t.group in cancelled_set and t.group not in cutoff_frozen_set):
                continue
            pr = getattr(t.env, "first_pass_round", None)
            if pr is not None:
                local_kept_passes.append((t.group, int(pr)))
        if (p.shard_trajectories or carryover_mode) and world_size > 1:
            gathered_passes = dist_utils.all_gather_object(
                local_kept_passes, group=dist_utils.gloo_group()
            )
            all_kept_passes = [item for row in gathered_passes for item in row]
        else:
            all_kept_passes = local_kept_passes
        for gi, pr in all_kept_passes:
            prev = final_group_caps.get(gi)
            final_group_caps[gi] = pr if prev is None else min(prev, pr)
        for t in trajs:
            if t.dropped or t.infra or t.group in all_frozen_set:
                continue
            cap = final_group_caps.get(t.group)
            if cap is not None:
                _trim_traj_to_round(
                    t,
                    cap,
                    p.format_reward_weight,
                    p.think_cost_lambda,
                    p.think_cost_free_tokens,
                    p.think_cost_cap,
                    p.think_cost_correct_only,
                )

    # ── 收尾: 若启用 tail_extra / tail_cutoff, 提取挂起组 (Round 边界断点) 与中止组 ──
    def _task_idx_for(gi: int) -> int:
        if p.tail_extra_task_indices is not None and 0 <= gi < len(p.tail_extra_task_indices):
            return int(p.tail_extra_task_indices[gi])
        return int(gi)

    extra_suspended_groups: list[SuspendedGroup] = []
    extra_aborted_groups: list[int] = []
    extra_ready_groups: list[ReadyExtraGroup] = []
    cutoff_suspended_count = 0
    cutoff_aborted_count = 0

    freeze_targets: list[tuple[int, str]] = []
    if tail_extra_mode and extra_interrupted_groups:
        if p.tail_extra_off_policy:
            freeze_targets.extend((gi, "tail_extra_freeze") for gi in extra_interrupted_groups)
        else:
            extra_aborted_groups.extend(extra_interrupted_groups)
    if cutoff_mode and cutoff_frozen_groups:
        freeze_targets.extend((gi, "tail_cutoff_freeze") for gi in cutoff_frozen_groups)

    if freeze_targets:
        local_co_by_gi: dict[int, dict[int, TrajCarryOver]] = {}
        local_progress_gis: list[int] = []
        local_node_sib_counts: dict[int, int] = {}
        for gi, drop_reason in freeze_targets:
            co_map: dict[int, TrajCarryOver] = {}
            group_list = extra_frozen_groups.get(gi, ())
            for t in group_list:
                co = _extract_traj_carryover(
                    t,
                    p.format_reward_weight,
                    p.think_cost_lambda,
                    p.think_cost_free_tokens,
                    p.think_cost_cap,
                )
                if co is not None:
                    co_map[int(t.sibling)] = co
                t.dropped = drop_reason
                t.done = True
            local_co_by_gi[gi] = co_map
            if any(co.completed or co.rounds_completed >= 1 for co in co_map.values()):
                local_progress_gis.append(gi)
            if drop_reason == "tail_cutoff_freeze":
                local_node_sib_counts[gi] = len(slot_groups.get(gi, ()))
        if world_size > 1:
            gathered_freeze = dist_utils.all_gather_object(
                (local_progress_gis, my_node, local_node_sib_counts),
                group=dist_utils.gloo_group(),
            )
            global_progress_set = {int(g) for prog, _, _ in gathered_freeze for g in prog}
            global_node_counts: dict[int, dict[int, int]] = {}
            for _, nid, cnt_map in gathered_freeze:
                for gi_k, cnt_v in cnt_map.items():
                    if cnt_v > 0:
                        nc = global_node_counts.setdefault(int(gi_k), {})
                        nc[int(nid)] = nc.get(int(nid), 0) + int(cnt_v)
        else:
            global_progress_set = set(local_progress_gis)
            global_node_counts = {
                int(gi_k): {int(my_node): int(cnt_v)}
                for gi_k, cnt_v in local_node_sib_counts.items()
                if cnt_v > 0
            }
        for gi, drop_reason in freeze_targets:
            if gi in global_progress_set:
                if drop_reason == "tail_cutoff_freeze":
                    prev_sg = resumed_map.get(gi)
                    owner_node = prev_sg.owner_node if (prev_sg is not None and prev_sg.owner_node >= 0) else -1
                    orig_step = prev_sg.origin_step if prev_sg is not None else int(p.tail_extra_step_idx)
                    sibs = list(slot_groups.get(gi, ()))
                    nc = global_node_counts.get(gi)
                    cutoff_suspended_count += 1
                else:
                    owner_node = int(extra_owners.get(gi, 0))
                    orig_step = int(p.tail_extra_step_idx)
                    sibs = list(extra_local_siblings.get(gi, ()))
                    nc = None
                extra_suspended_groups.append(
                    SuspendedGroup(
                        task_idx=_task_idx_for(gi),
                        task_key=source.task_key(tasks[gi]),
                        owner_node=owner_node,
                        origin_step=orig_step,
                        group_cap=final_group_caps.get(gi),
                        local_trajs=local_co_by_gi.get(gi, {}),
                        local_siblings=sibs,
                        node_counts=nc,
                    )
                )
            else:
                for t in extra_frozen_groups.get(gi, ()):
                    _release_trajectory_routing(t)
                if drop_reason == "tail_cutoff_freeze":
                    cutoff_aborted_count += 1
                else:
                    extra_aborted_groups.append(gi)

    # ── 收尾: 全局汇总课程组结果 (Layer 2/3) ──
    local_outcome_rows = []
    for t in trajs:
        if t.dropped or t.infra or t.group in cancelled_set or t.group in all_frozen_set:
            continue
        fpr = getattr(t.env, "first_pass_round", None)
        if fpr is not None:
            fpr = int(fpr)
        passed_flag = bool(
            fpr is not None
            or t.episode_metrics.get("meta/passed", 0.0) >= 0.5
            or t.episode_metrics.get("resolved", 0.0) >= 0.5
            or t.reward >= 1.0
        )
        local_outcome_rows.append((
            int(t.group),
            str(t.task_key),
            float(t.shaped_reward),
            int(getattr(t.env, "rounds_completed", 1)),
            fpr,
            passed_flag,
        ))
    if (p.shard_trajectories or carryover_mode) and world_size > 1:
        gathered_rows = dist_utils.all_gather_object(local_outcome_rows, group=dist_utils.gloo_group())
        all_outcome_rows = [row for part in gathered_rows for row in part]
    else:
        all_outcome_rows = local_outcome_rows
    all_group_outcomes = compute_group_outcomes(
        all_outcome_rows,
        meta_rounds=p.meta_rounds,
        cancelled_groups=cancelled_groups,
        group_caps=final_group_caps,
        filter_zero_signal=p.curriculum_filter_zero_signal,
        filter_r0_all_pass=p.curriculum_filter_r0_all_pass,
        filter_all_fail=p.curriculum_filter_all_fail,
    )
    apply_zero_signal_filter = bool(
        train and p.meta_early_stop and p.curriculum_filter_zero_signal
    )

    # In off-policy tail_extra mode, package completed extra groups into ReadyExtraGroup
    # for the next step so this step preserves its exact primary batch size.
    buffered_extra_set: set[int] = set()
    if tail_extra_mode and p.tail_extra_off_policy and extra_completed_groups:
        buffered_extra_set = set(extra_completed_groups)
        for gi in extra_completed_groups:
            oc = all_group_outcomes.get(gi)
            if oc is None:
                continue
            r_datums, r_returns, r_units, r_correct = [], [], [], []
            r_ntrajs = 0
            r_rounds = 0
            r_trimmed = 0
            r_fmt_sum = 0.0
            for t in trajs:
                if t.group != gi:
                    continue
                if t.infra and not t.dropped:
                    t.dropped = "infra_error"
                if t.dropped:
                    continue
                r_ntrajs += 1
                r_rounds += int(getattr(t.env, "rounds_completed", 1))
                r_trimmed += int(t.trimmed_rounds)
                r_fmt_sum += float(t.format_reward)
                if train and t.transitions and (not apply_zero_signal_filter or oc.has_signal):
                    t_datums, t_returns, _, t_units, t_correct = _build_traj_training_records(t, p)
                    if t_datums:
                        t.datums = t_datums
                        r_datums.extend(t_datums)
                        r_returns.extend(t_returns)
                        r_units.extend(t_units)
                        r_correct.extend(t_correct)
                t.dropped = "tail_extra_buffered"
            extra_ready_groups.append(
                ReadyExtraGroup(
                    task_idx=_task_idx_for(gi),
                    task_key=source.task_key(tasks[gi]),
                    owner_node=int(extra_owners.get(gi, 0)),
                    origin_step=int(p.tail_extra_step_idx),
                    group_cap=final_group_caps.get(gi),
                    outcome=oc,
                    local_datums=r_datums,
                    local_returns=r_returns,
                    local_units=r_units,
                    local_correctness=r_correct,
                    local_n_trajs=r_ntrajs,
                    local_completed_rounds=r_rounds,
                    local_trimmed_rounds=r_trimmed,
                    local_format_reward_sum=r_fmt_sum,
                )
            )

    group_outcomes = {
        gi: oc for gi, oc in all_group_outcomes.items() if gi not in buffered_extra_set
    }
    zero_signal_groups = {gi for gi, oc in group_outcomes.items() if not oc.has_signal}
    global_effective_rounds = sum(oc.effective_rounds for oc in group_outcomes.values())

    # ── 收尾: 终局奖励 -> 每个 datum ──
    datums, returns, groups, units, correctness = [], [], [], [], []
    n_infra = 0
    format_reward_total = 0.0
    local_completed_rounds = 0
    local_trimmed_rounds = 0
    for t in trajs:
        if t.infra and not t.dropped:
            t.dropped = "infra_error"
            n_infra += 1
        if t.dropped:
            continue
        local_completed_rounds += int(getattr(t.env, "rounds_completed", 1))
        local_trimmed_rounds += int(t.trimmed_rounds)
        format_reward_total += t.format_reward
        if not train or not t.transitions:
            continue
        if apply_zero_signal_filter and t.group in zero_signal_groups:
            continue
        # 前缀递增的轮次合成一个 datum, 压缩断开处另起 (data_processing.trajectory_to_data);
        # 多轮 meta-harness 按轮拆分并赋各轮增量折现 return-to-go G_r。
        t_datums, t_returns, t_groups, t_units, t_correct = _build_traj_training_records(t, p)
        t.datums = t_datums
        if not t.datums:
            continue
        datums.extend(t_datums)
        returns.extend(t_returns)
        groups.extend(t_groups)
        units.extend(t_units)
        correctness.extend(t_correct)

    global_completed_rounds = (
        int(dist_utils.all_reduce_sum_list_gloo([float(local_completed_rounds)])[0])
        if world_size > 1
        else local_completed_rounds
    )
    metrics = _rollout_metrics(trajs, n_ctx_overflow, n_sample_fail, n_env_error,
                               n_extra_dropped, n_infra, t_wall, world_size)
    if n_traj_retries:
        metrics["rollout/retried_trajs"] = float(n_traj_retries)
    if p.meta_early_stop:
        metrics["rollout/meta/trimmed_rounds"] = float(local_trimmed_rounds)
        metrics["rollout/curriculum/zero_signal_groups"] = float(len(zero_signal_groups))
        metrics["rollout/curriculum/effective_rounds"] = float(global_effective_rounds)
        if final_group_caps:
            metrics["rollout/meta/group_cap_mean"] = sum(final_group_caps.values()) / len(final_group_caps)
    if refill_mode:
        metrics["rollout/meta/refill_tasks_used"] = float(max(0, admitted_groups - len(cancelled_groups)))
        metrics["rollout/meta/refill_completed_rounds"] = float(global_completed_rounds)
        metrics["rollout/meta/refill_effective_rounds"] = float(global_effective_rounds)
        metrics["rollout/meta/refill_target_rounds"] = float(p.refill_target_rounds)
        metrics["rollout/meta/refill_cancelled_groups"] = float(len(cancelled_groups))
        metrics["rollout/meta/refill_cancelled_trajs"] = float(n_refill_cancelled)
    if tail_extra_mode:
        metrics["rollout/tail_extra/dispatched_groups"] = float(coord_summary.get("extra_dispatched", 0))
        metrics["rollout/tail_extra/completed_groups"] = float(len(extra_completed_groups))
        metrics["rollout/tail_extra/ready_buffered_groups"] = float(len(extra_ready_groups))
        metrics["rollout/tail_extra/suspended_groups"] = float(len(extra_suspended_groups))
        metrics["rollout/tail_extra/aborted_groups"] = float(len(extra_aborted_groups))
    if cutoff_mode:
        metrics["rollout/tail_cutoff/fired"] = float(bool(coord_summary.get("cutoff_fired", False)))
        metrics["rollout/tail_cutoff/frozen_groups"] = float(len(cutoff_frozen_groups))
        metrics["rollout/tail_cutoff/suspended_groups"] = float(cutoff_suspended_count)
        metrics["rollout/tail_cutoff/aborted_groups"] = float(cutoff_aborted_count)
    if p.format_reward_weight:
        metrics["rollout/format_reward_mean"] = format_reward_total / max(1, metrics["rollout/n_trajs"])
    if p.think_budget:
        kept_responses = [t for t in trajs if t.dropped not in _DROPPED_EXCLUDED]
        metrics["rollout/think_forced_rate"] = sum(t.n_think_forced for t in kept_responses) / max(1, sum(len(t.resp_lens) for t in kept_responses))
    if p.think_cost_lambda:
        kept = [t for t in trajs if not t.dropped]
        metrics["rollout/think_tokens_mean"] = sum(t.think_tokens for t in kept) / max(1, len(kept))
        metrics["rollout/think_cost_mean"] = sum(t.think_cost for t in kept) / max(1, len(kept))
    return RolloutResult(
        datums, returns, groups, units, trajs, metrics, correctness,
        admitted_groups=admitted_groups,
        cancelled_groups=cancelled_groups,
        completed_rounds=global_completed_rounds,
        group_caps=final_group_caps,
        group_outcomes=group_outcomes,
        effective_completed_rounds=global_effective_rounds,
        filtered_zero_signal_groups=len(zero_signal_groups) if apply_zero_signal_filter else 0,
        extra_completed_groups=extra_completed_groups,
        extra_ready_groups=extra_ready_groups,
        extra_suspended_groups=extra_suspended_groups,
        extra_aborted_groups=extra_aborted_groups,
    )


_DROPPED_EXCLUDED = (
    "extra_sample",
    "refill_budget_reached",
    "tail_extra_freeze",
    "tail_extra_abort",
    "tail_extra_buffered",
    "tail_cutoff_freeze",
)


def _turn_neg_lp(
    logprobs: list[float] | None,
    loss_mask: list[float] | None,
) -> tuple[float, int]:
    """Sum of ``-logprob`` and sampled-token count for one turn (excludes masked/injected tokens)."""
    if not logprobs:
        return 0.0, 0
    neg_sum = 0.0
    cnt = 0
    if loss_mask is not None and len(loss_mask) == len(logprobs):
        for lp, mk in zip(logprobs, loss_mask):
            if mk != 0.0 and math.isfinite(lp):
                neg_sum -= float(lp)
                cnt += 1
    else:
        for lp in logprobs:
            if math.isfinite(lp):
                neg_sum -= float(lp)
                cnt += 1
    return neg_sum, cnt


def _rollout_metrics(trajs: list[_Traj], n_ctx, n_sfail, n_enverr, n_extra, n_infra,
                     t_wall: float, world_size: int) -> dict[str, float]:
    """本 rank 的计数 + 全局截断率/采样熵 (COLLECTIVE)。均值类在上层按轨迹数加权合并。"""
    kept = [t for t in trajs if t.dropped not in _DROPPED_EXCLUDED]
    judged = [t for t in kept if not t.infra and not t.dropped]
    n_resp = sum(len(t.resp_lens) for t in kept)
    n_trunc = sum(t.n_truncated for t in kept)
    neg_lp_sum = sum(s for t in kept for s, _ in t.turn_neg_lp)
    lp_tok = sum(n for t in kept for _, n in t.turn_neg_lp)
    tr = ([float(n_trunc), float(n_resp), float(neg_lp_sum), float(lp_tok)] if world_size <= 1 else
          dist_utils.all_reduce_sum_list_gloo([float(n_trunc), float(n_resp), float(neg_lp_sum), float(lp_tok)]))
    m: dict[str, float] = {
        "rollout/truncated_rate": tr[0] / tr[1] if tr[1] else 0.0,
        "rollout/n_trajs": float(len(judged)),
        "rollout/ctx_overflow_trajs": float(n_ctx),
        "rollout/sample_fail_trajs": float(n_sfail),
        "rollout/env_error_trajs": float(n_enverr),
        "rollout/extra_dropped_trajs": float(n_extra),
        "rollout/infra_dropped_trajs": float(n_infra),
        "rollout/invalid_trace_trajs": float(sum(t.dropped == 'invalid_trace' for t in kept)),
        "time/rollout_wall": t_wall,
    }
    if tr[3] > 0:
        # 采样端熵代理: mean(-log p_sampler(采到的 token)) (nats/token),
        # 口径同 truncated_rate, 覆盖全部 kept 生成 (不含 think_force 等 mask=0 的注入 token)。
        m["rollout/sampler_entropy"] = tr[2] / tr[3]
    if judged:
        rs = [t.reward for t in judged]
        m["rollout/reward_mean"] = sum(rs) / len(rs)
        m["rollout/correct_rate"] = sum(r >= 1 for r in rs) / len(rs)
        m["rollout/faster_eager_rate"] = sum(r >= 2 for r in rs) / len(rs)
        m["rollout/faster_compile_rate"] = sum(r >= 3 for r in rs) / len(rs)
        if any("resolved" in t.episode_metrics for t in judged):
            m["rollout/resolved_rate"] = sum(r >= 1 for r in rs) / len(rs)
        m["rollout/turns_per_traj"] = sum(len(t.resp_lens) for t in judged) / len(judged)
        lens = sorted(x for t in judged for x in t.resp_lens)
        if lens:
            m["rollout/response_len_mean"] = sum(lens) / len(lens)
            m["rollout/response_len_p95"] = float(lens[min(len(lens) - 1, int(0.95 * len(lens)))])
        pl = [x for t in judged for x in t.prompt_lens]
        if pl:
            m["rollout/prompt_len_max"] = float(max(pl))
        n_app = sum(t.n_appended for t in judged)
        n_rer = sum(t.n_rerendered for t in judged)
        if n_app + n_rer:
            m["rollout/append_rate"] = n_app / (n_app + n_rer)
        with_d = [t for t in judged if t.datums]
        if with_d:
            m["rollout/datums_per_traj"] = sum(len(t.datums) for t in with_d) / len(with_d)
            m["rollout/datum_len_max"] = float(max(d.model_input.length for t in with_d
                                                   for d in t.datums))
        tm = [x for t in judged for x in t.turn_metrics]
        if tm:
            for k in ("n_tool_calls", "n_invalid_calls", "format_ok"):
                vals = [float(x[k]) for x in tm if k in x]
                if vals:
                    m[f"rollout/{k}_per_turn"] = sum(vals) / len(vals)
        hc = [t.episode_metrics.get("episode/heavy_calls") for t in judged]
        hc = [x for x in hc if x is not None]
        if hc:
            m["rollout/eval_calls_per_traj"] = sum(hc) / len(hc)
        meta_keys = sorted({k for t in judged for k in t.episode_metrics if k.startswith("meta/")})
        for mk in meta_keys:
            vals = [float(t.episode_metrics[mk]) for t in judged
                    if isinstance(t.episode_metrics.get(mk), (int, float))]
            if vals:
                m[f"rollout/{mk}"] = sum(vals) / len(vals)
    return m


class TurnLogger:
    """每条轨迹一行 jsonl.gz (rank 本地): 终局奖励 + 每轮回复原文与工具结果。"""

    def __init__(self, log_path: str, rank: int, enabled: bool):
        self.enabled = enabled
        self.path = os.path.join(log_path, "trajectories", f"rank{rank}.jsonl.gz")

    def write(self, batch: int, trajs: list[_Traj], tag: str = "train", identity: dict | None = None) -> None:
        if not self.enabled:
            return
        with warn_on_write_error(self.path):
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with gzip.open(self.path, "at") as f:
                for t in trajs:
                    s = t.env.summary() if hasattr(t.env, "summary") else {}
                    f.write(json.dumps({
                        "identity": identity or {},
                        "batch": batch, "tag": tag, "task": t.task_key, "tid": t.tid,
                        "reward": t.reward, "shaped_reward": t.shaped_reward, "dropped": t.dropped, "turns": t.turn_log,
                        "summary": {k: v for k, v in s.items() if k != "final_files"},
                    }, ensure_ascii=False, default=str) + "\n")


class BestSolutions:
    """每道题见过的最好解 (rank 本地 jsonl, 追加写; 只记比之前更好的)。"""

    def __init__(self, log_path: str, rank: int, enabled: bool):
        self.enabled = enabled
        self.path = os.path.join(log_path, "best_solutions", f"rank{rank}.jsonl")
        self.best: dict[str, float] = {}

    def update(self, batch: int, trajs: list[_Traj], tag: str = "train", identity: dict | None = None) -> None:
        if not self.enabled:
            return
        rows = []
        for t in trajs:
            if t.dropped or t.reward < 1 or not hasattr(t.env, "summary"):
                continue
            s = t.env.summary()
            score = (t.reward, float(s.get("speedup_vs_compile") or 0.0))
            best_key = (tag, json.dumps(identity or {}, sort_keys=True), t.task_key)
            prev = self.best.get(best_key)
            if prev is not None and tuple(prev) >= score:
                continue
            self.best[best_key] = score
            rows.append({"identity": identity or {}, "batch": batch, "tag": tag, "task": t.task_key, "reward": t.reward,
                         "speedup_vs_eager": s.get("speedup_vs_eager"),
                         "speedup_vs_compile": s.get("speedup_vs_compile"),
                         "files": s.get("best_files") or s.get("final_files")})
            if "model_patch" in s:
                rows[-1].update(instance_id=t.task_key, model_name_or_path="arl", model_patch=s["model_patch"])
        if rows:
            with warn_on_write_error(self.path):
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                with open(self.path, "a") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
