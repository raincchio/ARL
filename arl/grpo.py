"""Agentic GRPO —— ARM 4c (Qwen3.8-27B) 的 GRPO 训练路径, 对话流程换成多轮工具调用.

和 ARM ``rlhf/ppo/ppo_loop.py`` 的对应 (2026-11-16 工作区，HEAD 021af58，含未提交训练改动):

  保留 (逐项同口径)   Dr-GRPO: 组内只减均值不除 std, 白化只中心化 (whiten_std=False);
                     adv_unit=trajectory (组键 = 题, 一条轨迹一个 arm); 常数分母
                     const_len = 本批生成上限; PPO-clip [1-0.2, 1+0.28]; num_substeps=2;
                     固定每轮生成上限; 非有限守卫 + 熔断;
                     空批熔断; wave 异步 rollout + extra_samples; NCCL 权重同步;
                     ZeRO-3 + optimizer offload; 跨 rank 加权合并指标; 后台存 checkpoint。
  换掉               Kevin refine 的 multi_turn 环境 (每轮整段重写 prompt, 不回放思考) ->
                     ``arl.agent.protocol`` 的消息层环境 (CudaEnv 等), harness 式历史:
                     思考原样回放、token 只追加, 一条轨迹一个 datum;
                     每轮奖励 + gamma 折扣 -> 轨迹终局奖励 (里程碑);
                     require_full_turns (agent 会提前交卷) -> 去掉; drop_truncated ->
                     truncated_turn (缺省 mask: 截断轮不进 loss, 轨迹继续)。
  可选算法           TailRL、正确性优势屏蔽、thinking cost；前 5 次 policy 更新半学习率；
                     优化器 checkpoint / 恢复、打包后的跨 rank token 负载重排；sampling replay、
                     MoE router replay、固定 RMSNorm 和训练/采样共卡。
  未接入             RM / π_ref KL / value head / tower critic / 长度奖励 /
                     轮间同步 rollout / curriculum (按 level)。
"""

from __future__ import annotations

import asyncio
from collections import deque
import logging
import inspect
import math
import os
import random
import time
from typing import Any

import chz
import numpy as np
import torch

from arl.agent.rollout import BestSolutions, RolloutParams, RolloutResult, TurnLogger
from arl.algorithms.curriculum import CurriculumConfig, TaskCurriculumScheduler
from arl.algorithms.loop import _make_dummy_datum, get_updated_sampling_client, train_step
from arl.algorithms.ppo_data import finalize_ppo_data
from arl.algorithms.tail_extra import (
    ReadyExtraGroup,
    SuspendedGroup,
    rebalance_datums_across_ranks,
)
from arl.algorithms.thinking_cost import validate_thinking_cost
from arl.env import setup_environment
from arl.envs import get_env_spec, make_task_source_from_config
from arl.experiments.pass_metrics import TaskPassCounts, pass_at_1_std
from arl.harnesses import (
    get_harness,
    normalize_meta_harness,
    resolve_meta_harness,
    resolve_pair,
    run_with_meta_harness,
)
from arl.models import sequence_parallel
from arl.models import tinker_compat as tinker
from arl.models.service import sampling_window
from arl.models.types import LossFnType
from arl.utils import checkpoint_utils, ml_log
from arl.utils import distributed as dist_utils

logger = logging.getLogger(__name__)


@chz.chz
class GRPOConfig:
    # ── 模型 / 输出 ──
    model_name: str
    log_path: str
    load_checkpoint_path: str | None = None   # 权重热启动；resume_optimizer=True 时恢复优化器
    resume_optimizer: bool = False
    start_batch: int = 0                       # 续跑: 跳过前 N 批 (数据顺序由 seed 决定, 可复现)
    wandb_project: str | None = "ARL"
    wandb_name: str | None = None

    # ── 环境 ──
    env: str = "coding.cuda"                 # category-qualified environment name; cuda/swe aliases accepted
    harness: str = ""                     # empty = the selected environment default
    meta_harness: str = ""                # empty/none = direct harness; e.g. reflective
    environments: list[dict] | None = None   # weighted, per-batch environment mixture
    mixture_steps_per_epoch: int = 0         # 0 = ceil(total train tasks / batch_size)
    eval_harness: str = ""                   # empty = same harness as training
    eval_meta_harness: str = "none"          # none/empty = plain inner harness in eval; e.g. reflective to enable
    train_set: str = "ops6k"
    test_set: str = ""
    test_fraction: float = 0.02
    task_limit: int = 0
    test_limit: int = 0
    env_max_turns: int | None = None       # None = environment/harness default
    env_enable_analyze: bool = False
    env_reward_mode: str = "best"              # best (论文, best-of-trajectory) | final (交卷判分)
    eval_endpoint: str = ""
    eval_max_concurrency: int = 0
    eval_task_concurrency: int | None = None
    # SWE-bench worker (local Docker or SSH host with the official harness).
    swe_dataset_split: str = "test"
    swe_endpoint: str = ""
    swe_token_file: str = ""
    swe_ssh_host: str = ""
    swe_ssh_port: int = 22
    swe_python: str = "python3"
    swe_worker_script: str = "/root/workspace/SweContainerService/swe_service/worker.py"
    swe_work_dir: str = "/tmp/arl-swe-runs"
    swe_proxy: str = ""
    swe_memory: str = "4g"
    swe_cpus: float = 2.0
    swe_command_timeout: int = 180
    swe_eval_timeout: int = 1800

    # Meta-harness & auto-curriculum options (used when meta_harness=reflective).
    meta_rounds: int = 4
    meta_reward_gamma: float = 0.8
    meta_max_summary_chars: int = 1200
    meta_max_feedback_chars: int = 4000
    meta_summary_reserve_tokens: int = 2048
    meta_early_stop_on_pass: bool = True
    meta_refill_on_early_stop: bool = True
    meta_max_refills: int = 1
    meta_filter_zero_signal: bool = True
    meta_filter_r0_all_pass: bool = True
    meta_filter_all_fail: bool = True

    # Multi-node tail-wait extra sampling + optional off-policy round-boundary carry-over (default OFF).
    tail_extra_rollout: bool = False
    tail_extra_off_policy: bool = True
    tail_extra_max_groups_per_node: int = 1
    tail_extra_max_staleness: int = 1
    # Primary straggler cutoff + round-boundary carry-over (default OFF).
    tail_cutoff_min_completed_ratio: float = 0.0  # 0 = off; (0, 1) e.g. 0.9 cuts off last 10% stragglers
    tail_cutoff_grace_sec: float = 0.0            # optional grace seconds after hitting ratio before freezing
    tail_cutoff_max_wall_sec: float = 0.0         # 0 = off; hard rollout wall-clock cap in seconds

    # IFEval official checker, isolated from the model runtime.
    ifeval_reward_mode: str = "strict"       # strict all-pass 0/1 | fraction of strict checks
    ifeval_split_seed: int = 0
    ifeval_python: str = ""
    ifeval_upstream: str = ""
    ifeval_timeout: float = 60

    # MultiCodeIF: official constraint checks + official repair prompt, local tokens.
    multicodeif_upstream: str = ""
    multicodeif_dependencies: str = ""
    multicodeif_suite: str = "single_level"
    multicodeif_constraints: list[str] | None = None
    multicodeif_languages: list[str] | None = None
    multicodeif_split_seed: int = 0
    multicodeif_max_rounds: int = 3
    multicodeif_reward_mode: str = "strict"
    multicodeif_timeout: float = 600
    multicodeif_judge_base_url: str = ""
    multicodeif_judge_model: str = ""
    multicodeif_judge_api_key_env: str = "MULTICODEIF_JUDGE_API_KEY"

    # ProgramBench cleanroom workspaces and official evaluator.
    programbench_ssh_host: str = ""
    programbench_ssh_port: int = 22
    programbench_python: str = ""
    programbench_work_dir: str = "/tmp/arl-programbench-runs"
    programbench_blob_dir: str = ""
    programbench_memory: str = "60g"
    programbench_cpus: float = 20
    programbench_task_ids: str = ""
    programbench_split_seed: int = 0
    programbench_command_timeout: int = 180
    programbench_eval_timeout: int = 3600
    programbench_eval_cpus: int = 4
    programbench_branch_workers: int = 1
    programbench_reward_mode: str = "fraction"

    # ── 渲染 ──
    enable_thinking: bool = True
    reasoning_effort: str = ""                 # 空 = 模板缺省 (CudaAgent RFT 口径); ARM 4c 是 medium

    # ── 批形状 ──
    batch_size: int = 8                        # 每批题数；题内轨迹展开后按 rank 分配
    group_size: int = 8
    num_epochs: int = 1
    shuffle_seed: int = 0
    extra_samples: int = 0                     # 组内超额采样 (ARM 4c = 2)

    # ── 采样 ──
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = -1
    max_tokens: int = 16384                    # 每轮生成上限 (含 <think>)
    prompt_budget_tokens: int = 32768          # 每轮 prompt 上限 (= 累积上下文; 超了环境逐级压缩历史)
    enable_prefix_caching: bool | None = None # unset follows vLLM/model default
    mamba_cache_mode: str = 'none'             # align for Qwen hybrid prefix caching
    sampling_prefill_tokens: int = 0           # per-engine runtime scheduling cap; 0 = vLLM default
    sampling_prefill_batch_tokens: int = 0     # compile/profile cap, independent of runtime scheduling
    sampling_max_model_len: int = 0            # 0 = prompt_budget + 峰值生成上限
    truncated_turn: str = "mask"               # mask | train | drop_traj
    poll_seconds: float = 10.0
    think_budget: int = 0
    think_force_text: str = (
        "\n\nConsidering the limited time by the user, I have to give the solution "
        "based on the thinking directly now.\n</think>\n\n"
    )
    think_cost_free_tokens: int = 0           # 整条轨迹 (单次任务) 免计费的 sampled thinking tokens 总数
    think_cost_cap: float = 0.0               # 单条轨迹思考代价/奖励的绝对值上限 (0 = 不封顶)
    think_cost_correct_only: bool = False     # 仅对做对的轨迹应用 think_cost (失败轨迹置 0)
    sampling_replay: bool = False
    router_replay: bool = False
    think_cost_lambda: float = 0.0            # 整条轨迹超出 free_tokens 后，每 8192 个 thinking token 的代价
    format_reward_weight: float = 0.0         # 轨迹内各轮 format_ok 均值的奖励权重

    # ── 优化 (ARM 4_train_grpo.conf 的值) ──
    learning_rate: float = 1e-6
    warmup_steps: int = 5                     # 按实际 policy 更新次数计，跳过的步不消耗
    warmup_lr_scale: float = 0.5
    grad_clip: float = 0.05
    num_substeps: int = 2
    clip_low: float = 0.2
    clip_high: float = 0.28
    loss_fn: LossFnType = "ppo"
    loss_fn_config: dict[str, Any] | None = None
    group_adv_std: bool = False                # Dr-GRPO: 不除 std
    group_adv_std_floor: float = 0.0
    whiten_advantages: bool = True
    whiten_std: bool = False
    length_weighted_baseline: bool = False     # ARM 4c 实际生效值 (base conf 显式 False)
    adv_estimator: str = "grpo"                # grpo | tailrl
    mask_positive_incorrect: bool = False
    mask_negative_correct: bool = False
    nonfinite_max_consecutive: int = 3

    # ── 评估 / 存档 ──
    eval_every: int = 5
    eval_at_start: bool = True
    eval_num_samples: int = 1
    eval_temperature: float = 1.0
    eval_top_p: float = 0.95
    eval_top_k: int = -1
    save_every: int = 5
    keep_best_checkpoints: int = 0            # >0 时保留 heldout 评估最优 N 份 + 当前最新 ckpt
    save_optimizer: bool = False              # 开启后只保留最新一份优化器状态
    save_trajectories: bool = True
    save_best_solutions: bool = True


def _shuffled_task_order(n_tasks: int, num_epochs: int, shuffle_seed: int) -> list[int]:
    order: list[int] = []
    for ep in range(num_epochs):
        idx = list(range(n_tasks))
        random.Random(shuffle_seed + ep).shuffle(idx)
        order.extend(idx)
    return order


def _consume_refill_queue(
    queue: deque[int],
    admitted_groups: int,
    cancelled_groups: list[int] | set[int],
) -> tuple[int, int]:
    """Consume completed groups from ``queue`` and re-queue cancelled groups at the front.

    Returns ``(consumed_count, requeued_count)``. Preserves original task order so
    cancelled tasks run at the very start of the next batch without losing epoch coverage.
    """
    admitted = min(max(0, int(admitted_groups)), len(queue))
    if admitted == 0:
        return 0, 0
    cancelled = set(int(g) for g in cancelled_groups)
    admitted_items = [queue.popleft() for _ in range(admitted)]
    requeued = [admitted_items[gi] for gi in range(admitted) if gi in cancelled]
    for item in reversed(requeued):
        queue.appendleft(item)
    return admitted - len(requeued), len(requeued)


def _should_rebalance_datums_across_ranks(cfg_carryover: bool, world_size: int) -> bool:
    """Whether to LPT-rebalance datums across all ranks before substep slicing.

    Always enabled for carry-over / tail-extra / cutoff batches (where groups can
    land unevenly across nodes), and also enabled by default for multi-SP-group
    runs (``sp_size > 1`` and ``world_size > sp_size``, unless
    ``KERNEL_RL_REBALANCE=0``) since ``loop._rebalance_enabled()`` skips SP.
    """
    if world_size <= 1:
        return False
    if cfg_carryover:
        return True
    if os.environ.get("KERNEL_RL_REBALANCE", "1") == "0":
        return False
    from arl.models import sequence_parallel

    sp_size = sequence_parallel.configured_size()
    if sp_size <= 1:
        return False
    return world_size > sp_size or sequence_parallel.dynamic_enabled()


def _prepare_tail_extra_step(
    ready_buf: deque[ReadyExtraGroup],
    suspended_buf: deque[SuspendedGroup],
    *,
    batch_size: int,
    step_idx: int,
    max_staleness: int,
) -> tuple[list[ReadyExtraGroup], list[SuspendedGroup], int]:
    """Expire stale off-policy items and select ready/suspended groups for ``step_idx``.

    Prioritizes ready groups whose staleness is at the limit first, then reserves
    slots for suspended groups so in-progress carry-overs always finish within
    ``max_staleness``, and fills remaining slots with older ready groups (FIFO).
    """
    stale_dropped = 0
    fresh_ready: deque[ReadyExtraGroup] = deque()
    while ready_buf:
        item = ready_buf.popleft()
        if step_idx - item.origin_step > max_staleness:
            stale_dropped += 1
        else:
            fresh_ready.append(item)
    ready_buf.extend(fresh_ready)

    fresh_susp: deque[SuspendedGroup] = deque()
    while suspended_buf:
        item = suspended_buf.popleft()
        if step_idx - item.origin_step > max_staleness:
            stale_dropped += 1
        else:
            fresh_susp.append(item)
    suspended_buf.extend(fresh_susp)

    step_ready: list[ReadyExtraGroup] = []
    step_suspended: list[SuspendedGroup] = []

    # 1) Consume any ready groups that are at their final allowed staleness step.
    remaining_ready: deque[ReadyExtraGroup] = deque()
    while ready_buf:
        item = ready_buf.popleft()
        if len(step_ready) < batch_size and (step_idx - item.origin_step) >= max_staleness:
            step_ready.append(item)
        else:
            remaining_ready.append(item)
    ready_buf.extend(remaining_ready)

    # 2) Consume suspended groups next so partial multi-round work finishes promptly.
    while suspended_buf and (len(step_ready) + len(step_suspended)) < batch_size:
        step_suspended.append(suspended_buf.popleft())

    # 3) Fill remaining slots with FIFO ready groups.
    while ready_buf and (len(step_ready) + len(step_suspended)) < batch_size:
        step_ready.append(ready_buf.popleft())

    return step_ready, step_suspended, stale_dropped


def _merge_ready_groups_into_result(
    res: RolloutResult,
    ready_groups: list[ReadyExtraGroup],
) -> int:
    """Append buffered off-policy ``ReadyExtraGroup`` datums into ``res`` in-place.

    Returns the number of local datums added from ``ready_groups``.
    """
    added = 0
    for idx, rg in enumerate(ready_groups):
        if not rg.local_datums:
            continue
        res.datums.extend(rg.local_datums)
        res.returns.extend(rg.local_returns)
        for u in rg.local_units:
            r_idx = int(u[1]) if (isinstance(u, tuple) and len(u) >= 2) else 0
            gkey = ("tail_ready", idx, rg.task_idx) if r_idx == 0 else ("tail_ready", idx, rg.task_idx, r_idx)
            res.groups.append(gkey)
            res.units.append(("tail_ready", idx, u))
        res.correctness.extend(rg.local_correctness)
        added += len(rg.local_datums)
    return added


def _batches(n_tasks: int, cfg: GRPOConfig) -> list[list[int]]:
    order = _shuffled_task_order(n_tasks, cfg.num_epochs, cfg.shuffle_seed)
    return [order[i:i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size)]


def _validate(cfg: GRPOConfig, world_size: int) -> None:
    if getattr(cfg, 'environments', None) is not None:
        from arl.envs.mixture import expand_config
        if cfg.mixture_steps_per_epoch < 0 or cfg.num_epochs < 1:
            raise ValueError('invalid mixture_steps_per_epoch/num_epochs')
        for member in expand_config(cfg):
            _validate(member.cfg, world_size)
        return
    get_env_spec(cfg.env)
    if cfg.env_max_turns is not None and cfg.env_max_turns < 1:
        raise ValueError('env_max_turns must be positive or None (environment default)')
    train_pair = resolve_pair(cfg.env, cfg.harness, operation='train', model_backend='local')
    eval_pair = resolve_pair(cfg.env, cfg.eval_harness or cfg.harness, operation='evaluate', model_backend='local')
    resolve_meta_harness(_effective_meta_harness(cfg, evaluate=False), train_pair)
    resolve_meta_harness(_effective_meta_harness(cfg, evaluate=True), eval_pair)
    from arl.harnesses.meta_reflective import MetaHarnessConfig
    MetaHarnessConfig.from_dict(_meta_config(cfg))
    _curriculum_config(cfg)
    validate_thinking_cost(cfg)
    from arl.algorithms.training_options import validate_training_options
    validate_training_options(cfg)
    if get_env_spec(cfg.env).name == 'instruction_following.multicodeif':
        from arl.envs.instruction_following.multicodeif import make_source_from_config
        # Configuration validation only; no dataset/evaluator/model is loaded.
        make_source_from_config(cfg)
    if get_env_spec(cfg.env).name == 'instruction_following.ifeval':
        if cfg.ifeval_reward_mode not in ('strict', 'fraction'):
            raise ValueError('ifeval_reward_mode must be strict or fraction')
        if not 0 <= cfg.test_fraction < 1 or cfg.ifeval_timeout <= 0:
            raise ValueError('invalid IFEval test_fraction/timeout')
    if get_env_spec(cfg.env).name == 'coding.programbench':
        if cfg.programbench_reward_mode not in ('strict', 'fraction'):
            raise ValueError('programbench_reward_mode must be strict or fraction')
        if not 0 <= cfg.test_fraction < 1 or min(cfg.programbench_eval_timeout, cfg.programbench_command_timeout, cfg.programbench_eval_cpus, cfg.programbench_branch_workers) <= 0:
            raise ValueError('invalid ProgramBench split/timeouts/resources')
    if cfg.num_substeps < 1:
        raise ValueError("num_substeps must be >= 1")
    if cfg.warmup_steps < 0 or not 0 < cfg.warmup_lr_scale <= 1:
        raise ValueError("warmup_steps must be >= 0; warmup_lr_scale must be in (0, 1]")
    if cfg.adv_estimator not in ("grpo", "tailrl"):
        raise ValueError("adv_estimator must be grpo or tailrl")
    if cfg.resume_optimizer and not cfg.load_checkpoint_path:
        raise ValueError("resume_optimizer requires load_checkpoint_path")
    if cfg.resume_optimizer and not os.path.isdir(os.path.join(cfg.load_checkpoint_path, "ds_state")):
        raise ValueError("resume_optimizer requires a checkpoint containing ds_state")
    if cfg.group_size < 2:
        raise SystemExit("group_size < 2: 组内基线需要至少 2 条兄弟轨迹, 否则 advantage 恒 0")
    if cfg.extra_samples < 0:
        raise ValueError("extra_samples must be nonnegative")
    if cfg.tail_extra_max_groups_per_node < 1:
        raise ValueError("tail_extra_max_groups_per_node must be >= 1")
    if cfg.tail_extra_max_staleness < 1:
        raise ValueError("tail_extra_max_staleness must be >= 1")
    if not (0.0 <= cfg.tail_cutoff_min_completed_ratio < 1.0):
        raise ValueError("tail_cutoff_min_completed_ratio must be in [0.0, 1.0)")
    if cfg.tail_cutoff_grace_sec < 0.0 or not math.isfinite(cfg.tail_cutoff_grace_sec):
        raise ValueError("tail_cutoff_grace_sec must be finite and >= 0")
    if cfg.tail_cutoff_max_wall_sec < 0.0 or not math.isfinite(cfg.tail_cutoff_max_wall_sec):
        raise ValueError("tail_cutoff_max_wall_sec must be finite and >= 0")
    n_trajectories = cfg.batch_size * (cfg.group_size + cfg.extra_samples)
    if n_trajectories < world_size:
        if not sequence_parallel.enabled() and (int(os.environ.get('KERNEL_RL_PACK_TOKENS','0')) <= 0
                                                or os.environ.get('KERNEL_RL_REBALANCE','1') == '0'):
            raise SystemExit(f'{n_trajectories} trajectories < {world_size} ranks requires PACK_TOKENS>0 and REBALANCE=1')
    elif n_trajectories % world_size:
        logger.warning(f"{n_trajectories} 条轨迹不整除 {world_size} ranks: 各 rank 轨迹数相差 1")
    if cfg.truncated_turn not in ("mask", "train", "drop_traj"):
        raise SystemExit(f"truncated_turn={cfg.truncated_turn!r}: mask | train | drop_traj")
    if cfg.loss_fn != "ppo":
        raise SystemExit(f"loss_fn={cfg.loss_fn!r}: 训练客户端只实现了 ppo")


def _make_source(cfg):
    return make_task_source_from_config(cfg)


def _effective_meta_harness(cfg: GRPOConfig, *, evaluate: bool = False) -> str:
    if evaluate:
        return normalize_meta_harness(cfg.eval_meta_harness)
    return normalize_meta_harness(cfg.meta_harness)


def _curriculum_config(cfg: GRPOConfig) -> CurriculumConfig:
    return CurriculumConfig(
        enabled=bool(_effective_meta_harness(cfg, evaluate=False) and cfg.meta_early_stop_on_pass),
        refill_enabled=bool(cfg.meta_refill_on_early_stop and cfg.meta_max_refills > 0),
        meta_rounds=cfg.meta_rounds,
        max_refills_per_slot=cfg.meta_max_refills,
        filter_zero_signal=cfg.meta_filter_zero_signal,
        filter_r0_all_pass=cfg.meta_filter_r0_all_pass,
        filter_all_fail=cfg.meta_filter_all_fail,
    )


def _member_uses_curriculum(cfg: GRPOConfig) -> bool:
    return _curriculum_config(cfg).enabled


def _member_uses_meta_refill(cfg: GRPOConfig) -> bool:
    ccfg = _curriculum_config(cfg)
    return bool(ccfg.enabled and ccfg.refill_enabled and ccfg.meta_rounds > 1)


def _meta_config(cfg: GRPOConfig) -> dict[str, Any]:
    return {
        "num_rounds": cfg.meta_rounds,
        "reward_gamma": cfg.meta_reward_gamma,
        "max_summary_chars": cfg.meta_max_summary_chars,
        "max_feedback_chars": cfg.meta_max_feedback_chars,
        "summary_reserve_tokens": cfg.meta_summary_reserve_tokens,
        "early_stop_on_pass": cfg.meta_early_stop_on_pass,
        "refill_on_early_stop": cfg.meta_refill_on_early_stop,
    }


def _run_identity(cfg, *, evaluate=False):
    if cfg.environments is not None:
        from arl.envs.mixture import normalize_members
        return {'env': 'mixture', 'model': cfg.model_name,
                'environments': list(normalize_members(cfg.environments, harness=cfg.harness)),
                'shuffle_seed': cfg.shuffle_seed, 'num_epochs': cfg.num_epochs,
                'batch_size': cfg.batch_size, 'mixture_steps_per_epoch': cfg.mixture_steps_per_epoch}
    pair = resolve_pair(cfg.env, (cfg.eval_harness or cfg.harness) if evaluate else cfg.harness,
                        operation='evaluate' if evaluate else 'train', model_backend='local')
    identity = {'env': pair.env, 'harness': pair.harness, 'model': cfg.model_name}
    meta = resolve_meta_harness(_effective_meta_harness(cfg, evaluate=evaluate), pair, check_inner_support=False)
    if meta is not None:
        identity['meta_harness'] = meta.name
    return identity


async def _run_eval(source, sampling_client, renderer, cfg: GRPOConfig, gen_cap: int,
                    rank: int, world_size: int, batch_idx: int,
                    best: BestSolutions, tlog: TurnLogger, environment_id=None) -> dict[str, float]:
    """held-out 评估 (COLLECTIVE): 测试题按 rank 摊开, 每题 eval_num_samples 条, 不训练。"""
    tasks = dist_utils.shard_list(list(source.test_tasks()), rank, world_size)
    from arl.algorithms.training_options import thinking_sampling_options
    from arl.experiments.runner import eval_traj_retries
    p = RolloutParams(**thinking_sampling_options(cfg, renderer.tokenizer), gen_cap=gen_cap, prompt_budget=cfg.prompt_budget_tokens,
                      temperature=cfg.eval_temperature, top_p=cfg.eval_top_p, top_k=cfg.eval_top_k,
                      group_size=cfg.eval_num_samples, poll_seconds=cfg.poll_seconds,
                      traj_retries=eval_traj_retries(),
                      format_reward_weight=cfg.format_reward_weight, think_cost_lambda=cfg.think_cost_lambda,
                      think_cost_free_tokens=cfg.think_cost_free_tokens,
                      think_cost_cap=cfg.think_cost_cap,
                      think_cost_correct_only=cfg.think_cost_correct_only,
                      meta_config=_meta_config(cfg),
                      progress_path=os.path.join(cfg.log_path, f'rollout_progress.rank{rank}.json'))
    t0 = time.time()
    selected = get_harness(cfg.eval_harness or cfg.harness)
    eval_renderer = selected.make_renderer(renderer.tokenizer, enable_thinking=cfg.enable_thinking,
                                          reasoning_effort=cfg.reasoning_effort or None)
    res = await run_with_meta_harness(
        selected, meta_harness=_effective_meta_harness(cfg, evaluate=True),
        tasks=tasks, source=source, sampling_client=sampling_client,
        renderer=eval_renderer, params=p, operation='evaluate', env_name=get_env_spec(cfg.env).name,
        uid_prefix=f"eval{environment_id or ''}-{batch_idx}-", log_turns=tlog.enabled)
    identity = _run_identity(cfg, evaluate=True)
    if environment_id is not None:
        identity['environment_id'] = environment_id
    best.update(batch_idx, res.trajs, tag="eval", identity=identity)
    tlog.write(batch_idx, res.trajs, tag="eval", identity=identity)
    n = c1 = c2 = c3 = rsum = 0.0
    passes = TaskPassCounts(cfg.eval_num_samples)
    log_se = log_sc = n_se = n_sc = 0.0
    for t in res.trajs:
        if t.dropped:
            continue
        n += 1
        rsum += t.shaped_reward
        c1 += t.reward >= 1
        passes.record(t.task_key, t.reward, t.tid)
        c2 += t.reward >= 2
        c3 += t.reward >= 3
        s = t.env.summary() if hasattr(t.env, "summary") else {}
        if t.reward >= 1:
            for key, acc in (("speedup_vs_eager", 0), ("speedup_vs_compile", 1)):
                v = s.get(key)
                if v and v > 0:
                    if acc == 0:
                        log_se += math.log(v); n_se += 1
                    else:
                        log_sc += math.log(v); n_sc += 1
    # Each task and all its samples belong to one rank.
    vals = [n, rsum, c1, c2, c3, log_se, n_se, log_sc, n_sc, passes.sum_pass_rates(), len(passes.scored)]
    vals.extend(passes.round_passed)
    vals.extend(passes.round_scored)
    if world_size > 1:
        vals = dist_utils.all_reduce_sum_list_gloo([float(v) for v in vals])
    n, rsum, c1, c2, c3, log_se, n_se, log_sc, n_sc, pass_rate_sum, scored_tasks, *round_counts = vals
    out = {"eval/n": n, "time/eval": time.time() - t0,
           "eval/truncated_rate": res.metrics.get("rollout/truncated_rate", 0.0)}
    if n:
        out.update({"eval/reward_mean": rsum / n, "eval/pass_rate": c1 / n,
                    "eval/mean_pass_at_1": pass_rate_sum / scored_tasks,
                    "eval/pass_at_1_std": pass_at_1_std(round_counts[:cfg.eval_num_samples],
                                                        round_counts[cfg.eval_num_samples:]),
                    "eval/faster_eager_rate": c2 / n, "eval/faster_compile_rate": c3 / n})
        if get_env_spec(cfg.env).name != 'coding.cuda':
            out.pop("eval/faster_eager_rate", None)
            out.pop("eval/faster_compile_rate", None)
            if get_env_spec(cfg.env).name in ("coding.swe", "coding.programbench"):
                out["eval/resolved_rate"] = c1 / n
    if n_se:
        out["eval/geomean_speedup_eager"] = math.exp(log_se / n_se)
    if n_sc:
        out["eval/geomean_speedup_compile"] = math.exp(log_sc / n_sc)
    return out


async def run_grpo(cfg: GRPOConfig) -> None:
    from arl.envs.mixture import expand_config, SourcePool
    _validate(cfg, int(os.environ.get('WORLD_SIZE', '1')))
    pool = SourcePool(expand_config(cfg))
    try:
        await _run_grpo(cfg, pool)
    finally:
        await pool.close()
        if getattr(pool, 'training_client', None) is not None:
            try:
                pool.training_client.shutdown()
            except Exception as e:
                logger.warning('training client cleanup failed: %s', e)


async def _run_grpo(cfg: GRPOConfig, pool) -> None:
    # Reject unsupported pairs before touching model/GPU/network state.
    _validate(cfg, int(os.environ.get('WORLD_SIZE', '1')))
    setup_environment()
    from arl.algorithms.training_options import configure_training_runtime, training_loss_config, training_phase, thinking_sampling_options
    configure_training_runtime(cfg)
    rank, world_size, local_rank = dist_utils.dist_info()
    is_main = rank == 0
    if world_size > 1:
        import random
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
    _validate(cfg, world_size)
    if is_main:
        from arl.experiments.artifacts import write_identity
        path = os.path.join(cfg.log_path, 'run_identity.json')
        with ml_log.warn_on_write_error(path):
            write_identity(path, _run_identity(cfg))
    ml_logger = ml_log.setup_logging(log_dir=cfg.log_path, wandb_project=cfg.wandb_project,
                                     config=chz.asdict(cfg), wandb_name=cfg.wandb_name) if is_main else None

    from arl.envs.mixture import batch_schedule
    base_cfg = cfg
    members = pool.members
    await pool.initialize()
    if is_main:
        for member, member_source in zip(members, pool.sources):
            if hasattr(member_source, 'check'):
                health = member_source.check()
                if inspect.isawaitable(health):
                    health = await health
                logger.info('[env:%s] eval service: %s', member.id, health)

    peak = max(m.cfg.max_tokens for m in members)
    requested_window = max(m.cfg.prompt_budget_tokens + m.cfg.max_tokens for m in members)
    win = sampling_window(cfg.model_name, peak, cfg.sampling_max_model_len or requested_window)
    for member in members:
        if win < member.cfg.prompt_budget_tokens + member.cfg.max_tokens:
            logger.warning('sampling window %s is below %s prompt+generation budget', win, member.id)
    task_sets = [source.train_tasks() for source in pool.sources]
    use_curriculum = any(_member_uses_curriculum(m.cfg) for m in members)
    schedulers: list[TaskCurriculumScheduler] = []
    chooser = random.Random(base_cfg.shuffle_seed)
    total_epoch_tasks = 0
    if use_curriculum:
        for mi, (member, ts) in enumerate(zip(members, task_sets)):
            sched = TaskCurriculumScheduler(
                len(ts),
                num_epochs=base_cfg.num_epochs,
                seed=base_cfg.shuffle_seed + mi * 9973,
                cfg=_curriculum_config(member.cfg),
            )
            schedulers.append(sched)
        total_epoch_tasks = sum(s.total_budget for s in schedulers)
        if base_cfg.start_batch > 0:
            skip = base_cfg.start_batch * base_cfg.batch_size
            for _ in range(skip):
                nonempty = [mi for mi, s in enumerate(schedulers) if s.has_remaining()]
                if not nonempty:
                    break
                mi = (nonempty[0] if len(nonempty) == 1
                      else chooser.choices(nonempty, weights=[members[i].weight for i in nonempty], k=1)[0])
                schedulers[mi].skip_tasks(1)
        batches = []
        num_batches = math.ceil(total_epoch_tasks / max(1, base_cfg.batch_size))
    elif cfg.environments is None:
        batches = [(0, indices) for indices in _batches(len(task_sets[0]), cfg)]
        num_batches = len(batches)
    else:
        batches = batch_schedule(members, [len(tasks) for tasks in task_sets], batch_size=cfg.batch_size,
            epochs=cfg.num_epochs, seed=cfg.shuffle_seed, steps_per_epoch=cfg.mixture_steps_per_epoch)
        num_batches = len(batches)
    service_client = tinker.ServiceClient(
        base_url=None, model_name=cfg.model_name, learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps, warmup_lr_scale=cfg.warmup_lr_scale,
        grad_clip=cfg.grad_clip, max_tokens=peak, sampling_max_model_len=win,
        sampling_prefill_tokens=cfg.sampling_prefill_tokens,
        sampling_prefill_batch_tokens=cfg.sampling_prefill_batch_tokens,
        enable_prefix_caching=cfg.enable_prefix_caching, mamba_cache_mode=cfg.mamba_cache_mode,
        sampling_gpu_memory_utilization=float(os.environ.get("KERNEL_RL_SAMPLING_GPU_UTIL", "0.3")),
        enable_value_head=False)
    if cfg.load_checkpoint_path:
        restore = (service_client.create_training_client_from_state_with_optimizer_async
                   if cfg.resume_optimizer else service_client.create_training_client_from_state_async)
        training_client = await restore(cfg.load_checkpoint_path)
    else:
        training_client = await service_client.create_training_client_async(cfg.model_name)
    pool.training_client = training_client
    tokenizer = training_client.get_tokenizer()
    harnesses = [get_harness(member.cfg.harness) for member in members]
    renderers = [harness.make_renderer(tokenizer, enable_thinking=member.cfg.enable_thinking,
                 reasoning_effort=member.cfg.reasoning_effort or None) for member, harness in zip(members, harnesses)]
    sc = await get_updated_sampling_client(training_client)
    sampling_client = sc[0] if isinstance(sc, tuple) else sc
    if use_curriculum:
        logger.info('GRPO: auto-curriculum over %d tasks (%d epochs, max_refills=%d, filter_zero_signal=%s), environments=%s; shared policy=%s, window=%d',
                    total_epoch_tasks, base_cfg.num_epochs, base_cfg.meta_max_refills, base_cfg.meta_filter_zero_signal,
                    [(m.id, m.weight) for m in members], cfg.model_name, win)
    else:
        logger.info('GRPO: %d batches, environments=%s; shared policy=%s, window=%d',
                    num_batches, [(m.id, m.weight) for m in members], cfg.model_name, win)
    best = BestSolutions(cfg.log_path, rank, cfg.save_best_solutions)
    tlog = TurnLogger(cfg.log_path, rank, cfg.save_trajectories)

    async def evaluate_all(batch_idx):
        await training_phase(training_client, "sample")
        metrics = {}
        for member, source, renderer in zip(members, pool.sources, renderers):
            if not source.test_tasks():
                continue
            cap = member.cfg.max_tokens
            ev = await _run_eval(source, sampling_client, renderer, member.cfg, cap,
                                 rank, world_size, batch_idx, best, tlog,
                                 environment_id=member.id if base_cfg.environments is not None else None)
            if is_main:
                logger.info('[eval:%s] %s', member.id, _fmt_eval(ev))
            if base_cfg.environments is None:
                metrics.update(ev)
            else:
                metrics.update({key.replace('eval/', f'eval/{member.id}/', 1)
                                if key.startswith('eval/') else f'{key}/{member.id}': value for key, value in ev.items()})
        return metrics

    nonfinite_total = nonfinite_consec = empty_consec = 0
    has_test = any(source.test_tasks() for source in pool.sources)

    if cfg.eval_at_start and cfg.eval_every > 0 and has_test and cfg.start_batch == 0:
        ev = await evaluate_all(-1)
        if is_main:
            logger.info(f"before training: {_fmt_eval(ev)}")
            if ml_logger is not None:
                ml_logger.log_metrics({**ev, "eval/before_train": 1.0}, step=0)

    def _member_uses_cutoff(mcfg: GRPOConfig) -> bool:
        return bool(mcfg.tail_cutoff_min_completed_ratio > 0.0 or mcfg.tail_cutoff_max_wall_sec > 0.0)

    def _member_uses_carryover(mcfg: GRPOConfig) -> bool:
        return bool(mcfg.tail_extra_rollout or _member_uses_cutoff(mcfg))

    batch_idx = base_cfg.start_batch
    completed_batches = base_cfg.start_batch
    tail_extra_enabled = any(_member_uses_carryover(m.cfg) for m in members)
    ready_buffers: list[deque[ReadyExtraGroup]] = [deque() for _ in members]
    suspended_buffers: list[deque[SuspendedGroup]] = [deque() for _ in members]
    non_curr_queues: list[deque[int]] = []
    if tail_extra_enabled and not use_curriculum:
        non_curr_queues = [deque() for _ in members]
        for mi, idxs in batches[batch_idx:]:
            non_curr_queues[mi].extend(idxs)

    def _has_buffered_work(mi: int) -> bool:
        return bool(ready_buffers[mi] or suspended_buffers[mi])

    while True:
        if use_curriculum:
            nonempty = [
                mi for mi, s in enumerate(schedulers)
                if s.has_remaining() or (tail_extra_enabled and _has_buffered_work(mi))
            ]
            if not nonempty:
                break
            member_index = (
                nonempty[0]
                if len(nonempty) == 1
                else chooser.choices(nonempty, weights=[members[i].weight for i in nonempty], k=1)[0]
            )
            member = members[member_index]
            cfg, source = member.cfg, pool.sources[member_index]
            scheduler = schedulers[member_index]
            batch_uses_refill = _member_uses_meta_refill(cfg)
            global_indices: list[int] = []
        elif tail_extra_enabled:
            nonempty = [
                mi for mi in range(len(members))
                if non_curr_queues[mi] or _has_buffered_work(mi)
            ]
            if not nonempty:
                break
            member_index = (
                nonempty[0]
                if len(nonempty) == 1
                else chooser.choices(nonempty, weights=[members[i].weight for i in nonempty], k=1)[0]
            )
            member = members[member_index]
            cfg, source = member.cfg, pool.sources[member_index]
            scheduler = None
            batch_uses_refill = False
            global_indices = []
        else:
            if batch_idx >= num_batches:
                break
            member_index, global_indices = batches[batch_idx]
            member = members[member_index]
            cfg, source = member.cfg, pool.sources[member_index]
            scheduler = None
            batch_uses_refill = False

        t0 = time.time()
        selected_harness, renderer = harnesses[member_index], renderers[member_index]
        gen_cap = cfg.max_tokens
        identity = {**_run_identity(cfg), 'environment_id': member.id} if base_cfg.environments is not None else _run_identity(cfg)

        step_ready: list[ReadyExtraGroup] = []
        step_suspended: list[SuspendedGroup] = []
        tail_stale_dropped = 0
        primary_count = 0
        extra_reserve_count = 0
        cfg_cutoff = _member_uses_cutoff(cfg)
        cfg_carryover = _member_uses_carryover(cfg)

        if cfg_carryover:
            step_ready, step_suspended, tail_stale_dropped = _prepare_tail_extra_step(
                ready_buffers[member_index],
                suspended_buffers[member_index],
                batch_size=cfg.batch_size,
                step_idx=batch_idx,
                max_staleness=cfg.tail_extra_max_staleness,
            )
            fresh_primary_slots = max(0, cfg.batch_size - len(step_ready) - len(step_suspended))
            n_nodes_now = max(1, dist_utils.num_nodes())
            reserve_want = (
                max(cfg.batch_size, n_nodes_now * cfg.tail_extra_max_groups_per_node * 2)
                if (cfg.tail_extra_rollout and (fresh_primary_slots > 0 or step_suspended))
                else 0
            )
            held_indices = (
                {g.task_idx for g in ready_buffers[member_index]}
                | {g.task_idx for g in suspended_buffers[member_index]}
                | {g.task_idx for g in step_suspended}
                | {g.task_idx for g in step_ready}
            )
            if use_curriculum:
                assert scheduler is not None
                fresh_pool = (
                    scheduler.sample_candidates(
                        fresh_primary_slots,
                        extra_count=reserve_want,
                        exclude_indices=held_indices,
                    )
                    if (fresh_primary_slots > 0 or reserve_want > 0)
                    else []
                )
                fresh_primary_cap = (
                    scheduler.candidate_pool_size(fresh_primary_slots)
                    if fresh_primary_slots > 0
                    else 0
                )
                fresh_primary = fresh_pool[:fresh_primary_cap]
                extra_reserve = fresh_pool[fresh_primary_cap:]
            else:
                q = non_curr_queues[member_index]
                fresh_primary = []
                while q and len(fresh_primary) < fresh_primary_slots:
                    fresh_primary.append(q.popleft())
                extra_reserve = []
                while q and len(extra_reserve) < reserve_want:
                    extra_reserve.append(q.popleft())
            global_indices = [g.task_idx for g in step_suspended] + fresh_primary + extra_reserve
            primary_count = len(step_suspended) + len(fresh_primary)
            extra_reserve_count = len(extra_reserve)
        elif use_curriculum:
            assert scheduler is not None
            global_indices = scheduler.sample_candidates(cfg.batch_size)
            primary_count = len(global_indices)
        else:
            primary_count = len(global_indices)

        # 1) rollout (skip if step_ready already fills the entire batch with no suspended groups)
        if cfg_carryover and primary_count == 0 and step_ready:
            res = RolloutResult(
                datums=[], returns=[], groups=[], units=[], trajs=[],
                metrics={"rollout/n_trajs": 0.0, "time/rollout_wall": 0.0},
                correctness=[],
            )
        else:
            await training_phase(training_client, "sample")
            tasks = [task_sets[member_index][i] for i in global_indices]
            p = RolloutParams(**thinking_sampling_options(cfg, renderer.tokenizer), gen_cap=gen_cap, prompt_budget=cfg.prompt_budget_tokens,
                              temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k,
                              group_size=cfg.group_size, extra_samples=cfg.extra_samples,
                              shard_trajectories=True,
                              progress_path=os.path.join(cfg.log_path, f'rollout_progress.rank{rank}.json'),
                              truncated_turn=cfg.truncated_turn, poll_seconds=cfg.poll_seconds)
            p.think_cost_lambda = cfg.think_cost_lambda
            p.format_reward_weight = cfg.format_reward_weight
            p.think_cost_free_tokens = cfg.think_cost_free_tokens
            p.think_cost_cap = cfg.think_cost_cap
            p.think_cost_correct_only = cfg.think_cost_correct_only
            p.meta_config = _meta_config(cfg)
            p.curriculum_max_refills = cfg.meta_max_refills
            p.curriculum_filter_zero_signal = cfg.meta_filter_zero_signal
            p.curriculum_filter_r0_all_pass = cfg.meta_filter_r0_all_pass
            p.curriculum_filter_all_fail = cfg.meta_filter_all_fail
            if batch_uses_refill:
                active_slots = max(1, cfg.batch_size - len(step_ready)) if cfg_carryover else cfg.batch_size
                p.refill_target_rounds = active_slots * cfg.group_size * cfg.meta_rounds
                p.refill_max_active_groups = active_slots
            if cfg_carryover:
                p.tail_extra_enabled = bool(cfg.tail_extra_rollout)
                p.tail_extra_off_policy = cfg.tail_extra_off_policy
                p.tail_extra_max_groups_per_node = cfg.tail_extra_max_groups_per_node
                p.tail_extra_max_extra_groups = cfg.batch_size
                p.tail_extra_primary_count = primary_count
                p.tail_extra_resumed_groups = {i: sg for i, sg in enumerate(step_suspended)}
                p.tail_extra_step_idx = batch_idx
                p.tail_extra_task_indices = list(global_indices)
            if cfg_cutoff:
                p.tail_cutoff_min_completed_ratio = cfg.tail_cutoff_min_completed_ratio
                p.tail_cutoff_grace_sec = cfg.tail_cutoff_grace_sec
                p.tail_cutoff_max_wall_sec = cfg.tail_cutoff_max_wall_sec
            res = await run_with_meta_harness(
                selected_harness, meta_harness=_effective_meta_harness(cfg, evaluate=False),
                tasks=tasks, source=source, sampling_client=sampling_client,
                renderer=renderer, params=p, operation='train', env_name=get_env_spec(cfg.env).name,
                uid_prefix=f"b{batch_idx}-", log_turns=tlog.enabled)

        tail_extra_metrics: dict[str, float] = {}
        zero_sig_extra_outcomes: list[tuple[int, Any]] = []
        if cfg_carryover:
            suspended_tidxs = {g.task_idx for g in res.extra_suspended_groups}
            # Re-queue unclaimed/aborted tasks when running without curriculum scheduler.
            if not use_curriculum:
                if extra_reserve_count > 0:
                    used_extra_gis = set(res.extra_completed_groups)
                    for gi in range(primary_count, len(global_indices)):
                        if gi not in used_extra_gis and global_indices[gi] not in suspended_tidxs:
                            non_curr_queues[member_index].appendleft(global_indices[gi])
                for cgi in reversed(sorted(set(res.cancelled_groups))):
                    if 0 <= cgi < primary_count and global_indices[cgi] not in suspended_tidxs:
                        non_curr_queues[member_index].appendleft(global_indices[cgi])

            # Route newly produced off-policy ready/suspended groups into cross-step buffers.
            if cfg.tail_extra_rollout and cfg.tail_extra_off_policy:
                apply_zsf = bool(_effective_meta_harness(cfg, evaluate=False) and cfg.meta_early_stop_on_pass and cfg.meta_filter_zero_signal)
                for rg in res.extra_ready_groups:
                    if apply_zsf and not rg.outcome.has_signal:
                        zero_sig_extra_outcomes.append((rg.task_idx, rg.outcome))
                        continue
                    if len(ready_buffers[member_index]) < cfg.batch_size:
                        ready_buffers[member_index].append(rg)
            for sg in res.extra_suspended_groups:
                suspended_buffers[member_index].append(sg)

            # Merge buffered ready groups from previous step into this step's training data.
            n_primary_datums = len(res.datums)
            n_ready_datums = _merge_ready_groups_into_result(res, step_ready)
            if world_size > 1:
                g_prim, g_ready = dist_utils.all_reduce_sum_list_gloo(
                    [float(n_primary_datums), float(n_ready_datums)]
                )
            else:
                g_prim, g_ready = float(n_primary_datums), float(n_ready_datums)
            tail_extra_metrics = {
                "tail_extra/ready_used": float(len(step_ready)),
                "tail_extra/suspended_resumed": float(len(step_suspended)),
                "tail_extra/ready_buffer_len": float(len(ready_buffers[member_index])),
                "tail_extra/suspended_buffer_len": float(len(suspended_buffers[member_index])),
                "tail_extra/stale_dropped": float(tail_stale_dropped),
                "tail_extra/off_policy_datum_frac": g_ready / max(1.0, g_prim + g_ready),
            }

        curriculum_metrics: dict[str, float] = {}
        if scheduler is not None:
            ext_outcomes = [(rg.task_idx, rg.outcome) for rg in step_ready] + zero_sig_extra_outcomes
            on_policy_extras = (
                res.extra_completed_groups
                if (cfg.tail_extra_rollout and not cfg.tail_extra_off_policy)
                else ()
            )
            curriculum_metrics = scheduler.record_batch_outcomes(
                global_indices,
                admitted_groups=res.admitted_groups,
                cancelled_groups=res.cancelled_groups,
                group_outcomes=res.group_outcomes,
                batch_size=cfg.batch_size,
                extra_completed_groups=on_policy_extras,
                external_outcomes=ext_outcomes,
            )
            total_consumed = sum(s.tasks_consumed for s in schedulers)
            curriculum_metrics["progress/tasks_consumed"] = float(total_consumed)
            curriculum_metrics["progress/tasks_total"] = float(total_epoch_tasks)
            curriculum_metrics["progress/epochs_completed"] = float(total_consumed) / max(
                1, sum(len(ts) for ts in task_sets)
            )
        from arl.algorithms.rollout_data import validate_rollout
        validate_rollout(res)
        t_rollout = time.time() - t0
        await training_phase(training_client, "train")
        batch_gen_cap = gen_cap
        best.update(batch_idx, res.trajs, identity=identity)
        tlog.write(batch_idx, res.trajs, identity=identity)

        # 2) advantages: 组 = 题, 单元 = 轨迹; Dr-GRPO 只减均值
        adv_metrics: dict[str, float] = {}
        if res.datums or world_size > 1:
            data, adv_metrics = finalize_ppo_data(
                res.datums, res.returns, whiten=cfg.whiten_advantages and not cfg.group_adv_std,
                groups=res.groups, units=res.units, group_adv_std=cfg.group_adv_std,
                whiten_std=cfg.whiten_std, length_weighted_baseline=cfg.length_weighted_baseline,
                group_adv_std_floor=cfg.group_adv_std_floor, adv_estimator=cfg.adv_estimator,
                mask_positive_incorrect=cfg.mask_positive_incorrect,
                mask_negative_correct=cfg.mask_negative_correct,
                distributed_groups=world_size > 1,
                response_correctness=res.correctness)
        else:
            data = []
        _t = time.time()
        if _should_rebalance_datums_across_ranks(cfg_carryover, world_size):
            # Rebalance globally across all ranks & SP groups (for carry-over
            # batches or multi-SP-group / dynamic-SP runs where loop.rebalance_substep is off)
            # and attach exact per-substep resp_weight for unbiased weighting.
            pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
            active_only_rebal = (
                int(os.environ.get("KERNEL_RL_HEAD_CHUNKS", "0")) > 0
                and (sequence_parallel.enabled() or int(os.environ.get("KERNEL_RL_PACK_TOKENS", "0")) > 0)
            )
            data = rebalance_datums_across_ranks(
                data,
                num_substeps=cfg.num_substeps,
                pad_datum_fn=lambda pid=pad_id: _make_dummy_datum(pid),
                ignore_inactive_cost=active_only_rebal,
            )
        elif world_size > 1:
            pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
            gmax = int(dist_utils.all_reduce_max(len(data)))
            data = data + [_make_dummy_datum(pad_id) for _ in range(gmax - len(data))]
        global_n = dist_utils.all_reduce_sum(len(res.returns)) if world_size > 1 else len(res.returns)
        global_judged = (
            dist_utils.all_reduce_sum(int(res.metrics.get("rollout/n_trajs", 0.0)))
            if world_size > 1
            else int(res.metrics.get("rollout/n_trajs", 0.0))
        )
        t_rank_sync = time.time() - _t
        if global_n == 0:
            if global_judged > 0 and res.filtered_zero_signal_groups > 0:
                empty_consec = 0
                if is_main:
                    logger.info(
                        f"batch {batch_idx + 1}: all {res.filtered_zero_signal_groups} judged groups had "
                        f"zero GRPO signal (curriculum Layer 3 filter); skipping policy update"
                    )
                    if ml_logger is not None:
                        ml_logger.log_metrics(
                            {**res.metrics, **curriculum_metrics, "progress/batch": float(batch_idx),
                             "curriculum/batch_skipped_zero_signal": 1.0},
                            step=batch_idx,
                        )
            else:
                empty_consec += 1
                logger.warning(f"batch {batch_idx}: no trainable turns on any rank "
                               f"({empty_consec}/{cfg.nonfinite_max_consecutive or '∞'})")
                if cfg.nonfinite_max_consecutive and empty_consec >= cfg.nonfinite_max_consecutive:
                    raise RuntimeError(f"{empty_consec} consecutive empty batches -- sampler weights "
                                       f"or the eval service are likely broken; stopping")
            batch_idx += 1
            completed_batches = batch_idx
            continue
        empty_consec = 0

        # 3) 一次更新
        loss_cfg = training_loss_config(cfg, batch_gen_cap)
        # GRPO consumes the loss and metrics only. Direct training-client callers
        # still get dense per-position logprobs unless they request this mode.
        loss_cfg.setdefault("active_tokens_only", True)
        _t = time.time()
        _, train_metrics = await train_step(data, training_client, cfg.learning_rate,
                                            cfg.num_substeps, cfg.loss_fn, loss_cfg)
        t_train = time.time() - _t
        n_skip = int(train_metrics.get("ppo/nonfinite_skipped_substeps", 0))
        n_run = int(train_metrics.get("ppo/substeps", 0))
        batch_skipped = n_skip > 0 and n_skip >= n_run
        nonfinite_total += n_skip
        nonfinite_consec = nonfinite_consec + 1 if batch_skipped else 0
        train_metrics["ppo/nonfinite_skips_total"] = float(nonfinite_total)

        # 4) 权重同步
        _t = time.time()
        if batch_skipped:
            logger.warning(f"batch {batch_idx + 1}: all {n_run} substeps non-finite -- weights "
                           f"unchanged, skipping sync")
        else:
            sc = await get_updated_sampling_client(training_client)
            sampling_client = sc[0] if isinstance(sc, tuple) else sc
        t_sync = time.time() - _t
        if cfg.nonfinite_max_consecutive and nonfinite_consec >= cfg.nonfinite_max_consecutive:
            raise RuntimeError(f"{nonfinite_consec} batches with non-finite loss/logprob; stopping")

        # 5) 周期评估
        is_last_batch = (
            all(not s.has_remaining() and not _has_buffered_work(mi) for mi, s in enumerate(schedulers))
            if use_curriculum
            else (
                all(not non_curr_queues[mi] and not _has_buffered_work(mi) for mi in range(len(members)))
                if tail_extra_enabled
                else (batch_idx + 1 == num_batches)
            )
        )
        eval_metrics: dict[str, float] = {}
        if cfg.eval_every > 0 and has_test and (
                (batch_idx + 1) % cfg.eval_every == 0 or is_last_batch):
            eval_metrics = await evaluate_all(batch_idx)
            if is_main:
                logger.info(f"batch {batch_idx + 1}: {_fmt_eval(eval_metrics)}")

        metrics: dict[str, float] = {
            **res.metrics, **curriculum_metrics, **tail_extra_metrics, **adv_metrics, **train_metrics, **eval_metrics,
            "progress/batch": float(batch_idx),
            "rollout/gen_cap": float(batch_gen_cap),
            "ppo/reward_mean": float(np.mean(res.returns)) if res.returns else 0.0,
            "time/rollout": t_rollout, "time/rank_sync": t_rank_sync,
            "time/train_step": t_train, "time/weight_sync": t_sync,
            "time/total": time.time() - t0,
        }
        if world_size > 1:
            active_meta = _effective_meta_harness(cfg, evaluate=False)
            metrics = _reduce(
                metrics, res, train_metrics,
                meta_rounds=(cfg.meta_rounds if active_meta else 0),
                meta_early_stop=bool(active_meta and cfg.meta_early_stop_on_pass),
                meta_refill=batch_uses_refill,
            )
        if get_env_spec(cfg.env).name != 'coding.cuda':
            for key in ("rollout/faster_eager_rate", "rollout/faster_compile_rate"):
                metrics.pop(key, None)
        if base_cfg.environments is not None:
            metrics.update({f'env/{member.id}/{key}': value for key, value in list(metrics.items())
                            if key.startswith(('rollout/', 'ppo/'))})
        if is_main:
            task_score = (f"resolved={metrics.get('rollout/resolved_rate', 0):.1%} " if get_env_spec(cfg.env).name in ("coding.swe", "coding.programbench")
                          else f">compile={metrics.get('rollout/faster_compile_rate', 0):.1%} " if get_env_spec(cfg.env).name == 'coding.cuda' else '')
            tasks_consumed_now = sum(s.tasks_consumed for s in schedulers) if use_curriculum else 0
            progress_tag = (
                f"batch {batch_idx + 1} (tasks {tasks_consumed_now}/{total_epoch_tasks})"
                if use_curriculum
                else f"batch {batch_idx + 1}/{num_batches}"
            )
            ent_tag = (
                f"H={metrics['rollout/sampler_entropy']:.3f} "
                if "rollout/sampler_entropy" in metrics else ""
            )
            logger.info(
                f"{progress_tag} env={member.id}: reward={metrics.get('rollout/reward_mean', 0):.3f} "
                f"correct={metrics.get('rollout/correct_rate', 0):.1%} "
                f"{task_score}"
                f"turns={metrics.get('rollout/turns_per_traj', 0):.1f} "
                f"trunc={metrics.get('rollout/truncated_rate', 0):.1%} "
                f"{ent_tag}"
                f"clip={metrics.get('ppo/clip_frac', 0):.1%} gn={metrics.get('ppo/grad_norm', 0):.3f} "
                f"adv_zero={metrics.get('ppo/adv_zero_frac', 0):.1%} "
                f"({metrics['time/total']:.0f}s = rollout {t_rollout:.0f} + train {t_train:.0f} "
                f"+ sync {t_sync:.0f})")
            if ml_logger is not None:
                ml_logger.log_metrics(metrics, step=batch_idx)

        if cfg.save_every > 0 and (batch_idx + 1) % cfg.save_every == 0:
            loop_state: dict[str, Any] = {"batch": batch_idx + 1}
            if use_curriculum:
                loop_state["tasks_consumed"] = sum(s.tasks_consumed for s in schedulers)
                loop_state["curriculum"] = [s.state_dict() for s in schedulers]
            await checkpoint_utils.save_checkpoint_async(
                training_client=training_client, name=f"{batch_idx + 1:06d}",
                log_path=cfg.log_path, loop_state=loop_state,
                kind="both" if cfg.save_optimizer else "sampler",
                keep_best_n=cfg.keep_best_checkpoints, background=True)

        batch_idx += 1
        completed_batches = batch_idx

    final_state: dict[str, Any] = {"batch": completed_batches}
    if use_curriculum:
        final_state["tasks_consumed"] = sum(s.tasks_consumed for s in schedulers)
        final_state["curriculum"] = [s.state_dict() for s in schedulers]
    await checkpoint_utils.save_checkpoint_async(
        training_client=training_client, name="final", log_path=cfg.log_path,
        loop_state=final_state, kind="both" if cfg.save_optimizer else "sampler",
        keep_best_n=cfg.keep_best_checkpoints)
    if is_main and ml_logger is not None:
        ml_logger.close()
    await _teardown(training_client, pool)
    pool.training_client = None


_MEAN_KEYS = ("rollout/reward_mean", "rollout/correct_rate", "rollout/faster_eager_rate",
              "rollout/faster_compile_rate", "rollout/turns_per_traj", "rollout/response_len_mean",
              "rollout/n_tool_calls_per_turn", "rollout/n_invalid_calls_per_turn",
              "rollout/format_ok_per_turn", "rollout/eval_calls_per_traj", "rollout/append_rate",
              "rollout/datums_per_traj", "ppo/reward_mean",
              "rollout/resolved_rate",
              "rollout/think_tokens_mean", "rollout/think_cost_mean", "rollout/format_reward_mean",
              "ppo/adv_zero_frac")
_SUM_KEYS = ("rollout/n_trajs", "rollout/ctx_overflow_trajs", "rollout/sample_fail_trajs",
             "rollout/invalid_trace_trajs",
             "rollout/env_error_trajs", "rollout/extra_dropped_trajs", "rollout/infra_dropped_trajs",
             "ppo/nonfinite_lp_tokens", "ppo/nonfinite_lp_active", "ppo/nonfinite_datums")


def _reduce(
    metrics: dict,
    res,
    train_metrics: dict,
    *,
    meta_rounds: int = 0,
    meta_early_stop: bool = False,
    meta_refill: bool = False,
) -> dict:
    """COLLECTIVE: 各 rank 本地的均值类按轨迹数加权合并, 计数类求和; 训练侧按 active token 加权。"""
    mean_keys = list(_MEAN_KEYS)
    sum_keys = list(_SUM_KEYS)
    if meta_rounds > 0:
        mean_keys.extend([
            "rollout/meta/rounds_completed",
            "rollout/meta/any_resolved",
            "rollout/meta/final_resolved",
            "rollout/meta/passed",
            "rollout/meta/early_stopped",
            "rollout/meta/summary_chars_mean",
        ])
        for i in range(meta_rounds):
            mean_keys.extend([
                f"rollout/meta/r{i}_reward",
                f"rollout/meta/r{i}_resolved",
                f"rollout/meta/r{i}_increment",
                f"rollout/meta/r{i}_return",
            ])
        if meta_early_stop:
            sum_keys.append("rollout/meta/trimmed_rounds")
        if meta_refill:
            sum_keys.append("rollout/meta/refill_cancelled_trajs")
    for k in tuple(mean_keys) + tuple(sum_keys):
        metrics.setdefault(k, 0.0)
    metrics = dist_utils.reduce_weighted_metrics(
        metrics, mean_keys=mean_keys,
        local_weight=float(res.metrics.get("rollout/n_trajs", 0.0)), sum_keys=sum_keys)
    if "rollout/think_forced_rate" in metrics:
        metrics = dist_utils.reduce_weighted_metrics(metrics, mean_keys=["rollout/think_forced_rate"],
            local_weight=float(sum(len(t.resp_lens) for t in res.trajs
                                   if t.dropped not in (
                                       "extra_sample", "refill_budget_reached",
                                       "tail_extra_freeze", "tail_extra_abort", "tail_extra_buffered",
                                       "tail_cutoff_freeze",
                                   ))))
    # Gating fractions use the original datum/token population, before the gate
    # removes positions from the training mask. Empty ranks participate as well.
    gate_keys = [f"ppo/{gate}_masked_frac" for gate in ("positive_incorrect", "negative_correct")]
    gate_tok_keys = [f"ppo/{gate}_masked_token_frac" for gate in ("positive_incorrect", "negative_correct")]
    for k in gate_keys + gate_tok_keys:
        metrics.setdefault(k, 0.0)
    metrics = dist_utils.reduce_weighted_metrics(
        metrics, mean_keys=gate_keys, local_weight=float(len(res.datums)))
    metrics = dist_utils.reduce_weighted_metrics(
        metrics, mean_keys=gate_tok_keys,
        local_weight=float(sum(d.loss_fn_inputs["mask"].to_torch().sum() for d in res.datums)))
    tok_keys = ["ppo/mean_ratio", "ppo/clip_frac", "ppo/approx_kl"]
    metrics = dist_utils.reduce_weighted_metrics(
        metrics, mean_keys=tok_keys, local_weight=float(train_metrics.get("ppo/n_active_tokens", 0.0)),
        sum_keys=["loss", "ppo/n_active_tokens"])
    if metrics.get("ppo/n_active_tokens", 0.0) <= 0:
        for k in tok_keys + ["ppo/n_active_tokens"]:
            metrics.pop(k, None)
    for weight_key, mean_keys, sum_keys in (
        ('ppo/replay_tokens', ['ppo/replay_outside_frac', 'ppo/replay_zero_grad_frac', 'ppo/replay_kept_mean'], []),
        ('ppo/router_replay_rows', ['ppo/router_replay_frac', 'ppo/router_agree', 'ppo/router_set_match'], ['ppo/router_shape_miss']),
    ):
        # All ranks use the same runtime switches, even if a rank has no data.
        enabled = os.environ.get('KERNEL_RL_ROUTER_REPLAY') == '1' if 'router' in weight_key else os.environ.get('KERNEL_RL_SAMPLER_LOGPROBS_MODE') == 'processed_logprobs'
        if enabled:
            for key in mean_keys + sum_keys:
                metrics.setdefault(key, 0.0)
            metrics = dist_utils.reduce_weighted_metrics(metrics, mean_keys=mean_keys,
                local_weight=float(train_metrics.get(weight_key, 0.0)), sum_keys=sum_keys)
    for k in ("rollout/response_len_p95", "rollout/prompt_len_max", "rollout/datum_len_max",
              "time/rollout_wall"):
        metrics[k] = dist_utils.all_reduce_max(float(metrics.get(k, 0.0)))
    return metrics


def _fmt_eval(ev: dict) -> str:
    if 'eval/n' not in ev:
        counts = [key for key in ev if key.startswith('eval/') and key.endswith('/n')]
        if counts:
            return 'eval: ' + ', '.join(f"{key[5:-2]} n={int(ev[key])}" for key in counts)
    if not ev.get("eval/n"):
        return "eval: no judged trajectories"
    if "eval/resolved_rate" in ev:
        return f"eval n={int(ev['eval/n'])} resolved={ev['eval/resolved_rate']:.1%} ({ev.get('time/eval', 0):.0f}s)"
    return (f"eval n={int(ev['eval/n'])} pass={ev.get('eval/pass_rate', 0):.1%} "
            f">eager={ev.get('eval/faster_eager_rate', 0):.1%} "
            f">compile={ev.get('eval/faster_compile_rate', 0):.1%} "
            f"reward={ev.get('eval/reward_mean', 0):.3f} "
            f"geo_x_eager={ev.get('eval/geomean_speedup_eager', float('nan')):.2f} "
            f"({ev.get('time/eval', 0):.0f}s)")


async def _teardown(training_client, source) -> None:
    from arl.utils.distributed import barrier, destroy
    try:
        if hasattr(source, "close"):
            await source.close()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[teardown] env close failed (ignored): {e}")
    for step, fn in (("barrier", barrier), ("destroy_pg", destroy),
                     ("engine_shutdown", training_client.shutdown)):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[teardown] {step} failed (ignored): {e}")
