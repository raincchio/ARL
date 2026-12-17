#!/usr/bin/env python3
"""SWE training and evaluation with frozen task selections. --check never starts GPUs or contacts SWE."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arl.experiments import eval_defaults
from arl.experiments.pass_metrics import TaskPassCounts
MODEL = '/models/Qwen/Qwen3.6-35B-A3B'
DATASET = '/mnt/ai_data/benchmarks/swebench_verified/verified_test.jsonl'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['all','prepare','baseline','train','evaluate','compare'], default='all')
    p.add_argument('--check', action='store_true', help='validate plans only; no network, GPU or output writes')
    p.add_argument('--run-dir', type=Path, help='explicit run directory; supports strftime dates; default model/date/vN')
    p.add_argument('--overwrite', action=argparse.BooleanOptionalAction, default=False,
                   help='allow overwriting existing run config, frozen tasks, and phase output directory')
    p.add_argument('--wandb', action=argparse.BooleanOptionalAction, default=True,
                   help='upload training and separate asynchronous evaluation metrics to project ARL')
    p.add_argument('--model', default=MODEL)
    p.add_argument('--harness', choices=['claude_code','mini_swe_agent'], default='claude_code',
                   help='same harness for baseline, training and final evaluation')
    p.add_argument('--meta-harness', default='',
                   help='optional outer meta-harness wrapped around --harness (e.g. reflective; empty/none disables)')
    p.add_argument('--eval-meta-harness', default='none',
                   help='optional meta-harness for baseline/evaluate (default: none = plain inner harness; e.g. reflective to enable)')
    p.add_argument('--meta-rounds', type=int, default=4,
                   help='number of sequential inner-harness rounds per trajectory when meta-harness=reflective')
    p.add_argument('--meta-reward-gamma', type=float, default=0.8,
                   help='per-round discount factor in (0, 1] for incremental positive meta reward')
    p.add_argument('--meta-max-summary-chars', type=int, default=1200,
                   help='hard character cap for each reflection summary injected into subsequent rounds')
    p.add_argument('--meta-max-feedback-chars', type=int, default=4000,
                   help='character cap for grade["rl_feedback"] fed into each reflection turn')
    p.add_argument('--meta-summary-reserve-tokens', type=int, default=2048,
                   help='prompt token budget reserved inside each round before closing for reflection')
    p.add_argument('--meta-early-stop-on-pass', action=argparse.BooleanOptionalAction, default=True,
                   help='stop remaining meta rounds for a task group once any sibling passes a round (default: True)')
    p.add_argument('--meta-refill-on-early-stop', action=argparse.BooleanOptionalAction, default=True,
                   help='refill additional training tasks to reach batch_size*group_size*meta_rounds rounds when early stop is active (default: True)')
    p.add_argument('--meta-max-refills', type=int, default=1,
                   help='maximum replacement task draws per initial slot within a batch (default: 1)')
    p.add_argument('--meta-filter-zero-signal', action=argparse.BooleanOptionalAction, default=True,
                   help='exclude zero-advantage (all-pass / all-fail) groups from curriculum round budget & training forward pass (default: True)')
    p.add_argument('--meta-filter-r0-all-pass', action=argparse.BooleanOptionalAction, default=True,
                   help='treat Round-0 all-pass groups as zero-signal even when reward shaping creates numeric differences (default: True)')
    p.add_argument('--meta-filter-all-fail', action=argparse.BooleanOptionalAction, default=True,
                   help='treat all-fail groups (no sibling passes any round) as zero-signal even when reward shaping creates numeric differences (default: True)')
    p.add_argument('--tail-extra-rollout', action=argparse.BooleanOptionalAction, default=False,
                   help='let idle nodes sample extra whole-task groups locally while waiting on multi-node long-tail tasks (default: False)')
    p.add_argument('--tail-extra-off-policy', action=argparse.BooleanOptionalAction, default=True,
                   help='buffer completed extra groups for next step & carry over unfinished meta rounds across steps; False trains completed extras on-policy in current batch (default: True)')
    p.add_argument('--tail-extra-max-groups-per-node', type=int, default=1,
                   help='maximum concurrent extra whole-task groups per idle node (default: 1)')
    p.add_argument('--tail-extra-max-staleness', type=int, default=1,
                   help='maximum policy update steps an off-policy extra/carried-over group may lag (default: 1)')
    p.add_argument('--tail-cutoff-min-completed-ratio', type=float, default=0.0,
                   help='primary straggler cutoff ratio in (0, 1); 0 disables. Once this fraction of admitted primary groups complete (+ grace_sec), freeze remaining stragglers at round boundary for next step (default: 0.0)')
    p.add_argument('--tail-cutoff-grace-sec', type=float, default=0.0,
                   help='grace period in seconds after reaching tail-cutoff-min-completed-ratio before freezing remaining stragglers (default: 0.0)')
    p.add_argument('--tail-cutoff-max-wall-sec', type=float, default=0.0,
                   help='hard rollout wall-clock cap in seconds before freezing remaining stragglers at round boundary; 0 disables (default: 0.0)')
    p.add_argument('--train-gpus', default=os.environ.get('TRAIN_GPUS','all'))
    p.add_argument('--sampler-gpus', default=os.environ.get('SAMPLER_GPUS','all'))
    p.add_argument('--eval-gpus', help='default: same GPUs as training sampler')
    p.add_argument('--eval-tp', type=int, default=eval_defaults.SAMPLER_TP,
                   help='GPUs per standalone/asynchronous evaluation engine, independent of training DP')
    p.add_argument('--eval-util', type=float, default=eval_defaults.GPU_MEMORY_UTILIZATION)
    legacy_sp = 16 if os.environ.get('SP16', os.environ.get('KERNEL_RL_SP16', '0')) == '1' else 1
    sp = p.add_mutually_exclusive_group()
    sp.add_argument('--sp', type=int, choices=(1, 2, 4, 8, 16),
                    default=os.environ.get('SP', os.environ.get('KERNEL_RL_SP_SIZE', legacy_sp)),
                    help='max training ranks per Ulysses sequence-parallel group (1 disables SP)')
    sp.add_argument('--sp16', action=argparse.BooleanOptionalAction,
                    help='legacy switch for --sp 16 or --sp 1')
    p.add_argument('--sampler-dp', type=int, default=4)
    p.add_argument('--colocate', action=argparse.BooleanOptionalAction, default=True, help='sampler GPUs must be a subset of training GPUs')
    p.add_argument('--sampling-util', type=float, default=.8)
    p.add_argument('--port', type=int, default=int(os.environ.get('MASTER_PORT') or '29524'))
    p.add_argument('--nnodes', type=int, default=int(os.environ.get('NNODES', '1')),
                   help='number of training nodes (overridden by --nodes when set)')
    p.add_argument('--node-rank', type=int, default=int(os.environ.get('NODE_RANK', '0')),
                   help='this node rank in [0, nnodes) for manual per-node launches')
    p.add_argument('--master-addr', default=os.environ.get('MASTER_ADDR', ''),
                   help='rendezvous master IP/host for multi-node training (defaults to first --nodes host)')
    p.add_argument('--nodes', default=os.environ.get('NODES', ''),
                   help='comma-separated host[:ssh_port] list for automatic SSH multi-node launch; first entry is node 0 (local)')
    p.add_argument('--ssh-port', type=int, default=int(os.environ.get('SSH_PORT', '22')),
                   help='default SSH port for --nodes entries without an explicit :port')
    p.add_argument('--socket-ifname', default=os.environ.get('SOCKET_IFNAME', ''),
                   help='network interface for Gloo/NCCL OOB in multi-node runs (auto-detected if empty, e.g. bond0)')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--train-group-size', '--group-size', dest='group_size', type=int, default=8,
                   help='target number of trajectories per training task, excluding extra samples')
    p.add_argument('--extra-samples', type=int, default=0,
                   help='extra training trajectories per task for first-completion selection')
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--temperature', type=float, default=1.0, help='sampling temperature for training and evaluation')
    p.add_argument('--top-p', type=float, default=.95, help='nucleus sampling threshold for training and evaluation')
    p.add_argument('--top-k', type=int, default=20, help='top-k sampling for training and evaluation; -1 disables it')
    p.add_argument('--eval-temperature', type=float, help='evaluation override for --temperature')
    p.add_argument('--eval-top-p', type=float, help='evaluation override for --top-p')
    p.add_argument('--eval-top-k', type=int, help='evaluation override for --top-k')
    p.add_argument('--eval-group-size', '--eval-samples', '--eval-num-samples', dest='eval_samples', type=int,
                   default=eval_defaults.SAMPLES_PER_TASK,
                   help=f'trajectories per evaluation task for baseline and checkpoint/final evaluation '
                        f'(default: {eval_defaults.SAMPLES_PER_TASK})')
    p.add_argument('--max-turns', type=int, default=250)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--max-model-len', type=int, default=0,
                   help='total input+output context; 0 reads the model config; no independent prompt cap')
    p.add_argument('--prefill-tokens', type=int, default=0, help='per-engine runtime scheduling token budget; 0 follows vLLM')
    p.add_argument('--prefill-batch-tokens', type=int, default=0, help='compilation/profiling token budget; with prefill_tokens defaults to at least 2048')
    p.add_argument('--enable-prefix-caching', action=argparse.BooleanOptionalAction, default=None,
                   help='explicit cross-request prefix-cache switch; unset follows vLLM/model default')
    p.add_argument('--mamba-cache-mode', choices=['none','align','all'], default='none',
                   help='hybrid-state cache mode; Qwen supports align; align/all require prefix caching')
    p.add_argument('--learning-rate', type=float, default=1e-6)
    p.add_argument('--sampling-replay', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--router-replay', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--pack-tokens', type=int, default=int(os.environ.get('KERNEL_RL_PACK_TOKENS','32768')))
    p.add_argument('--head-chunks', type=int, default=int(os.environ.get('KERNEL_RL_HEAD_CHUNKS','0')))
    p.add_argument('--adv-estimator', choices=['grpo','tailrl'], default='grpo')
    p.add_argument('--warmup-steps', type=int, default=5)
    p.add_argument('--warmup-lr-scale', type=float, default=.5)
    p.add_argument('--start-batch', type=int, default=0,
                   help='skip first N training batches when resuming from a saved checkpoint')
    p.add_argument('--shuffle-seed', type=int, default=0,
                   help='random seed for shuffling training tasks per epoch')
    p.add_argument('--think-budget', type=int, default=0)
    p.add_argument('--reasoning-effort', default='',
                   help='optional chat-template reasoning_effort tier (e.g. medium/low/xhigh/high; empty uses template default)')
    p.add_argument('--think-cost-lambda', type=float, default=0,
                   help='cost per 8192 valid thinking tokens above whole-trajectory free allowance; negative values reward thinking')
    p.add_argument('--format-reward-weight', type=float, default=0,
                   help='reward weight for the fraction of turns with valid tool-call format in training and evaluation')
    p.add_argument('--think-cost-free-tokens', type=int, default=0)
    p.add_argument('--think-cost-cap', type=float, default=0,
                   help='max absolute per-trajectory thinking cost/bonus (0 = uncapped)')
    p.add_argument('--think-cost-correct-only', action=argparse.BooleanOptionalAction, default=False,
                   help='apply thinking cost/bonus only to correct trajectories (incorrect trajectories get 0)')
    p.add_argument('--mask-positive-incorrect', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--mask-negative-correct', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--save-optimizer', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--save-trajectories', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--eval-save-trajectories', action=argparse.BooleanOptionalAction, default=True,
                   help='save full evaluation trajectories (default: True, independent of --no-save-trajectories for training)')
    p.add_argument('--save-best-solutions', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--truncated-turn', choices=['mask','train','drop_traj'], default='mask')
    p.add_argument('--eval-async', action=argparse.BooleanOptionalAction, default=False,
                   help='publish checkpoints for a separate evaluation machine; do not wait for tests')
    p.add_argument('--eval-every', type=int, default=5, help='checkpoint/evaluation interval in async mode')
    p.add_argument('--save-every', type=int, default=None,
                   help='periodic checkpoint save interval in batches (defaults to eval_every when eval_async else 0)')
    p.add_argument('--keep-best-checkpoints', type=int, default=0,
                   help='retain top-N heldout-evaluated checkpoints plus the latest step checkpoint (0 = keep all)')
    p.add_argument('--eval-at-start', action=argparse.BooleanOptionalAction, default=True,
                   help='run the initial-model baseline (default); async mode queues it on the evaluator')
    p.add_argument('--endpoint', default='http://10.0.134.70:18770,http://10.0.134.90:18770',
                   help='SWE service endpoint(s), comma-separated for primary,standby failover')
    p.add_argument('--eval-endpoint', help='evaluation SWE service endpoint(s); defaults to --endpoint')
    p.add_argument('--token-file', default=os.environ.get('SWE_TOKEN_FILE',str(ROOT/'.secrets/swe_token')),
                   help='local SWE service token file; defaults to project .secrets/swe_token')
    p.add_argument('--dataset', default=DATASET, help='training dataset on the SWE service (or "rebench" / "deepswe")')
    p.add_argument('--task-limit', '--train-task-limit', dest='task_limit', type=int, default=10,
                   help='first N training tasks when no explicit IDs are given')
    p.add_argument('--train-instance-ids', help='comma-separated exact instance IDs, in selection order')
    p.add_argument('--train-ids-file', type=Path, help='JSON string list or one instance ID per line')
    p.add_argument('--eval-dataset', help='evaluation dataset on the SWE service; defaults to dataset')
    p.add_argument('--eval-task-limit', type=int, help='first N evaluation tasks; defaults to task_limit')
    p.add_argument('--eval-instance-ids', help='comma-separated exact evaluation instance IDs')
    p.add_argument('--eval-ids-file', type=Path, help='JSON string list or one evaluation ID per line')
    p.add_argument('--train-concurrency', '--concurrency', dest='concurrency', type=parse_train_concurrency,
                   default=os.environ.get('TRAIN_CONCURRENCY', '2'),
                   help='active SWE workspace limit per training rank; -1 for unlimited, "auto" to estimate from config (default: TRAIN_CONCURRENCY or 2)')
    p.add_argument('--eval-concurrency', type=int, default=os.environ.get('EVAL_CONCURRENCY', eval_defaults.CONCURRENCY),
                   help='active SWE workspace limit in standalone evaluation; -1 for unlimited')
    p.add_argument('--eval-task-concurrency', type=int, default=eval_defaults.TASK_CONCURRENCY,
                   help='maximum active evaluation tasks; refill after all samples of one task finish')
    return p


def normalize_key_values(argv):
    """Accept ARM-style key=value without shell evaluation or silent drops."""
    actions={action.dest:action for action in parser()._actions}
    aliases={'SP':'sp','SP16':'sp16','POLICY':'model','TRAIN_GPUS':'train_gpus','SAMPLER_GPUS':'sampler_gpus',
        'EVAL_GPUS':'eval_gpus','EVAL_TP':'eval_tp','EVAL_UTIL':'eval_util','EVAL_SAMPLES':'eval_samples','SAMPLER_DP':'sampler_dp','COLOCATE':'colocate',
        'SAMPLING_UTIL':'sampling_util','PORT':'port','NNODES':'nnodes','NODE_RANK':'node_rank','MASTER_ADDR':'master_addr',
        'NODES':'nodes','SSH_PORT':'ssh_port','SOCKET_IFNAME':'socket_ifname',
        'PREFILL_TOKENS':'prefill_tokens','PREFILL_BATCH_TOKENS':'prefill_batch_tokens','ENABLE_PREFIX_CACHING':'enable_prefix_caching','MAMBA_CACHE_MODE':'mamba_cache_mode','PACK_TOKENS':'pack_tokens','HEAD_CHUNKS':'head_chunks',
        'num_epochs':'epochs','eval_num_samples':'eval_samples','env_max_turns':'max_turns',
        'train_group_size':'group_size','eval_group_size':'eval_samples',
        'sampling_max_model_len':'max_model_len','eval_max_concurrency':'concurrency',
        'train_concurrency':'concurrency','TRAIN_CONCURRENCY':'concurrency','EVAL_CONCURRENCY':'eval_concurrency',
        'log_path':'run_dir','train_task_limit':'task_limit',
        'swe_endpoint':'endpoint','swe_eval_endpoint':'eval_endpoint','swe_token_file':'token_file',
        'HARNESS':'harness','META_HARNESS':'meta_harness','EVAL_META_HARNESS':'eval_meta_harness',
        'META_ROUNDS':'meta_rounds','META_REWARD_GAMMA':'meta_reward_gamma',
        'META_MAX_SUMMARY_CHARS':'meta_max_summary_chars','META_MAX_FEEDBACK_CHARS':'meta_max_feedback_chars',
        'META_SUMMARY_RESERVE_TOKENS':'meta_summary_reserve_tokens',
        'META_EARLY_STOP_ON_PASS':'meta_early_stop_on_pass',
        'META_REFILL_ON_EARLY_STOP':'meta_refill_on_early_stop',
        'META_MAX_REFILLS':'meta_max_refills',
        'META_FILTER_ZERO_SIGNAL':'meta_filter_zero_signal',
        'META_FILTER_R0_ALL_PASS':'meta_filter_r0_all_pass',
        'META_FILTER_ALL_FAIL':'meta_filter_all_fail',
        'TAIL_EXTRA_ROLLOUT':'tail_extra_rollout',
        'TAIL_EXTRA_OFF_POLICY':'tail_extra_off_policy',
        'TAIL_EXTRA_MAX_GROUPS_PER_NODE':'tail_extra_max_groups_per_node',
        'TAIL_EXTRA_MAX_STALENESS':'tail_extra_max_staleness',
        'TAIL_CUTOFF_MIN_COMPLETED_RATIO':'tail_cutoff_min_completed_ratio',
        'TAIL_CUTOFF_GRACE_SEC':'tail_cutoff_grace_sec',
        'TAIL_CUTOFF_MAX_WALL_SEC':'tail_cutoff_max_wall_sec',
        'START_BATCH':'start_batch','SHUFFLE_SEED':'shuffle_seed',
        'SAVE_EVERY':'save_every','KEEP_BEST_CHECKPOINTS':'keep_best_checkpoints',
        'EVAL_SAVE_TRAJECTORIES':'eval_save_trajectories',
        'REASONING_EFFORT':'reasoning_effort','OVERWRITE':'overwrite'}
    result=[]
    for arg in argv:
        if '=' not in arg or arg.startswith('-'):
            result.append(arg);continue
        key,value=arg.split('=',1);dest=aliases.get(key,key)
        action=actions.get(dest)
        if action is None:
            raise ValueError(f'unsupported SWE10 parameter: {key}; Kevin/KernelBench environment options are not accepted')
        flag=next((f for f in action.option_strings if f.startswith('--') and not f.startswith('--no-')),None)
        if not flag:raise ValueError(f'unsupported SWE10 parameter: {key}')
        if isinstance(action,argparse.BooleanOptionalAction):
            values={'true':True,'false':False,'1':True,'0':False,'yes':True,'no':False}
            if value.lower() not in values:raise ValueError(f'{key} expects True/False or 1/0')
            result.append(flag if values[value.lower()] else '--no-'+flag[2:])
        elif isinstance(action,argparse._StoreTrueAction):
            if value.lower() not in ('true','false','1','0'):raise ValueError(f'{key} expects True/False')
            if value.lower() in ('true','1'):result.append(flag)
        else:result.extend([flag,value])
    return result


_SERVICE_DATASET_ALIASES = {'rebench', 'deepswe'}


def _endpoint_for(args, dataset: str, *, evaluation: bool = False) -> str:
    raw = (getattr(args, 'eval_endpoint', None) or args.endpoint) if evaluation else args.endpoint
    ds = (dataset or '').strip().lower()
    endpoints = []
    for part in str(raw or '').split(','):
        base = part.strip().rstrip('/')
        if not base:
            continue
        if ds in _SERVICE_DATASET_ALIASES and not base.endswith('/' + ds):
            base = f'{base}/{ds}'
        if base not in endpoints:
            endpoints.append(base)
    return ','.join(endpoints)


def _dataset_rpc_path(dataset: str) -> str:
    ds = (dataset or '').strip()
    return '' if ds.lower() in _SERVICE_DATASET_ALIASES else ds


def task_selection(args, evaluation=False):
    separate = any(getattr(args, key) is not None for key in
                   ('eval_dataset', 'eval_endpoint', 'eval_task_limit', 'eval_instance_ids', 'eval_ids_file'))
    prefix = 'eval' if evaluation and separate else 'train'
    raw = getattr(args, prefix+'_instance_ids')
    path = getattr(args, prefix+'_ids_file')
    if raw is not None and path is not None:
        raise ValueError(f'{prefix}_instance_ids and {prefix}_ids_file are mutually exclusive')
    ids = None
    if raw is not None:
        ids = raw.split(',')
    elif path is not None:
        content = path.read_text(encoding='utf-8')
        ids = json.loads(content) if content.lstrip().startswith('[') else content.splitlines()
    if ids is not None:
        if (not isinstance(ids, list) or not ids or
            any(not isinstance(i, str) or not i or i != i.strip() for i in ids) or
            len(set(ids)) != len(ids)):
            raise ValueError(f'{prefix} IDs must be a nonempty list of unique exact strings without surrounding whitespace')
    limit = args.eval_task_limit if evaluation and separate and args.eval_task_limit is not None else args.task_limit
    if limit < 1:
        raise ValueError('task_limit and eval_task_limit must be positive')
    return dict(dataset=(args.eval_dataset or args.dataset) if evaluation and separate else args.dataset,
                ids=ids, count=len(ids) if ids is not None else limit,
                file='eval_tasks.private.jsonl' if evaluation and separate else 'tasks.private.jsonl')


def context_limits(args):
    """Only the total model window and per-response generation limit constrain input."""
    from arl.models.service import model_max_positions
    hard = model_max_positions(args.model)
    if args.max_model_len < 0:
        raise ValueError('max_model_len must be nonnegative; 0 reads the model config')
    window = args.max_model_len or hard
    if not window:
        raise ValueError('model context limit is unknown; specify max_model_len explicitly')
    if hard and window > hard:
        raise ValueError(f'max_model_len={window} exceeds model context limit {hard}')
    if window <= args.max_tokens:
        raise ValueError('max_model_len must exceed max_tokens to leave space for input')
    return window, window - args.max_tokens


def resolve_run_dir(args, *, reserve=False, now=None):
    """ARM-style date expansion and atomic version allocation; checks never write."""
    now = now or datetime.now().astimezone()
    if args.run_dir is not None:
        return Path(now.strftime(str(args.run_dir))).resolve()
    model = Path(args.model.rstrip('/')).name.lower()
    qwen = re.match(r'qwen\d+(?:\.\d+)?', model)
    model = (qwen.group() if qwen else model).replace('.', '')
    model = re.sub(r'[^a-z0-9]+', '_', model).strip('_') or 'model'
    parent = ROOT/'runs'
    stem = f'{model}_{now:%m%d}'
    if reserve:
        parent.mkdir(parents=True, exist_ok=True)
    version = 1
    while True:
        path = parent/f'{stem}_v{version}'
        if reserve:
            try:
                path.mkdir()
                return path.resolve()
            except FileExistsError:
                pass
        elif not path.exists():
            return path.resolve()
        version += 1


def discover_gpu_ids():
    # Respect an explicit visibility mask; otherwise query physical device IDs.
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and visible.lower() not in ('all','auto'):
        if not visible or visible=='-1':raise ValueError('CUDA_VISIBLE_DEVICES exposes no GPUs')
        return gpu_ids(visible)
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=index','--format=csv,noheader'],
            capture_output=True,text=True,check=True,timeout=15)
        ids=[line.strip() for line in result.stdout.splitlines() if line.strip()]
        if ids and all(i.isdigit() for i in ids):return gpu_ids(','.join(ids))
    except (OSError,subprocess.SubprocessError):
        pass
    import torch
    count=torch.cuda.device_count()
    if not count:raise ValueError('No GPUs detected; specify TRAIN_GPUS and SAMPLER_GPUS explicitly for offline checks')
    return [str(i) for i in range(count)]


def gpu_ids(text):
    if text.lower() in ('all','auto'):return discover_gpu_ids()
    ids = text.split(',')
    if not ids or any(not g.strip() or g != g.strip() for g in ids) or len(ids) != len(set(ids)):
        raise ValueError('GPU lists must contain unique, nonempty device IDs')
    return ids


def parse_nodes(raw: str, default_ssh_port: int = 22) -> list[tuple[str, int]]:
    """Parse comma-separated ``[user@]host[:ssh_port]`` entries into ``[(target, port), ...]``."""
    entries = [x.strip() for x in (raw or '').split(',') if x.strip()]
    parsed: list[tuple[str, int]] = []
    for item in entries:
        if ':' in item and not item.startswith('['):
            host, port_s = item.rsplit(':', 1)
            if not port_s.isdigit():
                raise ValueError(f'invalid SSH port in --nodes entry: {item!r}')
            port = int(port_s)
        else:
            host, port = item, int(default_ssh_port)
        if not host or not 1 <= port <= 65535:
            raise ValueError(f'invalid --nodes entry: {item!r}')
        parsed.append((host, port))
    return parsed


def _host_without_user(target: str) -> str:
    return target.split('@', 1)[1] if '@' in target else target


def _detect_socket_ifname(master_addr: str = '') -> str:
    """Best-effort detection of the OOB interface (e.g. ``bond0``) for multi-node Gloo/NCCL."""
    for env_key in ('GLOO_SOCKET_IFNAME', 'NCCL_SOCKET_IFNAME'):
        val = os.environ.get(env_key, '').strip()
        if val:
            return val
    # Try matching the local IP of the interface owning master_addr / outbound route.
    try:
        import array, fcntl, struct
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe_ip = master_addr if master_addr and master_addr not in ('127.0.0.1', 'localhost') else '8.8.8.8'
            try:
                s.connect((probe_ip, 80))
                local_ip = s.getsockname()[0]
            except OSError:
                local_ip = ''
            buf = array.array('B', b'\0' * 4096)
            outbytes = struct.unpack(
                'iL', fcntl.ioctl(s.fileno(), 0x8912, struct.pack('iL', 4096, buf.buffer_info()[0]))
            )[0]
            raw = buf.tobytes()
            ifaces = {}
            for i in range(0, outbytes, 40):
                name = raw[i:i + 16].split(b'\0', 1)[0].decode()
                ip = socket.inet_ntoa(raw[i + 20:i + 24])
                ifaces[name] = ip
            if local_ip:
                for name, ip in ifaces.items():
                    if ip == local_ip and name != 'lo':
                        return name
            if 'bond0' in ifaces:
                return 'bond0'
            for name in ifaces:
                if name not in ('lo', 'docker0', 'tunl0', 'nerdctl0'):
                    return name
        finally:
            s.close()
    except OSError:
        pass
    return 'bond0' if Path('/sys/class/net/bond0').exists() else ''


def multinode_spec(args) -> dict:
    """Resolve effective multi-node layout from ``--nodes`` / ``--nnodes`` / ``--master-addr``."""
    nodes = parse_nodes(getattr(args, 'nodes', ''), getattr(args, 'ssh_port', 22))
    nnodes = len(nodes) if nodes else int(getattr(args, 'nnodes', 1))
    node_rank = 0 if nodes else int(getattr(args, 'node_rank', 0))
    if nnodes < 1:
        raise ValueError('nnodes must be positive')
    if not 0 <= node_rank < nnodes:
        raise ValueError(f'node_rank={node_rank} must be in [0, {nnodes})')
    master_addr = (getattr(args, 'master_addr', '') or '').strip()
    if nnodes > 1:
        if not master_addr and nodes:
            master_addr = _host_without_user(nodes[0][0])
        if master_addr in ('', '127.0.0.1', 'localhost'):
            raise ValueError('multi-node training requires a routable --master-addr (or first entry in --nodes)')
    else:
        master_addr = master_addr or '127.0.0.1'
    socket_ifname = (getattr(args, 'socket_ifname', '') or '').strip()
    if nnodes > 1 and not socket_ifname:
        socket_ifname = _detect_socket_ifname(master_addr)
    return dict(nnodes=nnodes, node_rank=node_rank, master_addr=master_addr,
                nodes=nodes, socket_ifname=socket_ifname)


def training_sp_size(args):
    if args.sp16 is not None:
        return 16 if args.sp16 else 1
    return args.sp


def parse_train_concurrency(value):
    text = str(value).strip().lower()
    if text == 'auto':
        return 'auto'
    try:
        return int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'invalid train_concurrency {value!r}: expected positive int, -1, or "auto"'
        ) from exc


def estimate_train_concurrency(args):
    """Estimate per-rank active SWE workspace limit from batch, sharding, and sampler topology.

    Combines two bounds:
    1. Rollout demand per rank: ceil(batch_size * (group_size + extra_samples) / world_ranks),
       plus per-rank headroom for ``tail_extra_max_groups_per_node`` when ``tail_extra_rollout`` is on.
    2. Sampler capacity cap per rank: scales with total DP replicas and ``sampling_util``
       (clamped to 16..96 active trajectories/replica) so huge batches do not oversubscribe KV cache.
    """
    mn = multinode_spec(args)
    local_ranks = max(1, len(gpu_ids(args.train_gpus)))
    world_ranks = local_ranks * mn['nnodes']
    samples_per_task = max(1, args.group_size + args.extra_samples)
    primary_trajs = args.batch_size * samples_per_task
    base_per_rank = math.ceil(primary_trajs / world_ranks)
    tail_extra_per_rank = (
        math.ceil(args.tail_extra_max_groups_per_node * samples_per_task / local_ranks)
        if args.tail_extra_rollout
        else 0
    )
    demand_per_rank = base_per_rank + tail_extra_per_rank

    sampler_dp_total = max(1, args.sampler_dp * (mn['nnodes'] if args.colocate else 1))
    per_replica_cap = max(16, min(96, int(round(100 * args.sampling_util))))
    capacity_per_rank = max(1, (sampler_dp_total * per_replica_cap) // world_ranks)
    return max(1, min(demand_per_rank, capacity_per_rank))


def resolve_train_concurrency(args):
    if args.concurrency == 'auto':
        return estimate_train_concurrency(args)
    return int(args.concurrency)


def validate_args(args):
    mn = multinode_spec(args)
    train, sampler = gpu_ids(args.train_gpus), gpu_ids(args.sampler_gpus)
    evaluation = gpu_ids(args.eval_gpus or args.sampler_gpus)
    args.train_gpus=','.join(train);args.sampler_gpus=','.join(sampler)
    if args.eval_gpus:args.eval_gpus=','.join(evaluation)
    world_ranks = len(train) * mn['nnodes']
    if args.colocate:
        if not set(sampler) <= set(train):
            raise ValueError('--colocate requires sampler GPUs to be a subset of training GPUs')
    elif set(train) & set(sampler):
        raise ValueError('training and sampler GPUs overlap; use --colocate for shared GPUs')
    if not 0 < args.sampling_util < 1 or not 0 < args.eval_util < 1 or args.learning_rate <= 0:
        raise ValueError('sampling utilization must be in (0,1); learning rate must be positive')
    if args.concurrency != 'auto' and args.concurrency != -1 and args.concurrency < 1:
        raise ValueError('train_concurrency must be positive, -1, or "auto"')
    if args.eval_concurrency != -1 and args.eval_concurrency < 1:
        raise ValueError('eval_concurrency must be positive or -1')
    for field in ('epochs','group_size','batch_size','eval_samples','eval_task_concurrency','max_turns','max_tokens'):
        if getattr(args,field) < 1:
            raise ValueError(f'{field} must be positive')
    if args.extra_samples < 0:
        raise ValueError('extra_samples must be nonnegative')
    for name in ('temperature', 'eval_temperature'):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f'{name} must be finite and nonnegative')
    for name in ('top_p', 'eval_top_p'):
        value = getattr(args, name)
        if value is not None and not 0 < value <= 1:
            raise ValueError(f'{name} must be in (0, 1]')
    from arl.harnesses.meta_reflective import MetaHarnessConfig
    MetaHarnessConfig(
        num_rounds=args.meta_rounds,
        reward_gamma=args.meta_reward_gamma,
        max_summary_chars=args.meta_max_summary_chars,
        max_feedback_chars=args.meta_max_feedback_chars,
        summary_reserve_tokens=args.meta_summary_reserve_tokens,
        early_stop_on_pass=args.meta_early_stop_on_pass,
        refill_on_early_stop=args.meta_refill_on_early_stop,
    )
    from arl.algorithms.curriculum import CurriculumConfig
    CurriculumConfig(
        enabled=args.meta_early_stop_on_pass,
        refill_enabled=args.meta_refill_on_early_stop,
        meta_rounds=args.meta_rounds,
        max_refills_per_slot=args.meta_max_refills,
        filter_zero_signal=args.meta_filter_zero_signal,
        filter_r0_all_pass=args.meta_filter_r0_all_pass,
        filter_all_fail=args.meta_filter_all_fail,
    )
    if args.tail_extra_max_groups_per_node < 1:
        raise ValueError('tail_extra_max_groups_per_node must be >= 1')
    if args.tail_extra_max_staleness < 1:
        raise ValueError('tail_extra_max_staleness must be >= 1')
    if not (0.0 <= args.tail_cutoff_min_completed_ratio < 1.0):
        raise ValueError('tail_cutoff_min_completed_ratio must be in [0.0, 1.0)')
    if args.tail_cutoff_grace_sec < 0.0 or not math.isfinite(args.tail_cutoff_grace_sec):
        raise ValueError('tail_cutoff_grace_sec must be finite and >= 0')
    if args.tail_cutoff_max_wall_sec < 0.0 or not math.isfinite(args.tail_cutoff_max_wall_sec):
        raise ValueError('tail_cutoff_max_wall_sec must be finite and >= 0')
    task_selection(args)
    task_selection(args, True)
    sp_size = training_sp_size(args)
    if args.batch_size < world_ranks and args.pack_tokens <= 0 and sp_size == 1:
        raise ValueError('batch size below training rank count requires PACK_TOKENS>0 and rebalancing')
    if args.sampler_dp < 1 or len(sampler) % args.sampler_dp:
        raise ValueError('sampler GPU count must be divisible by sampler DP')
    args.train_concurrency_auto = args.concurrency == 'auto'
    if args.train_concurrency_auto:
        args.concurrency = estimate_train_concurrency(args)
    if args.eval_tp < 1 or (not args.eval_async and len(evaluation) % args.eval_tp):
        raise ValueError('evaluation GPU count must be divisible by positive eval_tp')
    for field in ('pack_tokens','head_chunks','warmup_steps','start_batch','think_budget','think_cost_free_tokens'):
        if getattr(args,field) < 0:
            raise ValueError(f'{field} must be nonnegative')
    if not math.isfinite(args.think_cost_cap) or args.think_cost_cap < 0:
        raise ValueError('think_cost_cap must be finite and nonnegative')
    if not 0 < args.warmup_lr_scale <= 1:
        raise ValueError('warmup LR scale must be in (0,1]')
    if args.think_budget and args.think_budget >= args.max_tokens:
        raise ValueError('think budget must leave generation space for the answer')
    if args.eval_every < 1:raise ValueError('eval_every must be positive')
    if args.save_every is not None and args.save_every < 0:raise ValueError('save_every must be nonnegative')
    if args.keep_best_checkpoints < 0:raise ValueError('keep_best_checkpoints must be nonnegative')
    if not (Path(args.model) / 'config.json').is_file():
        raise ValueError(f'local model config not found: {args.model}')
    if sp_size != 1:
        from arl.models.sequence_parallel import validate_model
        validate_model(json.loads((Path(args.model) / 'config.json').read_text()), world_ranks, sp_size)
    context_limits(args)
    from arl.models.prefill import engine_args as prefill_engine_args
    prefill_engine_args(args.prefill_tokens,args.prefill_batch_tokens)
    from arl.models.prefix_cache import engine_args as prefix_cache_engine_args
    prefix_cache_engine_args(args.enable_prefix_caching,args.mamba_cache_mode,
        json.loads((Path(args.model)/'config.json').read_text()))


def _effective_meta_harness(args, phase: str) -> str:
    from arl.harnesses.meta import normalize_meta_harness
    if phase == 'evaluate':
        return normalize_meta_harness(getattr(args, 'eval_meta_harness', 'none'))
    return normalize_meta_harness(getattr(args, 'meta_harness', ''))


def _stage_doc(phase: str, args, output, options: dict) -> dict:
    meta = _effective_meta_harness(args, phase)
    stage = {'env': 'coding.swe', 'harness': args.harness, 'model': 'policy',
             'split': 'train', 'output_dir': str(output), 'options': dict(options)}
    if meta:
        stage['meta_harness'] = meta
        stage['options'].update(
            meta_rounds=args.meta_rounds,
            meta_reward_gamma=args.meta_reward_gamma,
            meta_max_summary_chars=args.meta_max_summary_chars,
            meta_max_feedback_chars=args.meta_max_feedback_chars,
            meta_summary_reserve_tokens=args.meta_summary_reserve_tokens,
            meta_early_stop_on_pass=args.meta_early_stop_on_pass,
            meta_refill_on_early_stop=args.meta_refill_on_early_stop,
            meta_max_refills=args.meta_max_refills,
            meta_filter_zero_signal=args.meta_filter_zero_signal,
            meta_filter_r0_all_pass=args.meta_filter_r0_all_pass,
            meta_filter_all_fail=args.meta_filter_all_fail,
        )
    return stage


def configurations(args, run):
    train_selection, eval_selection = task_selection(args), task_selection(args, True)
    window, input_capacity = context_limits(args)
    train_concurrency = resolve_train_concurrency(args)
    common = dict(test_fraction=0,
        swe_endpoint=args.endpoint, swe_token_file=args.token_file, swe_ssh_host='',
        swe_command_timeout=180, swe_eval_timeout=1800, swe_proxy='http://10.0.134.70:10809',
        eval_max_concurrency=train_concurrency, env_max_turns=args.max_turns,
        max_tokens=args.max_tokens, sampling_max_model_len=window,
        sampling_prefill_tokens=args.prefill_tokens, sampling_prefill_batch_tokens=args.prefill_batch_tokens,
        enable_prefix_caching=args.enable_prefix_caching, mamba_cache_mode=args.mamba_cache_mode,
        prompt_budget_tokens=input_capacity,
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        enable_thinking=True, truncated_turn=args.truncated_turn,
        sampling_replay=args.sampling_replay, router_replay=args.router_replay,
        think_budget=args.think_budget, think_cost_lambda=args.think_cost_lambda,
        think_cost_free_tokens=args.think_cost_free_tokens,
        think_cost_cap=args.think_cost_cap,
        think_cost_correct_only=args.think_cost_correct_only,
        format_reward_weight=args.format_reward_weight,
        save_trajectories=args.save_trajectories, save_best_solutions=args.save_best_solutions)
    if args.reasoning_effort:
        common['reasoning_effort'] = args.reasoning_effort
    def config(phase, model, output, options):
        selection = train_selection if phase == 'train' else eval_selection
        ep = _endpoint_for(args, selection['dataset'], evaluation=(phase != 'train'))
        options = dict(train_set=str(run/selection['file']), task_limit=selection['count'], swe_endpoint=ep, **options)
        if phase == 'evaluate':
            for key in ('temperature', 'top_p', 'top_k'):
                override = getattr(args, f'eval_{key}')
                if override is not None:
                    options[key] = override
            if options.get('temperature', args.temperature) == 0:
                # Greedy evaluation has no sampling distribution to replay.
                options['sampling_replay'] = False
            # Expert routing is replayed during training updates, not evaluation.
            options['router_replay'] = False
            options['batch_size'] = eval_selection['count']
            options['eval_max_concurrency'] = args.eval_concurrency
            options['eval_task_concurrency'] = args.eval_task_concurrency
            # Keep evaluation trajectory saving independent of training's --no-save-trajectories.
            options['save_trajectories'] = args.eval_save_trajectories
        return {'version':1, 'name':'swe_first10_training_set_diagnostic',
                'models':{'policy':{'backend':'local','name':model}},
                phase:_stage_doc(phase, args, output, {**common, **options})}
    baseline = config('evaluate', args.model, run/'baseline', dict(group_size=args.eval_samples))
    train_opts = dict(batch_size=args.batch_size,group_size=args.group_size,
        extra_samples=args.extra_samples,
        num_epochs=args.epochs, shuffle_seed=args.shuffle_seed, learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps, warmup_lr_scale=args.warmup_lr_scale, grad_clip=.05, num_substeps=2,
        clip_low=.2, clip_high=.28, group_adv_std=False, whiten_advantages=True, whiten_std=False,
        length_weighted_baseline=False, eval_every=0, eval_at_start=False,
        save_every=(args.save_every if args.save_every is not None else (args.eval_every if args.eval_async else 0)),
        keep_best_checkpoints=args.keep_best_checkpoints,
        save_optimizer=args.save_optimizer, adv_estimator=args.adv_estimator,
        mask_positive_incorrect=args.mask_positive_incorrect, mask_negative_correct=args.mask_negative_correct,
        tail_extra_rollout=args.tail_extra_rollout,
        tail_extra_off_policy=args.tail_extra_off_policy,
        tail_extra_max_groups_per_node=args.tail_extra_max_groups_per_node,
        tail_extra_max_staleness=args.tail_extra_max_staleness,
        tail_cutoff_min_completed_ratio=args.tail_cutoff_min_completed_ratio,
        tail_cutoff_grace_sec=args.tail_cutoff_grace_sec,
        tail_cutoff_max_wall_sec=args.tail_cutoff_max_wall_sec,
        wandb_project='ARL' if args.wandb else None, wandb_name=run.name)
    if args.start_batch > 0:
        train_opts['start_batch'] = args.start_batch
    train = config('train', args.model, run/'train', train_opts)
    # The initial baseline is a separate evaluation, including when the launcher
    # receives eval_at_start=True. Keep internal evaluation off to avoid creating
    # a held-out split or starting a second evaluator on training GPUs.
    # Both evaluations use the same per-response limit and total model window.
    final = str(run/'train/checkpoints/final/policy')
    after = config('evaluate', final, run/'after', dict(group_size=args.eval_samples))
    return {'baseline':baseline, 'train':train, 'evaluate':after}


def _is_endpoint_failover_upgrade(old, new) -> bool:
    """Allow adding standby SWE master(s) to an existing run config without altering primary or experiment semantics."""
    if type(old) is not type(new):
        return False
    if isinstance(old, dict):
        if set(old) != set(new):
            return False
        for k in old:
            if k == 'swe_endpoint' and isinstance(old[k], str) and isinstance(new[k], str):
                old_eps = [e.strip().rstrip('/') for e in old[k].split(',') if e.strip()]
                new_eps = [e.strip().rstrip('/') for e in new[k].split(',') if e.strip()]
                if old_eps and new_eps[:len(old_eps)] == old_eps:
                    continue
                return False
            if not _is_endpoint_failover_upgrade(old[k], new[k]):
                return False
        return True
    if isinstance(old, list):
        return len(old) == len(new) and all(_is_endpoint_failover_upgrade(a, b) for a, b in zip(old, new))
    return old == new


def write_fixed(path, value, *, overwrite=False):
    if path.exists() and not overwrite:
        existing = json.loads(path.read_text())
        if existing == value:
            return
        if not _is_endpoint_failover_upgrade(existing, value):
            raise ValueError(f'existing configuration differs: {path}; choose a new run directory')
    from arl.experiments.artifacts import write_json
    write_json(path, value)


async def freeze_tasks(args, run):
    from arl.envs.coding.swe import _import_sweenv
    ce = _import_sweenv()
    backends: dict[str, object] = {}

    def get_backend(ep: str):
        if ep not in backends:
            backends[ep] = ce.DockerBackend(ce.BackendConfig(endpoint=ep, token_file=args.token_file))
        return backends[ep]

    overwrite = bool(getattr(args, 'overwrite', False))
    cache = {}
    selections = [task_selection(args), task_selection(args, True)]
    selection_endpoints = [
        _endpoint_for(args, selections[0]['dataset'], evaluation=False),
        _endpoint_for(args, selections[1]['dataset'], evaluation=True),
    ]
    frozen = {}
    rewrite_files: set[str] = set()
    try:
        for selection, ep in zip(selections, selection_endpoints):
            path = run/selection['file']
            if path.name in frozen:
                continue
            ids = selection['ids']
            loaded_existing = False
            if path.exists():
                rows = [json.loads(line) for line in path.read_text().splitlines() if line]
                actual_existing = [ce.SweTask.from_record(row).instance_id for row in rows]
                if (len(actual_existing) == selection['count'] and len(set(actual_existing)) == len(actual_existing)
                        and (ids is None or actual_existing == ids)):
                    loaded_existing = True
                elif not overwrite:
                    if len(actual_existing) != selection['count'] or len(set(actual_existing)) != len(actual_existing):
                        raise ValueError(f'expected {selection["count"]} unique tasks in {path.name}; got {len(actual_existing)}')
                    raise ValueError(f'frozen IDs differ from requested selection: {path}; choose a new run directory')
                else:
                    rewrite_files.add(path.name)
            if not loaded_existing:
                rpc_path = _dataset_rpc_path(selection['dataset'])
                key = (ep, rpc_path, 0 if ids is not None else selection['count'])
                if key not in cache:
                    cache[key] = await get_backend(ep).load_tasks(rpc_path, key[2])
                rows = cache[key]
                if ids is not None:
                    by_id = {}
                    for row in rows:
                        instance_id = ce.SweTask.from_record(row).instance_id
                        if instance_id in by_id:
                            raise ValueError(f'duplicate source instance ID: {instance_id}')
                        by_id[instance_id] = row
                    missing = [i for i in ids if i not in by_id]
                    if missing:
                        raise ValueError(f'instance IDs absent from {selection["dataset"]}: {missing}')
                    rows = [by_id[i] for i in ids]
            actual = [ce.SweTask.from_record(row).instance_id for row in rows]
            if len(actual) != selection['count'] or len(set(actual)) != len(actual):
                raise ValueError(f'expected {selection["count"]} unique tasks in {path.name}; got {len(actual)}')
            if ids is not None and actual != ids:
                raise ValueError(f'frozen IDs differ from requested selection: {path}; choose a new run directory')
            frozen[path.name] = actual
        train_ids, eval_ids = [frozen[x['file']] for x in selections]
        overlap = sorted(set(train_ids) & set(eval_ids))
        scope = ('training_set_diagnostic' if set(train_ids) == set(eval_ids) else
                 'held_out_evaluation' if not overlap else 'partially_overlapping_evaluation')
        # Validate selection identity before publishing any new records.
        manifest = dict(scope=scope, selections=selections, source_dataset=args.dataset,
            instance_ids=eval_ids, train_instance_ids=train_ids, evaluation_instance_ids=eval_ids,
            overlap_instance_ids=overlap, evaluation_split='train',
            note='Baseline and final use identical frozen evaluation tasks; inspect train/eval overlap.')
        old_path = run/'tasks.json'
        legacy_default = False
        if old_path.exists() and not overwrite:
            old = json.loads(old_path.read_text())
            legacy_default = ('selections' not in old and args.dataset == DATASET and
                              selections[0] == selections[1] and selections[0]['ids'] is None and
                              selections[0]['count'] == 10 and old.get('source_dataset') == args.dataset)
            if ((not legacy_default and old.get('selections') != selections) or
                old.get('train_instance_ids') != train_ids or old.get('evaluation_instance_ids') != eval_ids):
                raise ValueError('existing task selection differs; choose a new run directory')
        for selection, ep in zip(selections, selection_endpoints):
            path = run/selection['file']
            if not path.exists() or path.name in rewrite_files:
                rpc_path = _dataset_rpc_path(selection['dataset'])
                key = (ep, rpc_path, 0 if selection['ids'] is not None else selection['count'])
                by_id = {ce.SweTask.from_record(row).instance_id: row for row in cache[key]}
                tmp_path = path.with_suffix(path.suffix + '.tmp')
                tmp_path.unlink(missing_ok=True)
                with open(tmp_path,'x',encoding='utf-8',opener=lambda p,f:os.open(p,f,0o600)) as f:
                    for instance_id in frozen[path.name]:
                        f.write(json.dumps(by_id[instance_id],ensure_ascii=False)+'\n')
                tmp_path.replace(path)
        manifest['sha256'] = hashlib.sha256((run/'tasks.private.jsonl').read_bytes()).hexdigest()
        manifest['evaluation_sha256'] = hashlib.sha256((run/selections[1]['file']).read_bytes()).hexdigest()
        # Existing default first-10 runs retain their original immutable manifest.
        if old_path.exists() and legacy_default and not overwrite:
            if old.get('sha256') != manifest['sha256']:
                raise ValueError('frozen task records changed; choose a new run directory')
            manifest = old
        write_fixed(old_path,manifest,overwrite=overwrite)
        by_ep: dict[str, list[str]] = {}
        for ep, task_ids in ((selection_endpoints[0], train_ids), (selection_endpoints[1], eval_ids)):
            by_ep.setdefault(ep, []).extend(task_ids)
        for ep, ep_ids in by_ep.items():
            ready = await get_backend(ep).rpc('preflight', instance_ids=list(dict.fromkeys(ep_ids)))
            if not ready['ready']:
                raise RuntimeError(f"SWE images are not ready on {ep}: {ready.get('missing')}")
        print(json.dumps({'prepared':True,'train_tasks':train_ids,'evaluation_tasks':eval_ids,'images_ready':True},ensure_ascii=False),flush=True)
    finally:
        for b in backends.values():
            await b.close()


def runtime_env(args, train):
    mn = multinode_spec(args)
    env = os.environ.copy()
    for key in ('RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE','GROUP_RANK','ROLE_RANK','MASTER_ADDR','MASTER_PORT'):
        env.pop(key,None)
    train_gpus=','.join(gpu_ids(args.train_gpus));sampler_gpus=','.join(gpu_ids(args.sampler_gpus))
    eval_gpus=','.join(gpu_ids(args.eval_gpus or args.sampler_gpus))
    visible = train_gpus if args.colocate else train_gpus+','+sampler_gpus
    sp_size = training_sp_size(args) if train else 1
    headroom = env.get('KERNEL_RL_COLOCATE_HEADROOM_GB', '8')
    env.update(PYTHONPATH=str(ROOT), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        CUDA_VISIBLE_DEVICES=visible if train else eval_gpus,
        KERNEL_RL_SAMPLER_GPUS=sampler_gpus if train else eval_gpus,
        KERNEL_RL_SAMPLER_DP=str(args.sampler_dp if train else len(gpu_ids(eval_gpus))//args.eval_tp),
        KERNEL_RL_SAMPLING_GPU_UTIL=str(args.sampling_util if train else args.eval_util), KERNEL_RL_ZERO_OFFLOAD='optimizer',
        KERNEL_RL_SP_SIZE=str(sp_size), KERNEL_RL_SP16='1' if sp_size == 16 else '0',
        KERNEL_RL_MICRO_BSZ='1', KERNEL_RL_PACK_TOKENS=str(args.pack_tokens), KERNEL_RL_HEAD_CHUNKS=str(args.head_chunks),
        KERNEL_RL_REBALANCE='1', KERNEL_RL_COLOCATE='1' if train and args.colocate else '0',
        KERNEL_RL_COLOCATE_HEADROOM_GB=headroom, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        DEEPSPEED_TIMEOUT=env.get('DEEPSPEED_TIMEOUT', '90'), NCCL_DEBUG=env.get('NCCL_DEBUG', 'WARN'))
    if train and mn['nnodes'] > 1:
        if mn['socket_ifname']:
            env['GLOO_SOCKET_IFNAME'] = mn['socket_ifname']
            env['NCCL_SOCKET_IFNAME'] = mn['socket_ifname']
            env['TP_SOCKET_IFNAME'] = mn['socket_ifname']
        env.setdefault('RES_OPTIONS', 'timeout:1 attempts:2 single-request-reopen')
    if not train:
        env.setdefault('NCCL_SHM_DISABLE','1')
        env.setdefault('NCCL_P2P_LEVEL','SYS')
    overlay=getattr(args,'vllm_overlay',None)
    if overlay:
        env['PYTHONPATH']=str(overlay)+os.pathsep+str(ROOT)
    return env


def command(args, run, phase, *, node_rank=None):
    mn = multinode_spec(args)
    cmd = [sys.executable]
    nproc = len(gpu_ids(args.train_gpus))
    if phase == 'train' and mn['nnodes'] > 1:
        nr = mn['node_rank'] if node_rank is None else int(node_rank)
        cmd += [
            '-m', 'arl.distributed_run',
            f'--nnodes={mn["nnodes"]}',
            f'--node_rank={nr}',
            f'--nproc_per_node={nproc}',
            f'--master_addr={mn["master_addr"]}',
            f'--master_port={args.port}',
        ]
    elif phase=='train' and nproc>1:
        cmd += ['-m','torch.distributed.run',f'--nproc_per_node={nproc}',f'--master_port={args.port}']
    cmd += ['-m','arl.experiments',str(run/f'{phase}.json'),'--phase','train' if phase=='train' else 'evaluate']
    return cmd


_REMOTE_ENV_PREFIXES = ('KERNEL_RL_', 'VLLM_', 'TORCHINDUCTOR_', 'TRITON_', 'NCCL_', 'GLOO_', 'TP_SOCKET_', 'CPNCCL_')
_REMOTE_ENV_EXACT = (
    'PYTHONPATH', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'CUDA_VISIBLE_DEVICES',
    'PYTORCH_CUDA_ALLOC_CONF', 'DEEPSPEED_TIMEOUT', 'RES_OPTIONS', 'OMP_NUM_THREADS',
    'WANDB_API_KEY', 'WANDB_MODE', 'http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'no_proxy', 'NO_PROXY',
)


def _remote_env_export(env: dict[str, str], job_tag: str) -> list[str]:
    pairs = [f'ARL_MULTINODE_TAG={job_tag}']
    for k, v in sorted(env.items()):
        if k in _REMOTE_ENV_EXACT or k.startswith(_REMOTE_ENV_PREFIXES):
            pairs.append(f'{k}={v}')
    return pairs


def _launch_remote_node(target: str, ssh_port: int, cmd: list[str], env: dict[str, str],
                        log_path: Path, job_tag: str) -> tuple[subprocess.Popen, object]:
    env_args = _remote_env_export(env, job_tag)
    remote_cmd = (
        f'cd {shlex.quote(str(ROOT))} && '
        f'exec env ' + ' '.join(shlex.quote(p) for p in env_args) + ' ' +
        ' '.join(shlex.quote(c) for c in cmd)
    )
    ssh_cmd = [
        'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new',
        '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6',
        '-p', str(ssh_port), target, remote_cmd,
    ]
    log_file = log_path.open('a')
    proc = subprocess.Popen(
        ssh_cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
    )
    return proc, log_file


def _cleanup_remote_node(target: str, ssh_port: int, job_tag: str) -> None:
    kill_script = (
        f"for f in /proc/[0-9]*/environ; do "
        f"  grep -qz 'ARL_MULTINODE_TAG={job_tag}' \"$f\" 2>/dev/null || continue; "
        f"  pid=$(basename \"$(dirname \"$f\")\"); kill -TERM \"$pid\" 2>/dev/null || true; "
        f"done; sleep 2; "
        f"for f in /proc/[0-9]*/environ; do "
        f"  grep -qz 'ARL_MULTINODE_TAG={job_tag}' \"$f\" 2>/dev/null || continue; "
        f"  pid=$(basename \"$(dirname \"$f\")\"); kill -KILL \"$pid\" 2>/dev/null || true; "
        f"done"
    )
    try:
        subprocess.run(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-p', str(ssh_port), target, kill_script],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
        )
    except Exception:
        pass


def execute(args, run, phase):
    mn = multinode_spec(args)
    output = run/('after' if phase=='evaluate' else phase)
    overwrite = bool(getattr(args, 'overwrite', False))
    is_worker_rank = (phase == 'train' and mn['nnodes'] > 1 and mn['node_rank'] > 0)
    if output.exists() and not is_worker_rank:
        if overwrite:
            print(f'>>> overwrite: removing existing {output}', flush=True)
            shutil.rmtree(output)
        else:
            raise ValueError(f'{output} already exists; choose a new run directory or another --phase')
    if phase=='evaluate' and not (run/'train/checkpoints/final/policy/config.json').is_file():
        raise ValueError('final checkpoint is absent; finish the train phase first')
    env = runtime_env(args, phase == 'train')
    cmd = command(args, run, phase, node_rank=mn['node_rank'])
    remote_nodes = mn['nodes'][1:] if (phase == 'train' and len(mn['nodes']) > 1) else []
    job_tag = f'{run.name}_{os.getpid()}_{int(time.time())}'
    print(f'>>> {phase}: {cmd}',flush=True)
    if remote_nodes:
        print(
            f'>>> multi-node: nnodes={mn["nnodes"]} master={mn["master_addr"]}:{args.port} '
            f'ifname={mn["socket_ifname"] or "auto"} workers={[(h, p) for h, p in remote_nodes]}',
            flush=True,
        )
    log_path = run/(f'{phase}.node{mn["node_rank"]}.log' if mn['node_rank'] > 0 else f'{phase}.log')
    try:
        log = log_path.open('w' if (overwrite and not is_worker_rank) else 'a')
    except OSError as exc:
        logging.warning("Could not open %s: %s", log_path, exc)
        log = None
    remotes: list[tuple[int, str, int, subprocess.Popen, object, Path]] = []
    try:
        for nr, (target, ssh_port) in enumerate(remote_nodes, start=1):
            rcmd = command(args, run, phase, node_rank=nr)
            rlog = run / f'{phase}.node{nr}.log'
            print(f'>>> {phase} [node {nr} @ {target}:{ssh_port}]: log={rlog}', flush=True)
            rproc, rfh = _launch_remote_node(target, ssh_port, rcmd, env, rlog, job_tag)
            remotes.append((nr, target, ssh_port, rproc, rfh, rlog))
        proc = subprocess.Popen(cmd,cwd=ROOT,env=env,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
        stop_watch = threading.Event()
        remote_abort: list[tuple[int, str, int, Path]] = []

        def _watch_remotes() -> None:
            while not stop_watch.wait(1.0):
                if proc.poll() is not None:
                    return
                for nr, target, _, rproc, _, rlog in remotes:
                    rrc = rproc.poll()
                    if rrc is not None and rrc != 0:
                        remote_abort.append((nr, target, rrc, rlog))
                        print(f'>>> ERROR: node {nr} ({target}) exited with code {rrc}; aborting local rank 0 (see {rlog})', flush=True)
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                        except OSError:
                            pass
                        return

        watcher = threading.Thread(target=_watch_remotes, daemon=True, name='multinode-watch') if remotes else None
        if watcher is not None:
            watcher.start()
        try:
            console = True
            for line in proc.stdout:
                if console:
                    try:
                        print(line,end='',flush=True)
                    except OSError:
                        console = False
                if log is not None:
                    try:
                        log.write(line)
                        log.flush()
                    except OSError as exc:
                        logging.warning("Could not write %s: %s", log_path, exc)
                        try:
                            log.close()
                        except OSError:
                            pass
                        log = None
            rc0 = proc.wait()
            stop_watch.set()
            failed_remote = list(remote_abort)
            for nr, target, ssh_port, rproc, _, rlog in remotes:
                if (rc0 != 0 or remote_abort) and rproc.poll() is None:
                    _cleanup_remote_node(target, ssh_port, job_tag)
                rrc = rproc.wait()
                if rrc != 0 and not any(x[0] == nr for x in failed_remote):
                    failed_remote.append((nr, target, rrc, rlog))
            if failed_remote:
                nr, target, rrc, rlog = failed_remote[0]
                raise RuntimeError(f'{phase} failed on node {nr} ({target}) with exit code {rrc}; see {rlog}')
            if rc0:
                raise RuntimeError(f'{phase} failed with exit code {rc0}; see {log_path}')
        except BaseException:
            stop_watch.set()
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGINT)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            for _, target, ssh_port, rproc, _, _ in remotes:
                if rproc.poll() is None:
                    _cleanup_remote_node(target, ssh_port, job_tag)
                    try:
                        rproc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        rproc.kill(); rproc.wait()
            raise
    finally:
        for _, _, _, _, rfh, _ in remotes:
            try:
                rfh.close()
            except OSError:
                pass
        if log is not None:
            try:
                log.close()
            except OSError as exc:
                logging.warning("Could not close %s: %s", log_path, exc)


def evaluation_report(path, ids, samples):
    manifest=json.loads((path/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError(f'evaluation incomplete: {path}')
    rows=[]
    outcomes=path/'outcomes.jsonl'
    if outcomes.exists():
        rows=[json.loads(line) for line in outcomes.read_text().splitlines() if line]
    else:
        for file in sorted((path/'trajectories').glob('rank*.jsonl.gz')):
            with gzip.open(file,'rt') as f:rows.extend(json.loads(line) for line in f)
    if Counter(r['task'] for r in rows)!=Counter({i:samples for i in ids}):
        raise ValueError(f'evaluation task IDs/sample counts differ: {path}')
    scored=[r for r in rows if not r['dropped'] and not r['summary'].get('infra_error')]
    infra_errors = sum(1 for r in rows if r['dropped'] == 'infra_error' or r['summary'].get('infra_error'))
    # Legacy evaluations only recorded the environment reward.
    rewards=[r['shaped_reward'] for r in scored if 'shaped_reward' in r]
    passes = TaskPassCounts(samples)
    for row in scored:
        passes.record(row['task'], row['reward'], row.get('tid'))
    per_task={i:dict(attempts=samples,scored=passes.scored[i],resolved=passes.passed[i]) for i in ids}
    resolved = sum(passes.passed.values())
    return dict(attempts=len(rows),scored=len(scored),dropped=len(rows)-len(scored),infra_errors=infra_errors,
        reward_mean=sum(rewards)/len(scored) if scored and len(rewards)==len(scored) else None,
        resolved=resolved, resolved_rate=resolved/len(scored) if scored else None,
        mean_pass_at_1=passes.mean_pass_at_1(), pass_at_1_std=passes.pass_at_1_std(),
        tasks_solved_in_k=sum(v['resolved']>0 for v in per_task.values()),per_task=per_task)


def compare(args, run):
    manifest=json.loads((run/'tasks.json').read_text())
    ids=manifest.get('evaluation_instance_ids',manifest['instance_ids'])
    scope=manifest.get('scope','training_set_diagnostic')
    before_dir,after_dir=run/'baseline',run/'after'
    if args.eval_async:
        before_dir=Path(json.loads((run/'async_eval/done/base').read_text())['evaluation_dir'])
        final_result = json.loads((run/'async_eval/done/final').read_text())
        after_dir = Path(final_result['evaluation_dir'])
    before=evaluation_report(before_dir,ids,args.eval_samples)
    after=evaluation_report(after_dir,ids,args.eval_samples)
    weights = run/'train/checkpoints/final/policy'
    if args.eval_async and final_result.get('weights'):
        weights = Path(final_result['weights'])
    meta=json.loads((weights/'meta.json').read_text())
    updates=meta.get('policy_optimizer_steps')
    metrics_path=run/'train/metrics.jsonl'
    metrics = []
    if metrics_path.exists():
        for line in metrics_path.read_text().splitlines():
            if line.strip():
                try:
                    metrics.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    logging.warning('Skipping damaged training metric in %s: %s', metrics_path, exc)
    signal_batches=sum(m.get('ppo/n_active_tokens',0)>0 and m.get('ppo/grad_norm',0)>0 for m in metrics)
    diagnostics=dict(logged_batches=len(metrics),batches_with_active_tokens_and_nonzero_gradient=signal_batches,
        mean_zero_advantage_fraction=sum(m.get('ppo/adv_zero_frac',0) for m in metrics)/len(metrics) if metrics else None)
    valid=not before['dropped'] and not after['dropped'] and isinstance(updates,int) and updates>0 and signal_batches>0
    delta=after['resolved_rate']-before['resolved_rate'] if before['resolved_rate'] is not None and after['resolved_rate'] is not None else None
    assessment=('inconclusive_infra_or_no_effective_update' if not valid else
                'improved_on_training_tasks' if delta>0 else 'no_improvement_observed_on_training_tasks')
    if valid and scope != 'training_set_diagnostic':
        assessment='improved_on_evaluation_tasks' if delta>0 else 'no_improvement_observed_on_evaluation_tasks'
    result=dict(scope=scope,initial_model=args.model,harness=args.harness,
        tasks=ids,evaluation_samples_per_task=args.eval_samples,baseline=before,after=after,
        resolved_rate_delta=delta,policy_optimizer_steps=updates,training_diagnostics=diagnostics,assessment=assessment,
        note=manifest.get('note','Sampling variation and small set size limit conclusions.'),
        train_tasks=manifest.get('train_instance_ids',ids),overlap_instance_ids=manifest.get('overlap_instance_ids',ids))
    from arl.experiments.artifacts import write_json
    write_json(run/'comparison.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('baseline','after','tasks')},ensure_ascii=False,indent=2))
    print(f"Resolved: {before['resolved']}/{before['scored']} -> {after['resolved']}/{after['scored']}; report: {run/'comparison.json'}")
    return result


def main(argv=None):
    args=parser().parse_args(normalize_key_values(sys.argv[1:] if argv is None else argv))
    validate_args(args)
    run=resolve_run_dir(args)
    configs=configurations(args,run)
    from arl.experiments.config import from_dict
    from arl.experiments.runner import validate_plan
    for phase,config in configs.items():
        validate_plan(from_dict(config).plan('train' if phase=='train' else 'evaluate'))
    mn = multinode_spec(args)
    if args.check:
        n_local = len(gpu_ids(args.train_gpus))
        n_total = n_local * mn['nnodes']
        per_node_replicas = [
            gpu_ids(args.sampler_gpus)[i:i+len(gpu_ids(args.sampler_gpus))//args.sampler_dp]
            for i in range(0,len(gpu_ids(args.sampler_gpus)),len(gpu_ids(args.sampler_gpus))//args.sampler_dp)
        ]
        check_info = dict(validated=True,network_used=False,gpu_started=False,run_dir=str(run),
            nnodes=mn['nnodes'],node_rank=mn['node_rank'],master_addr=mn['master_addr'],
            nodes=[f'{h}:{p}' for h, p in mn['nodes']],socket_ifname=mn['socket_ifname'],
            training_ranks=n_total,training_ranks_per_node=n_local,
            training_gpus=args.train_gpus,sampler_gpus=args.sampler_gpus,
            sampler_dp=args.sampler_dp,sampler_dp_total=args.sampler_dp * (mn['nnodes'] if args.colocate else 1),
            sampler_tp=len(gpu_ids(args.sampler_gpus))//args.sampler_dp,
            sampler_replicas=per_node_replicas,
            training_tasks=task_selection(args)['count'],
            evaluation_tasks=task_selection(args,True)['count'],task_selections=[task_selection(args),task_selection(args,True)],
            epochs=args.epochs,train_group_size=args.group_size,eval_group_size=args.eval_samples,
            group_size=args.group_size,extra_samples=args.extra_samples,eval_samples=args.eval_samples,
            train_concurrency=args.concurrency,
            train_concurrency_auto=getattr(args, 'train_concurrency_auto', False),
            train_workspace_limit=-1 if args.concurrency == -1 else args.concurrency*n_total,
            eval_tp=args.eval_tp,eval_concurrency=args.eval_concurrency,eval_util=args.eval_util,
            eval_task_concurrency=args.eval_task_concurrency,
            model=args.model,harness=args.harness,
            max_model_len=context_limits(args)[0],input_capacity=context_limits(args)[1],
            eval_async=args.eval_async,eval_at_start=args.eval_at_start,
            wandb_project='ARL' if args.wandb else None,wandb_name=run.name,
            configurations=configs,
            training_runtime={k:v for k,v in runtime_env(args,True).items() if k in (
                'KERNEL_RL_SP_SIZE','KERNEL_RL_SP16','KERNEL_RL_DYNAMIC_SP','KERNEL_RL_SP_TIERS',
                'KERNEL_RL_SP_LOCAL_TOKENS','KERNEL_RL_DYNAMIC_HEAD_CHUNKS','KERNEL_RL_HEAD_CHUNK_TOKENS',
                'KERNEL_RL_PACK_TOKENS','KERNEL_RL_HEAD_CHUNKS','KERNEL_RL_COLOCATE','KERNEL_RL_SAMPLER_DP',
                'KERNEL_RL_ZERO3_REDUCE_BUCKET','KERNEL_RL_FREEZE_ROUTER','KERNEL_RL_FREEZE_SHARED_EXPERT',
                'GLOO_SOCKET_IFNAME','NCCL_SOCKET_IFNAME')},
            commands={p:command(args,run,p) for p in configs})
        if mn['nnodes'] > 1:
            check_info['node_commands'] = {f'node{nr}': command(args, run, 'train', node_rank=nr) for nr in range(mn['nnodes'])}
        print(json.dumps(check_info,ensure_ascii=False,indent=2))
        return
    if args.router_replay and args.phase!='compare':
        from arl.models.vllm_overlay import prepare_overlay
        args.vllm_overlay=prepare_overlay()
    is_worker_node = mn['nnodes'] > 1 and mn['node_rank'] > 0 and not mn['nodes']
    if is_worker_node:
        if args.run_dir is None:
            raise ValueError('manual worker launch (--node-rank > 0 without --nodes) requires explicit --run-dir matching node 0')
        # Wait for node 0 to finish writing train.json and frozen task files on shared storage.
        wait_sec = float(os.environ.get('ARL_WORKER_WAIT_SEC') or '300')
        required = [run / 'train.json']
        if args.phase != 'compare':
            required.extend([run / 'tasks.json', run / 'tasks.private.jsonl'])
        deadline = time.time() + wait_sec
        while not all(p.is_file() for p in required) and time.time() < deadline:
            time.sleep(1.0)
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise RuntimeError(f'worker node {mn["node_rank"]} timed out after {wait_sec:.0f}s waiting for {missing}')
        execute(args, run, 'train')
        return
    if args.run_dir is None:
        # Reserve with mkdir so concurrent launches cannot share the same version.
        run=resolve_run_dir(args,reserve=True)
        configs=configurations(args,run)
    overwrite = bool(getattr(args, 'overwrite', False))
    run.mkdir(parents=True,exist_ok=True)
    if getattr(args,'vllm_overlay',None):
        write_fixed(run/'vllm_overlay.json',json.loads((args.vllm_overlay/'overlay.json').read_text()),overwrite=overwrite)
    print('Run directory:',run,flush=True)
    print(f'W&B: project=ARL name={run.name}' if args.wandb else 'W&B disabled',flush=True)
    # Refuse identity/config changes before contacting the service or starting GPUs (unless --overwrite).
    for phase,config in configs.items():write_fixed(run/f'{phase}.json',config,overwrite=overwrite)
    if args.phase!='compare':asyncio.run(freeze_tasks(args,run))
    if args.eval_async and args.phase!='compare':
        from arl.experiments.async_swe_eval import publish_spec
        try:
            publish_spec(args,run,configs)
        except OSError as exc:
            from arl.utils.eval_io import storage_error
            if args.phase not in ('train', 'all') or not storage_error(exc):
                raise
            logging.warning("Could not publish async evaluation spec in %s: %s", run, exc)
        else:
            print(f'Evaluation machine: ./script/eval_swe10_async.sh add {run} SAMPLING_UTIL={args.eval_util} # TP={args.eval_tp} from spec',flush=True)
    if args.phase=='prepare':return
    if args.phase=='all':
        if args.eval_async:
            execute(args,run,'train')
            report = (run/'comparison.json' if args.eval_at_start else run/'async_eval/metrics.jsonl')
            print(f'Training finished; asynchronous evaluator will produce {report}',flush=True)
        else:
            if args.eval_at_start:
                execute(args,run,'baseline')
            execute(args,run,'train')
            execute(args,run,'evaluate')
            if args.eval_at_start:
                compare(args,run)
    elif args.phase=='compare':compare(args,run)
    elif args.eval_async and args.phase in ('baseline','evaluate'):
        print('Evaluation is queued through async_eval/spec.json; start the evaluator on the other machine.',flush=True)
    else:execute(args,run,args.phase)


if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,OSError) as exc:
        raise SystemExit(str(exc))
