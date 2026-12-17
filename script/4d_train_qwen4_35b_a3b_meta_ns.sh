#!/usr/bin/env bash
# One-click NodeSched (ns) launcher + per-node worker entrypoint for
# ARL SWE10 Qwen4-35B-A3B (/models/Qwen4-35B-A3B) NodeSched training with
# reflective meta-harness (default: harness=mini_swe_agent, meta_harness=reflective,
# 4 rounds, gamma=0.8; 1 node x 16 GPUs = 16 ranks, SAMPLER_DP=4 x TP=4/node, sp=8).
#
# Quick start (submit directly from your personal ASLLM container):
#   ./script/4d_train_qwen4_35b_a3b_meta_ns.sh
#
# Multi-node 2x16 GPUs:
#   NNODES=2 ./script/4d_train_qwen4_35b_a3b_meta_ns.sh
#
# Dry-run (print the exact `ns submit` command without submitting):
#   ./script/4d_train_qwen4_35b_a3b_meta_ns.sh --dry-run
#
# Offline validation (run `swe10.py --check` simulating 1x16 NodeSched env, no GPUs/network):
#   ./script/4d_train_qwen4_35b_a3b_meta_ns.sh --check
#
# Common overrides (env vars or trailing swe10 key=value overrides):
#   JOB_NAME=qwen4_35b_meta_exp1 PRIORITY=80 ./script/4d_train_qwen4_35b_a3b_meta_ns.sh
#   HARNESS=claude_code ./script/4d_train_qwen4_35b_a3b_meta_ns.sh
#   EVAL_META_HARNESS=none ./script/4d_train_qwen4_35b_a3b_meta_ns.sh meta_rounds=4 meta_reward_gamma=0.8
#   NNODES=4 GPUS_PER_NODE=16 ./script/4d_train_qwen4_35b_a3b_meta_ns.sh batch_size=64
#   ./script/4d_train_qwen4_35b_a3b_meta_ns.sh \
#     train_ids_file=/root/workspace/ARL/experiments/swe/remaining450_train_ids.txt
#
# Optional meta-harness knobs (env vars or trailing key=value overrides):
#   HARNESS                     Inner harness (default: mini_swe_agent; e.g. claude_code)
#   META_HARNESS                Outer meta-harness (default: reflective; none disables)
#   EVAL_META_HARNESS           Eval meta-harness override (default: none = plain inner harness; e.g. reflective)
#   META_ROUNDS                 Number of sequential solve rounds per trajectory (default: 4)
#   META_REWARD_GAMMA           Per-round incremental reward discount in (0, 1] (default: 0.8)
#   META_MAX_SUMMARY_CHARS      Hard char cap per reflection summary (default: 1200)
#   META_MAX_FEEDBACK_CHARS     Char cap for grade["rl_feedback"] fed to reflection (default: 4000)
#   META_SUMMARY_RESERVE_TOKENS Prompt token reserve before closing a round for reflection (default: 2048)
#   META_EARLY_STOP_ON_PASS     Stop group remaining rounds once a round passes (default: True)
#   META_REFILL_ON_EARLY_STOP   Refill tasks to accumulate batch_size*group_size*meta_rounds rounds (default: True)
#   META_MAX_REFILLS            Max replacement task draws per initial slot per batch (default: 1)
#   META_FILTER_ZERO_SIGNAL     Layer 3: exclude zero-adv groups from budget & training step (default: True)
#
# Optional NodeSched knobs (env vars):
#   JOB_NAME            Job name (default: qwen4_35b_a3b_meta_<MMDD_HHMMSS>)
#   NNODES              Number of nodes (default: 1)
#   GPUS_PER_NODE       GPUs per node (default: 16; matches SAMPLER_DP=4 x TP=4 & sp=8)
#   RUN_DIR             Shared EFS run directory (default: /root/workspace/ARL/runs/<JOB_NAME>)
#   PRIORITY            NodeSched priority 0..100 (>=80 triggers whole-node reservation)
#   STALL_TIMEOUT       Watchdog silence timeout in seconds (default: 0 = off)
#   FIRST_STEP_TIMEOUT  Startup progress timeout in seconds (default: 0 = off)
#   RETRIES             Auto-retry count on infra failure (default: 0; swe10 has no --resume)
#   EXCLUDE             Comma-separated hosts to exclude (e.g. 10.0.134.95)
#   LOG_DIR             Custom NodeSched log dir inside EFS
#   MAX_TIME            Estimated max minutes (<=60 enables Backfill)
set -euo pipefail

if [[ -n "${ARL_ROOT:-}" && -f "${ARL_ROOT}/script/swe10.py" ]]; then
  ROOT="$ARL_ROOT"
elif [[ -f "$(pwd)/script/swe10.py" ]]; then
  ROOT="$(pwd)"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

_add_no_proxy() {
  local host="${1:-}"
  [[ -n "$host" ]] || return 0
  local cur="${no_proxy:-${NO_PROXY:-localhost,127.0.0.1}}"
  case ",$cur," in
    *",$host,"*) ;;
    *) cur="${cur:+$cur,}$host" ;;
  esac
  export no_proxy="$cur"
  export NO_PROXY="$cur"
}

_url_host() {
  local raw="${1:-}"
  raw="${raw#*://}"
  raw="${raw%%/*}"
  raw="${raw%%:*}"
  printf '%s' "$raw"
}

_detect_nodesched_host() {
  local url="${NODESCHED_URL:-}"
  if [[ -z "$url" ]]; then
    local user="${NODESCHED_USER:-${RGT_USER:-${USER:-root}}}"
    for p in "/root/${user}/.nodesched/url" "/root/share/script/.nodesched_url"; do
      if [[ -f "$p" ]]; then
        url="$(tr -d ' \t\r\n' < "$p")"
        [[ -n "$url" ]] && break
      fi
    done
  fi
  url="${url:-http://10.0.134.70:9800}"
  _url_host "$url"
}

# ── Common RL runtime env defaults (matching 4d_train_qwen4_35b_a3b_multinode.sh) ──
export KERNEL_RL_ZERO3_REDUCE_BUCKET="${KERNEL_RL_ZERO3_REDUCE_BUCKET:-100000000}"
# Disable ZeRO-3 async prefetch under SP=8 to prevent PG0 (ZeRO-3) / PG1 (Ulysses SP)
# dual-communicator concurrent-stream deadlocks (seen in Job #103).
export KERNEL_RL_ZERO3_PREFETCH="${KERNEL_RL_ZERO3_PREFETCH:-0}"
export KERNEL_RL_FREEZE_ROUTER="${KERNEL_RL_FREEZE_ROUTER:-0}"
export KERNEL_RL_FREEZE_SHARED_EXPERT="${KERNEL_RL_FREEZE_SHARED_EXPERT:-1}"

TRAIN_ARGS=(
  "harness=${HARNESS:-mini_swe_agent}"
  "meta_harness=${META_HARNESS:-reflective}"
  "eval_meta_harness=${EVAL_META_HARNESS:-none}"
  "meta_rounds=${META_ROUNDS:-4}"
  "meta_reward_gamma=${META_REWARD_GAMMA:-0.8}"
  "meta_max_summary_chars=${META_MAX_SUMMARY_CHARS:-1200}"
  "meta_max_feedback_chars=${META_MAX_FEEDBACK_CHARS:-4000}"
  "meta_summary_reserve_tokens=${META_SUMMARY_RESERVE_TOKENS:-2048}"
  "meta_early_stop_on_pass=${META_EARLY_STOP_ON_PASS:-True}"
  "meta_refill_on_early_stop=${META_REFILL_ON_EARLY_STOP:-True}"
  "meta_max_refills=${META_MAX_REFILLS:-1}"
  "meta_filter_zero_signal=${META_FILTER_ZERO_SIGNAL:-True}"
  "meta_filter_r0_all_pass=${META_FILTER_R0_ALL_PASS:-True}"
  "meta_filter_all_fail=${META_FILTER_ALL_FAIL:-True}"
  "tail_extra_rollout=${TAIL_EXTRA_ROLLOUT:-True}"
  "tail_extra_off_policy=${TAIL_EXTRA_OFF_POLICY:-True}"
  "tail_extra_max_groups_per_node=${TAIL_EXTRA_MAX_GROUPS_PER_NODE:-1}"
  "tail_extra_max_staleness=${TAIL_EXTRA_MAX_STALENESS:-1}"
  "tail_cutoff_min_completed_ratio=${TAIL_CUTOFF_MIN_COMPLETED_RATIO:-0.95}"
  "tail_cutoff_grace_sec=${TAIL_CUTOFF_GRACE_SEC:-60}"
  "tail_cutoff_max_wall_sec=${TAIL_CUTOFF_MAX_WALL_SEC:-5400}"
  COLOCATE=1
  SAMPLING_UTIL=0.65
  SAMPLER_DP=4
  # 16 x hybrid cache block_size=576 for Qwen4-35B-A3B (vLLM 0.35+ with enable_hc_sp=True;
  # verified +32%..+34% prefill throughput at ~0.12 GiB KV overhead)
  prefill_tokens=9216
  prefill_batch_tokens=16384
  "overwrite=${OVERWRITE:-True}"
  enable_prefix_caching=True
  mamba_cache_mode=align
  sampling_replay=True
  router_replay=True
  batch_size=32
  train_group_size=6
  num_epochs=50
  extra_samples=2
  eval_group_size=3
  eval_tp=4
  # Note: max_turns applies per inner-harness round (override e.g. max_turns=80 on CLI if desired).
  max_turns=250
  max_tokens=10240
  max_model_len=262144
  PACK_TOKENS=32768
  HEAD_CHUNKS=8
  sp=8
  "train_concurrency=${TRAIN_CONCURRENCY:-auto}"
  eval_concurrency=-1
  adv_estimator=grpo
  think_budget=8192
  temperature=1
  top_p=0.95
  top_k=20
  eval_temperature=1.0
  eval_top_p=0.95
  eval_top_k=20
  warmup_steps=30
  warmup_lr_scale=0.5
  think_cost_lambda=-0.05
  think_cost_free_tokens=0
  "think_cost_cap=${THINK_COST_CAP:-0}"
  "think_cost_correct_only=${THINK_COST_CORRECT_ONLY:-False}"
  format_reward_weight=0.05
  mask_positive_incorrect=True
  mask_negative_correct=True
  save_optimizer=False
  save_trajectories=False
  save_best_solutions=False
  eval_at_start=False
  eval_async=True
  eval_every=5
  save_every=5
  keep_best_checkpoints=1
  "dataset=${TRAIN_DATASET:-rebench}"
  "train_ids_file=${TRAIN_IDS_FILE:-/root/workspace/ARL/experiments/swe/rebench_all_train_ids.txt}"
  "eval_dataset=${EVAL_DATASET:-/mnt/ai_data/benchmarks/swebench_verified/verified_test.jsonl}"
  "eval_ids_file=${EVAL_IDS_FILE:-/root/workspace/ARL/experiments/swe/swe_verified_hard50_eval_ids.txt}"
)

_ensure_container_deps() {
  # Temporary NodeSched ASLLM containers start from the base image; ensure ARL Python
  # wheels and the vLLM Qwen4Exp/Qwen4Moe patch are present before starting workers (idempotent).
  local missing=()
  python3 -c "import chz" 2>/dev/null || missing+=(chz)
  python3 -c "import platformdirs" 2>/dev/null || missing+=(platformdirs)
  python3 -c "import wandb" 2>/dev/null || missing+=("wandb==0.24.2")
  if (( ${#missing[@]} > 0 )) && [[ -d /root/share/script/rgt-wheels ]]; then
    echo "[nodesched-worker] installing missing wheels from /root/share/script/rgt-wheels: ${missing[*]}"
    python3 -m pip install --quiet --no-index --find-links /root/share/script/rgt-wheels "${missing[@]}"
  fi

  local patch_script="/root/share/script/vllm_qwen4_exp_patch/apply_patch.py"
  if python3 -c "import importlib.util, sys; sys.exit(0 if (importlib.util.find_spec('vllm_sail') or importlib.util.find_spec('vllm.config.engram')) else 1)" 2>/dev/null; then
    echo "[nodesched-worker] native vLLM 0.35+ / vllm_sail detected; skipping legacy vllm_qwen4_exp_patch"
  elif [[ -f "$patch_script" ]]; then
    echo "[nodesched-worker] verifying vLLM Qwen4Exp/Qwen4Moe patch..."
    python3 "$patch_script" --force --skip-smoke
  fi

  # Ensure acext BF16 E256 LUTs exist in ephemeral NodeSched containers (prevents 40-60% MoE regression).
  local lut_src="/root/share/script/vllm-sail-wheels/acext-luts-e256"
  if [[ -d "$lut_src" ]]; then
    local lut_dir
    lut_dir="$(python3 -c 'import acext, os; print(os.path.join(os.path.dirname(acext.__file__), "kunlun_config"))' 2>/dev/null || true)"
    if [[ -n "$lut_dir" && -d "$lut_dir" ]]; then
      if ! ls "$lut_dir"/*bf16_bf16_E256*.ini >/dev/null 2>&1; then
        if [[ -w "$lut_dir" ]]; then
          echo "[nodesched-worker] installing missing acext E256 BF16 LUTs into $lut_dir"
          cp -n "$lut_src"/*.ini "$lut_dir"/
        else
          local merged="/tmp/acext_kunlun_config_${NODESCHED_JOB_ID:-$$}"
          mkdir -p "$merged"
          cp -n "$lut_dir"/*.ini "$merged"/ 2>/dev/null || true
          cp -f "$lut_src"/*.ini "$merged"/
          export ACEXT_GEMM_CONFIG_DIR="$merged"
          echo "[nodesched-worker] $lut_dir read-only; using merged ACEXT_GEMM_CONFIG_DIR=$merged"
        fi
      fi
    fi
  fi
}

_run_worker() {
  cd "$ROOT"

  # Ensure internal SWE service (primary .70 + standby .90) and rendezvous master bypass any HTTP proxy.
  _add_no_proxy "10.0.134.70"
  _add_no_proxy "10.0.134.90"
  _add_no_proxy "${MASTER_ADDR:-}"

  # Keep node-local JIT caches on fast isolated /mnt/local_tmp, hydrated from shared EFS seed.
  if [[ -f "$ROOT/script/_ns_compile_cache.sh" ]]; then
    # shellcheck source=/dev/null
    source "$ROOT/script/_ns_compile_cache.sh"
  fi

  # Never trigger legacy SSH launch under NodeSched; use NNODES/NODE_RANK/MASTER_ADDR/MASTER_PORT.
  export NODES=""
  export VLLM_PLUGINS="${VLLM_PLUGINS:-ppu}"
  export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
  export VLLM_SAIL_MOE_BACKEND="${VLLM_SAIL_MOE_BACKEND:-acext}"
  local run_dir="${RUN_DIR:-$ROOT/runs/${NODESCHED_JOB_NAME:-qwen4_35b_meta_ns_${NODESCHED_JOB_ID:-manual}}}"
  local port="${MASTER_PORT:-29524}"

  echo "============================================================"
  echo "[nodesched-worker] job=${NODESCHED_JOB_ID:-local} name=${NODESCHED_JOB_NAME:-manual} host=${NODESCHED_HOST:-$(hostname)}"
  echo "[nodesched-worker] model=/models/Qwen4-35B-A3B rank=${NODE_RANK:-0}/${NNODES:-1} master=${MASTER_ADDR:-127.0.0.1}:${port}"
  echo "[nodesched-worker] gpus=${CUDA_VISIBLE_DEVICES:-${GPUS:-all}} ib=${NCCL_IB_HCA:-default} ifname=${NCCL_SOCKET_IFNAME:-bond0}"
  echo "[nodesched-worker] harness=${HARNESS:-mini_swe_agent} meta_harness=${META_HARNESS:-reflective} rounds=${META_ROUNDS:-4} gamma=${META_REWARD_GAMMA:-0.8}"
  echo "[nodesched-worker] run_dir=${run_dir}"
  echo "============================================================"

  _ensure_container_deps
  if declare -F ns_compile_cache_init >/dev/null 2>&1; then
    ns_compile_cache_init "$ROOT"
  fi

  exec "$ROOT/script/4d_train_qwen4_35b_a3b_multinode.sh" \
    --run-dir "$run_dir" \
    --port "$port" \
    "${TRAIN_ARGS[@]}" \
    "$@"
}

# ── Dispatch: worker mode vs submit mode ────────────────────────────────────
if [[ "${1:-}" == "--worker" ]]; then
  shift
  _run_worker "$@"
fi

DRY_RUN="${DRY_RUN:-0}"
CHECK_ONLY=0
EXTRA_ARGS=()
while (( $# > 0 )); do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      sed -n '2,50p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

JOB_NAME="${JOB_NAME:-qwen4_35b_a3b_meta_$(date +%m%d_%H%M%S)}"
NNODES="${NNODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-16}"
RUN_DIR="${RUN_DIR:-$ROOT/runs/${JOB_NAME}}"
STALL_TIMEOUT="${STALL_TIMEOUT:-0}"
FIRST_STEP_TIMEOUT="${FIRST_STEP_TIMEOUT:-0}"
RETRIES="${RETRIES:-0}"

if (( CHECK_ONLY == 1 )); then
  # Offline validation simulating NodeSched's NxG env without touching GPUs or network.
  gpu_list="$(seq -s, 0 $((GPUS_PER_NODE - 1)))"
  exec env \
    NODES="" \
    NODESCHED_JOB_ID="check" \
    NNODES="$NNODES" \
    NODE_RANK="0" \
    MASTER_ADDR="10.0.134.70" \
    MASTER_PORT="29524" \
    CUDA_VISIBLE_DEVICES="$gpu_list" \
    "$ROOT/script/4d_train_qwen4_35b_a3b_multinode.sh" \
    --check \
    --run-dir "$RUN_DIR" \
    --port 29524 \
    "${TRAIN_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
fi

NS_CMD=(
  ns submit
  -n "$JOB_NAME"
  -N "$NNODES"
  -g "$GPUS_PER_NODE"
  -w "$ROOT"
  -e "ARL_ROOT=$ROOT"
  -e "RUN_DIR=$RUN_DIR"
  -e "KERNEL_RL_ZERO3_REDUCE_BUCKET=$KERNEL_RL_ZERO3_REDUCE_BUCKET"
  -e "KERNEL_RL_ZERO3_PREFETCH=$KERNEL_RL_ZERO3_PREFETCH"
  -e "KERNEL_RL_FREEZE_ROUTER=$KERNEL_RL_FREEZE_ROUTER"
  -e "KERNEL_RL_FREEZE_SHARED_EXPERT=$KERNEL_RL_FREEZE_SHARED_EXPERT"
)

for opt_env in HARNESS META_HARNESS EVAL_META_HARNESS META_ROUNDS META_REWARD_GAMMA META_MAX_SUMMARY_CHARS META_MAX_FEEDBACK_CHARS META_SUMMARY_RESERVE_TOKENS META_EARLY_STOP_ON_PASS META_REFILL_ON_EARLY_STOP META_MAX_REFILLS META_FILTER_ZERO_SIGNAL META_FILTER_R0_ALL_PASS META_FILTER_ALL_FAIL TAIL_EXTRA_ROLLOUT TAIL_EXTRA_OFF_POLICY TAIL_EXTRA_MAX_GROUPS_PER_NODE TAIL_EXTRA_MAX_STALENESS TAIL_CUTOFF_MIN_COMPLETED_RATIO TAIL_CUTOFF_GRACE_SEC TAIL_CUTOFF_MAX_WALL_SEC OVERWRITE KERNEL_RL_GLOO_TIMEOUT_MIN KERNEL_RL_DYNAMIC_SP KERNEL_RL_SP_TIERS KERNEL_RL_SP_LOCAL_TOKENS KERNEL_RL_DYNAMIC_HEAD_CHUNKS KERNEL_RL_HEAD_CHUNK_TOKENS KERNEL_RL_ACTIVATION_OFFLOAD_TOKENS KERNEL_RL_MOE_CHUNK_TOKENS KERNEL_RL_ENGRAM_CONFIG KERNEL_RL_SPECULATIVE_CONFIG KERNEL_RL_MTP_TOKENS KERNEL_RL_PRESERVE_MTP KERNEL_RL_ENABLE_HC_SP KERNEL_RL_QSA_DECODE_OPT KERNEL_RL_COLOCATE_FLAT_IPC VLLM_SAIL_MOE_BACKEND VLLM_PLUGINS VLLM_USE_FLASHINFER_SAMPLER TRAIN_CONCURRENCY TRAIN_DATASET EVAL_DATASET TRAIN_IDS_FILE EVAL_IDS_FILE FORMAT_REWARD_WEIGHT WANDB_API_KEY WANDB_MODE ARL_WORKER_WAIT_SEC EFS_COMPILE_CACHE_ENABLE EFS_COMPILE_CACHE_DIR EFS_COMPILE_CACHE_TAG EFS_COMPILE_CACHE_SAVE; do
  if [[ -n "${!opt_env:-}" ]]; then
    NS_CMD+=(-e "${opt_env}=${!opt_env}")
  fi
done

[[ -n "${PRIORITY:-}" ]] && NS_CMD+=(-p "$PRIORITY")
[[ -n "${LOG_DIR:-}" ]] && NS_CMD+=(--log-dir "$LOG_DIR")
[[ -n "${MAX_TIME:-}" ]] && NS_CMD+=(--max-time "$MAX_TIME")
[[ -n "${EXCLUDE:-}" ]] && NS_CMD+=(--exclude "$EXCLUDE")
(( STALL_TIMEOUT > 0 )) && NS_CMD+=(--stall-timeout "$STALL_TIMEOUT")
(( FIRST_STEP_TIMEOUT > 0 )) && NS_CMD+=(--first-step-timeout "$FIRST_STEP_TIMEOUT")
(( RETRIES > 0 )) && NS_CMD+=(--retries "$RETRIES")

# Note: `ns submit` joins command tokens with spaces without re-quoting, so escape extra args.
WORKER_SCRIPT="$ROOT/script/4d_train_qwen4_35b_a3b_meta_ns.sh"
NS_CMD+=(-- bash "$WORKER_SCRIPT" --worker)
for arg in "${EXTRA_ARGS[@]}"; do
  NS_CMD+=("$(printf '%q' "$arg")")
done

if [[ "$DRY_RUN" == "1" ]]; then
  printf 'DRY-RUN command:\n  '
  printf '%q ' "${NS_CMD[@]}"
  printf '\n'
  exit 0
fi

# Prevent local HTTP proxy (e.g. `vpn` alias) from intercepting NodeSched controller calls.
_add_no_proxy "$(_detect_nodesched_host)"

echo "Submitting NodeSched job '${JOB_NAME}' (${NNODES}x${GPUS_PER_NODE} GPUs, run_dir=${RUN_DIR})..."
"${NS_CMD[@]}"

echo ""
echo "Useful commands:"
echo "  ns status ${JOB_NAME}"
echo "  ns logs ${JOB_NAME} -f"
echo "  ns logs ${JOB_NAME} -r 1 -f"
echo "  ns cancel ${JOB_NAME}"
