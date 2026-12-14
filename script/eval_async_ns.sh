#!/usr/bin/env bash
# Zero-GPU NodeSched (`ns`) async SWE evaluation launcher & worker entrypoint.
#
# Default mode is `watch`: runs a lightweight CPU-only watcher (0 GPUs!) in your
# personal container. Whenever a new checkpoint appears in `train/checkpoints.jsonl`,
# it automatically submits an on-demand `ns submit` evaluation job; NodeSched
# releases the GPUs immediately when that checkpoint finishes.
#
# Quick start:
#   # 1. Watch one or more runs (default mode, 0 GPUs locally; auto-starts background watcher)
#   ./script/eval_async_ns.sh <RUN_DIR_OR_NAME> [RUN2 ...]
#   ./script/eval_async_ns.sh watch <RUN_DIR_OR_NAME> [RUN2 ...]
#   ./script/eval_async_ns.sh '/root/workspace/ARL/runs/qwen38_*'
#
#   # Preview what would be submitted right now (no queue change, no ns submit):
#   ./script/eval_async_ns.sh watch --dry-run <RUN_DIR_OR_NAME>
#
#   # Run watcher in foreground (e.g. inside tmux):
#   ./script/eval_async_ns.sh watch --fg <RUN_DIR_OR_NAME>
#
#   # 2. Check status, logs, or manage the watch queue:
#   ./script/eval_async_ns.sh status
#   ./script/eval_async_ns.sh log
#   ./script/eval_async_ns.sh add <RUN_DIR_OR_NAME> [RUN2 ...]
#   ./script/eval_async_ns.sh rm <RUN_DIR_OR_NAME> [RUN2 ...]
#   ./script/eval_async_ns.sh skip <RUN_DIR_OR_NAME> <CKPT...>
#   ./script/eval_async_ns.sh unskip <RUN_DIR_OR_NAME> <CKPT...>
#   ./script/eval_async_ns.sh redo <RUN_DIR_OR_NAME> <CKPT...|all>
#   ./script/eval_async_ns.sh stop          # stop local watcher (ns jobs keep running)
#   ./script/eval_async_ns.sh start|restart
#
#   # 3. Manually submit a single checkpoint directly via `ns submit` (`once`):
#   ./script/eval_async_ns.sh once <RUN_DIR_OR_NAME> <CKPT>
#   ./script/eval_async_ns.sh once <RUN_DIR_OR_NAME> 10 --wait-ckpt
#   ./script/eval_async_ns.sh once <RUN_DIR_OR_NAME> final --after-ok <TRAIN_JOB>
#
# Common options (CLI flags or env vars):
#   -g, --gpus N          GPUs per eval ns job (default: spec.sampler_tp, e.g. 8 for Qwen3.8; env: NGPUS)
#   --util FLOAT          vLLM GPU memory utilization (default: 0.85; env: EVAL_UTIL)
#   --tp N                Override sampler TP (default: from spec.json; env: EVAL_TP)
#   --dp N                Override sampler DP (mutually exclusive with --tp; env: SAMPLER_DP)
#   --max-concurrent N    (watch) Max concurrent ns eval jobs total (default: 2; env: MAX_CONCURRENT)
#   --max-per-run N       (watch) Max concurrent ns eval jobs per run (default: 1; env: MAX_PER_RUN)
#   --poll SEC            (watch) Poll interval in seconds (default: 20; env: POLL)
#   --retries N           (watch) Max eval attempts per checkpoint (default: 2; env: RETRIES)
#   --ns-retries N        (watch/once) NodeSched --retries for infra failure (default: 0)
#   --fg                  (watch/start/restart) Run watcher in foreground
#   --dry-run             Preview ns submit commands without submitting
#   -p, --priority N      NodeSched priority 0..100 (env: PRIORITY)
#   --max-time MIN        NodeSched --max-time in minutes (<=60 enables Backfill; env: MAX_TIME)
#   --exclude H1,H2       NodeSched --exclude hosts (env: EXCLUDE)
#   --log-dir DIR         NodeSched --log-dir inside EFS (env: LOG_DIR)
#   --stall-timeout SEC   NodeSched --stall-timeout (default: 0 = off; env: STALL_TIMEOUT)
#   -n, --name NAME       (once) Custom NodeSched job name (env: JOB_NAME)
#   --wait-ckpt           (once) Auto-add --dep-file waiting for checkpoints/<CKPT>/policy/config.json
#   --after-ok JOB        (once) NodeSched --after-ok dependency
#   --dep-file PATH       (once) NodeSched --dep-file dependency
set -euo pipefail

if [[ -n "${ARL_ROOT:-}" && -f "${ARL_ROOT}/arl/experiments/async_swe_eval.py" ]]; then
  ROOT="$ARL_ROOT"
elif [[ -f "$(pwd)/arl/experiments/async_swe_eval.py" ]]; then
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

_normalize_ckpt() {
  local raw="$1"
  if [[ "$raw" =~ ^[0-9]+$ ]]; then
    printf '%06d' "$((10#$raw))"
  else
    printf '%s' "$raw"
  fi
}

_resolve_run_dir() {
  local raw="$1"
  local allow_missing="${2:-0}"
  if [[ -d "$raw" ]]; then
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$raw"
    return 0
  fi
  if [[ -d "$ROOT/runs/$raw" ]]; then
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$ROOT/runs/$raw"
    return 0
  fi
  if [[ "$allow_missing" == "1" ]]; then
    if [[ "$raw" == */* ]]; then
      python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$raw"
    else
      printf '%s\n' "$ROOT/runs/$raw"
    fi
    return 0
  fi
  echo "ERROR: run directory not found: $raw (also checked $ROOT/runs/$raw)" >&2
  return 1
}

_read_spec_tp() {
  local run_dir="$1"
  local spec="$run_dir/async_eval/spec.json"
  if [[ ! -f "$spec" ]]; then
    return 1
  fi
  python3 - "$spec" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
tp = data.get("sampler_tp")
if isinstance(tp, int) and not isinstance(tp, bool) and tp >= 1:
    print(tp)
else:
    sys.exit(1)
PY
}

_sanitize_job_name() {
  local raw="$1"
  raw="$(printf '%s' "$raw" | tr -c 'A-Za-z0-9_.-' '_' | sed 's/^[_.-]*//; s/[_.-]*$//')"
  printf '%.60s' "${raw:-swe_eval}"
}

_ensure_container_deps() {
  # Temporary NodeSched ASLLM containers start from the base image; ensure ARL Python
  # wheels and the vLLM Qwen4Exp patch are present before starting evaluation (idempotent).
  local missing=()
  python3 -c "import chz" 2>/dev/null || missing+=(chz)
  python3 -c "import platformdirs" 2>/dev/null || missing+=(platformdirs)
  python3 -c "import wandb" 2>/dev/null || missing+=("wandb==0.24.2")
  if (( ${#missing[@]} > 0 )) && [[ -d /root/share/script/rgt-wheels ]]; then
    echo "[nodesched-eval] installing missing wheels from /root/share/script/rgt-wheels: ${missing[*]}"
    python3 -m pip install --quiet --no-index --find-links /root/share/script/rgt-wheels "${missing[@]}"
  fi

  local patch_script="/root/share/script/vllm_qwen4_exp_patch/apply_patch.py"
  if python3 -c "import importlib.util, sys; sys.exit(0 if (importlib.util.find_spec('vllm_sail') or importlib.util.find_spec('vllm.config.engram')) else 1)" 2>/dev/null; then
    echo "[nodesched-eval] native vLLM 0.35+ / vllm_sail detected; skipping legacy vllm_qwen4_exp_patch"
  elif [[ -f "$patch_script" ]]; then
    echo "[nodesched-eval] verifying vLLM Qwen4Exp patch..."
    python3 "$patch_script" --force --skip-smoke
  fi

  local lut_src="/root/share/script/vllm-sail-wheels/acext-luts-e256"
  if [[ -d "$lut_src" ]]; then
    local lut_dir
    lut_dir="$(python3 -c 'import acext, os; print(os.path.join(os.path.dirname(acext.__file__), "kunlun_config"))' 2>/dev/null || true)"
    if [[ -n "$lut_dir" && -d "$lut_dir" ]]; then
      if ! ls "$lut_dir"/*bf16_bf16_E256*.ini >/dev/null 2>&1; then
        if [[ -w "$lut_dir" ]]; then
          echo "[nodesched-eval] installing missing acext E256 BF16 LUTs into $lut_dir"
          cp -n "$lut_src"/*.ini "$lut_dir"/
        else
          local merged="/tmp/acext_kunlun_config_${NODESCHED_JOB_ID:-$$}"
          mkdir -p "$merged"
          cp -n "$lut_dir"/*.ini "$merged"/ 2>/dev/null || true
          cp -f "$lut_src"/*.ini "$merged"/
          export ACEXT_GEMM_CONFIG_DIR="$merged"
          echo "[nodesched-eval] $lut_dir read-only; using merged ACEXT_GEMM_CONFIG_DIR=$merged"
        fi
      fi
    fi
  fi
}

_setup_worker_caches() {
  if [[ -f "$ROOT/script/_ns_compile_cache.sh" ]]; then
    # shellcheck source=/dev/null
    source "$ROOT/script/_ns_compile_cache.sh"
    ns_compile_cache_init "$ROOT"
    return 0
  fi
  if [[ -d /mnt/local_tmp && -w /mnt/local_tmp ]]; then
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/mnt/local_tmp/arl_triton_cache}"
    export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/mnt/local_tmp/arl_inductor_cache}"
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/mnt/local_tmp/arl_vllm_cache}"
  else
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/arl_triton_cache}"
    export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/arl_inductor_cache}"
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/arl_vllm_cache}"
  fi
  mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
}

_detect_worker_gpus() {
  local assigned="${GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
  python3 - "$assigned" <<'PY'
import subprocess, sys
assigned = [g.strip() for g in sys.argv[1].split(",") if g.strip()]
try:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    visible = [x.strip() for x in out.splitlines() if x.strip()]
except Exception:
    visible = []
if assigned and (not visible or all(g in visible for g in assigned)):
    print(",".join(assigned))
elif visible:
    print(",".join(visible))
elif assigned:
    print(",".join(assigned))
else:
    sys.exit("ERROR: no GPUs detected in GPUS / CUDA_VISIBLE_DEVICES / nvidia-smi")
PY
}

_worker_once() {
  local run_dir="$1"
  local ckpt="$2"
  cd "$ROOT"

  local worker_gpus
  worker_gpus="$(_detect_worker_gpus)"
  local ng
  ng="$(echo "$worker_gpus" | tr ',' '\n' | wc -l | tr -d ' ')"

  local tp="${EVAL_TP:-}"
  local dp="${SAMPLER_DP:-}"
  if [[ -n "$tp" && -n "$dp" ]]; then
    echo "ERROR: specify either EVAL_TP or SAMPLER_DP, not both" >&2
    exit 2
  fi
  if [[ -z "$dp" ]]; then
    if [[ -z "$tp" ]]; then
      tp="$(_read_spec_tp "$run_dir" 2>/dev/null || echo 4)"
    fi
    if (( tp < 1 || ng % tp != 0 )); then
      echo "ERROR: allocated NGPUS=${ng} is not divisible by sampler_tp=${tp} (run=${run_dir})" >&2
      exit 2
    fi
    dp=$((ng / tp))
  else
    if (( dp < 1 || ng % dp != 0 )); then
      echo "ERROR: allocated NGPUS=${ng} is not divisible by SAMPLER_DP=${dp}" >&2
      exit 2
    fi
    tp=$((ng / dp))
  fi

  local util="${EVAL_UTIL:-0.85}"
  echo "============================================================"
  echo "[nodesched-eval] job=${NODESCHED_JOB_ID:-local} name=${NODESCHED_JOB_NAME:-manual} host=${NODESCHED_HOST:-$(hostname)}"
  echo "[nodesched-eval] run_dir=${run_dir} ckpt=${ckpt}"
  echo "[nodesched-eval] gpus=${worker_gpus} (NG=${ng}, DP=${dp} x TP=${tp}, util=${util})"
  echo "============================================================"

  _ensure_container_deps
  _setup_worker_caches

  if [[ "$ckpt" != "base" ]]; then
    local wait_sec="${CKPT_WAIT_SEC:-60}"
    python3 - "$run_dir" "$ckpt" "$wait_sec" <<'PY'
import sys, time
from pathlib import Path
from arl.utils.eval_io import published_checkpoints

run_dir, ckpt, wait_sec = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
idx = run_dir / "train" / "checkpoints.jsonl"
deadline = time.monotonic() + wait_sec
while True:
    if ckpt in published_checkpoints(idx):
        break
    if time.monotonic() >= deadline:
        sys.exit(f"ERROR: checkpoint {ckpt!r} not found in {idx} after {wait_sec}s")
    time.sleep(2)
PY
  fi

  # Align child environment with arl.experiments.eval_service.child_env().
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
  unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK MASTER_ADDR MASTER_PORT
  export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export CUDA_VISIBLE_DEVICES="$worker_gpus"
  export KERNEL_RL_SAMPLER_GPUS="$worker_gpus"
  export KERNEL_RL_SAMPLER_DP="$dp"
  export KERNEL_RL_SAMPLING_GPU_UTIL="$util"
  export KERNEL_RL_COLOCATE=0
  export NO_PROXY="127.0.0.1,localhost,10.0.134.70,10.0.134.90"
  export no_proxy="127.0.0.1,localhost,10.0.134.70,10.0.134.90"
  export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
  export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
  export VLLM_PLUGINS="${VLLM_PLUGINS:-ppu}"
  export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
  export VLLM_SAIL_MOE_BACKEND="${VLLM_SAIL_MOE_BACKEND:-acext}"
  export VLLM_PPU_MOE_BACKEND="${VLLM_PPU_MOE_BACKEND:-acext}"
  export VLLM_PLE_CPU_OFFLOAD="${VLLM_PLE_CPU_OFFLOAD:-1}"
  export TORCHINDUCTOR_SHAPE_PADDING="${TORCHINDUCTOR_SHAPE_PADDING:-0}"

  exec python3 -u -m arl.experiments.async_swe_eval "$run_dir" "$ckpt"
}

# ── Internal worker dispatch (executed inside NodeSched eval job container) ──
if [[ "${1:-}" == "--worker-once" ]]; then
  shift
  _worker_once "$@"
fi

_usage() {
  sed -n '2,56p' "$0" | sed 's/^# \{0,1\}//'
}

if (( $# == 0 )); then
  _usage
  exit 0
fi

# ── Determine subcommand (default: watch) ───────────────────────────────────
CMD=""
case "$1" in
  -h|--help)
    _usage
    exit 0
    ;;
  watch|once|add|rm|skip|unskip|redo|status|log|logs|start|stop|restart)
    CMD="$1"
    shift
    [[ "$CMD" == "logs" ]] && CMD="log"
    ;;
  *)
    CMD="watch"
    ;;
esac

# ── Parse options and positional args ───────────────────────────────────────
DRY_RUN="${DRY_RUN:-0}"
FG=0
NO_START=0
WAIT_CKPT=0
NGPUS="${NGPUS:-}"
JOB_NAME="${JOB_NAME:-}"
EVAL_UTIL="${EVAL_UTIL:-0.85}"
EVAL_TP="${EVAL_TP:-}"
SAMPLER_DP="${SAMPLER_DP:-}"
AFTER_OK="${AFTER_OK:-}"
DEP_FILE="${DEP_FILE:-}"
PRIORITY="${PRIORITY:-}"
MAX_TIME="${MAX_TIME:-}"
EXCLUDE="${EXCLUDE:-}"
LOG_DIR="${LOG_DIR:-}"
RETRIES="${RETRIES:-}"
NS_RETRIES="${NS_RETRIES:-0}"
STALL_TIMEOUT="${STALL_TIMEOUT:-0}"
POLL="${POLL:-20}"
MAX_CONCURRENT="${MAX_CONCURRENT:-2}"
MAX_PER_RUN="${MAX_PER_RUN:-1}"
POSITIONAL=()

while (( $# > 0 )); do
  case "$1" in
    -h|--help)
      _usage
      exit 0
      ;;
    --dry-run)        DRY_RUN=1; shift ;;
    --fg)             FG=1; shift ;;
    --no-start)       NO_START=1; shift ;;
    --wait-ckpt)      WAIT_CKPT=1; shift ;;
    -g|--gpus)        NGPUS="$2"; shift 2 ;;
    -n|--name)        JOB_NAME="$2"; shift 2 ;;
    --util)           EVAL_UTIL="$2"; shift 2 ;;
    --tp)             EVAL_TP="$2"; shift 2 ;;
    --dp)             SAMPLER_DP="$2"; shift 2 ;;
    --after-ok)       AFTER_OK="$2"; shift 2 ;;
    --dep-file)       DEP_FILE="$2"; shift 2 ;;
    -p|--priority)    PRIORITY="$2"; shift 2 ;;
    --max-time)       MAX_TIME="$2"; shift 2 ;;
    --exclude)        EXCLUDE="$2"; shift 2 ;;
    --log-dir)        LOG_DIR="$2"; shift 2 ;;
    --retries)        RETRIES="$2"; shift 2 ;;
    --ns-retries)     NS_RETRIES="$2"; shift 2 ;;
    --stall-timeout)  STALL_TIMEOUT="$2"; shift 2 ;;
    --poll)           POLL="$2"; shift 2 ;;
    --max-concurrent) MAX_CONCURRENT="$2"; shift 2 ;;
    --max-per-run)    MAX_PER_RUN="$2"; shift 2 ;;
    *)                POSITIONAL+=("$1"); shift ;;
  esac
done

if [[ -n "$EVAL_TP" && -n "$SAMPLER_DP" ]]; then
  echo "ERROR: specify either --tp or --dp, not both" >&2
  exit 2
fi

# ── Default mode: zero-GPU watch dispatcher & queue management ──────────────
if [[ "$CMD" != "once" ]]; then
  # Friendly hint if user typed `<script> <RUN> <CKPT>` intending `once`.
  if [[ "$CMD" == "watch" && ${#POSITIONAL[@]} -eq 2 ]]; then
    second="${POSITIONAL[1]}"
    if [[ ! -d "$second" && ! -d "$ROOT/runs/$second" && "$second" != *[\*\?\[]* ]] \
       && [[ "$second" == "base" || "$second" == "final" || "$second" =~ ^[0-9]+$ ]]; then
      echo "ERROR: '$second' looks like a checkpoint name. To evaluate a single checkpoint, run:" >&2
      echo "  $0 once ${POSITIONAL[0]} $second" >&2
      exit 2
    fi
  fi

  WATCH_ARGS=(
    "$CMD"
    --util "$EVAL_UTIL"
    --poll "$POLL"
    --retries "${RETRIES:-2}"
    --max-concurrent "$MAX_CONCURRENT"
    --max-per-run "$MAX_PER_RUN"
    --ns-retries "$NS_RETRIES"
    --stall-timeout "$STALL_TIMEOUT"
  )
  (( DRY_RUN == 1 )) && WATCH_ARGS+=(--dry-run)
  (( FG == 1 )) && WATCH_ARGS+=(--fg)
  (( NO_START == 1 )) && WATCH_ARGS+=(--no-start)
  [[ -n "$NGPUS" ]] && WATCH_ARGS+=(--ngpus "$NGPUS")
  [[ -n "$EVAL_TP" ]] && WATCH_ARGS+=(--sampler-tp "$EVAL_TP")
  [[ -n "$SAMPLER_DP" ]] && WATCH_ARGS+=(--sampler-dp "$SAMPLER_DP")
  [[ -n "$PRIORITY" ]] && WATCH_ARGS+=(--priority "$PRIORITY")
  [[ -n "$MAX_TIME" ]] && WATCH_ARGS+=(--max-time "$MAX_TIME")
  [[ -n "$EXCLUDE" ]] && WATCH_ARGS+=(--exclude "$EXCLUDE")
  [[ -n "$LOG_DIR" ]] && WATCH_ARGS+=(--log-dir "$LOG_DIR")
  WATCH_ARGS+=("${POSITIONAL[@]}")

  export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
  exec python3 -m arl.experiments.eval_ns_watch "${WATCH_ARGS[@]}"
fi

# ── Explicit single-checkpoint submission (`once`) ──────────────────────────
if (( ${#POSITIONAL[@]} != 2 )); then
  echo "Usage: $0 once <RUN_DIR_OR_NAME> <CKPT> [options...]" >&2
  exit 2
fi

allow_missing=0
if (( WAIT_CKPT == 1 )) || [[ -n "$AFTER_OK" || -n "$DEP_FILE" ]]; then
  allow_missing=1
fi
RUN_DIR="$(_resolve_run_dir "${POSITIONAL[0]}" "$allow_missing")"
CKPT="$(_normalize_ckpt "${POSITIONAL[1]}")"
RUN_NAME="$(basename "$RUN_DIR")"

if (( WAIT_CKPT == 1 )); then
  if [[ -n "$DEP_FILE" ]]; then
    echo "ERROR: --wait-ckpt and --dep-file cannot be used together" >&2
    exit 2
  fi
  if [[ "$CKPT" == "base" ]]; then
    DEP_FILE="$RUN_DIR/async_eval/spec.json"
  else
    DEP_FILE="$RUN_DIR/train/checkpoints/${CKPT}/policy/config.json"
  fi
fi

SPEC_TP=""
if SPEC_TP="$(_read_spec_tp "$RUN_DIR" 2>/dev/null)"; then
  :
else
  SPEC_TP=""
fi

EFFECTIVE_TP="${EVAL_TP:-$SPEC_TP}"
if [[ -z "$NGPUS" ]]; then
  if [[ -n "$EFFECTIVE_TP" ]]; then
    NGPUS="$EFFECTIVE_TP"
  else
    NGPUS=8
    echo "[eval_ns] note: ${RUN_DIR}/async_eval/spec.json not found yet; defaulting to NGPUS=${NGPUS} (override with -g)"
  fi
fi

if [[ -n "$EFFECTIVE_TP" ]] && (( NGPUS % EFFECTIVE_TP != 0 )); then
  echo "ERROR: -g/--gpus=${NGPUS} must be a multiple of sampler_tp=${EFFECTIVE_TP} (from ${RUN_DIR}/async_eval/spec.json)" >&2
  exit 2
fi
if [[ -n "$SAMPLER_DP" ]] && (( NGPUS % SAMPLER_DP != 0 )); then
  echo "ERROR: -g/--gpus=${NGPUS} must be a multiple of --dp=${SAMPLER_DP}" >&2
  exit 2
fi

if [[ -z "$JOB_NAME" ]]; then
  JOB_NAME="$(_sanitize_job_name "eval_${RUN_NAME}_${CKPT}")"
fi

WORKER_SCRIPT="$ROOT/script/eval_async_ns.sh"
NS_CMD=(
  ns submit
  -n "$JOB_NAME"
  -N 1
  -g "$NGPUS"
  -w "$ROOT"
  -e "ARL_ROOT=$ROOT"
  -e "ARL_EVAL_RUN=$RUN_DIR"
  -e "ARL_EVAL_CKPT=$CKPT"
  -e "EVAL_UTIL=$EVAL_UTIL"
)
[[ -n "$EVAL_TP" ]] && NS_CMD+=(-e "EVAL_TP=$EVAL_TP")
[[ -n "$SAMPLER_DP" ]] && NS_CMD+=(-e "SAMPLER_DP=$SAMPLER_DP")
for opt_env in WANDB_API_KEY WANDB_MODE KERNEL_RL_WANDB_PROXY SWE_EVAL_TOKEN_FILE ARL_EVAL_INFRA_RETRY_PERCENT ARL_EVAL_TRAJ_RETRIES CKPT_WAIT_SEC KERNEL_RL_ENGRAM_CONFIG KERNEL_RL_SPECULATIVE_CONFIG KERNEL_RL_MTP_TOKENS EFS_COMPILE_CACHE_ENABLE EFS_COMPILE_CACHE_DIR EFS_COMPILE_CACHE_TAG EFS_COMPILE_CACHE_SAVE; do
  if [[ -n "${!opt_env:-}" ]]; then
    NS_CMD+=(-e "${opt_env}=${!opt_env}")
  fi
done
[[ -n "$AFTER_OK" ]] && NS_CMD+=(--after-ok "$AFTER_OK")
[[ -n "$DEP_FILE" ]] && NS_CMD+=(--dep-file "$DEP_FILE")
[[ -n "$PRIORITY" ]] && NS_CMD+=(-p "$PRIORITY")
[[ -n "$LOG_DIR" ]] && NS_CMD+=(--log-dir "$LOG_DIR")
[[ -n "$MAX_TIME" ]] && NS_CMD+=(--max-time "$MAX_TIME")
[[ -n "$EXCLUDE" ]] && NS_CMD+=(--exclude "$EXCLUDE")
ONCE_RETRIES="${RETRIES:-$NS_RETRIES}"
[[ -n "$ONCE_RETRIES" && "$ONCE_RETRIES" != "0" ]] && NS_CMD+=(--retries "$ONCE_RETRIES")
(( STALL_TIMEOUT > 0 )) && NS_CMD+=(--stall-timeout "$STALL_TIMEOUT")

NS_CMD+=(
  -- bash "$WORKER_SCRIPT" --worker-once
  "$(printf '%q' "$RUN_DIR")"
  "$(printf '%q' "$CKPT")"
)

if [[ "$DRY_RUN" == "1" ]]; then
  printf 'DRY-RUN command:\n  '
  printf '%q ' "${NS_CMD[@]}"
  printf '\n'
  exit 0
fi

_add_no_proxy "$(_detect_nodesched_host)"
echo "Submitting async eval job '${JOB_NAME}' (1x${NGPUS} GPUs, run=${RUN_NAME}, ckpt=${CKPT})..."
"${NS_CMD[@]}"
echo ""
echo "Useful commands:"
echo "  ns status ${JOB_NAME}"
echo "  ns logs ${JOB_NAME} -f"
echo "  ns cancel ${JOB_NAME}"
