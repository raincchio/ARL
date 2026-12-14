#!/usr/bin/env bash
# Backfill only dropped/missing SWE evaluation trajectories for a checkpoint,
# then automatically back up and merge into outcomes.jsonl, summary.json,
# async_eval/done/<CKPT>, and async_eval/metrics.jsonl.
#
# Quick start:
#   # 1. Scan all runs/ for checkpoints with dropped/missing trajectories (0 GPUs):
#   ./script/eval_backfill_ns.sh --scan
#
#   # 2. Inspect exactly which tasks/tids are missing for a checkpoint (0 GPUs):
#   ./script/eval_backfill_ns.sh --check q4_acl_df_tk_2 000020
#
#   # 3. Preview the ns submit command without submitting (0 GPUs):
#   ./script/eval_backfill_ns.sh --dry-run q4_acl_df_tk_2 20
#
#   # 4. Submit NodeSched backfill job (default GPUs = spec.sampler_tp):
#   ./script/eval_backfill_ns.sh q4_acl_df_tk_2 000020
#   ./script/eval_backfill_ns.sh q4_acl_df_tk_2 20 -g 4 --util 0.85
#
#   # 5. Run directly on local GPUs instead of NodeSched:
#   GPUS=0,1,2,3 ./script/eval_backfill_ns.sh --local q4_acl_df_tk_2 000020
#
# Options:
#   --scan                  List all completed checkpoints with missing trajectories (0 GPUs)
#   --check                 Inspect missing tasks/tids for <RUN> <CKPT> (0 GPUs)
#   --dry-run               Inspect missing tasks and print ns submit command without submitting
#   --local                 Run directly in the current container using GPUS / CUDA_VISIBLE_DEVICES
#   -g, --gpus N            GPUs for NodeSched job (default: spec.sampler_tp; env: NGPUS)
#   --tp N                  Override sampler TP (default: from spec.json; env: EVAL_TP)
#   --dp N                  Override sampler DP (mutually exclusive with --tp; env: SAMPLER_DP)
#   --util FLOAT            vLLM GPU memory utilization (default: 0.85; env: EVAL_UTIL)
#   --attempt-dir DIR       Explicit attempt directory under async_eval/results/<CKPT>/
#   --extra-samples N       Extra rollout buffer per missing task (default: 0; env: EXTRA_SAMPLES)
#   --traj-retries N        In-process trajectory retries on infra error (default: 2; env: ARL_EVAL_TRAJ_RETRIES)
#   -n, --name NAME         Custom NodeSched job name (default: backfill_<RUN>_<CKPT>)
#   -p, --priority N        NodeSched priority 0..100
#   --max-time MIN          NodeSched --max-time in minutes (<=60 enables Backfill)
#   --exclude H1,H2         NodeSched --exclude hosts
#   --log-dir DIR           NodeSched --log-dir inside EFS
#   --retries N             NodeSched --retries on infra failure (default: 0)
set -euo pipefail

if [[ -n "${ARL_ROOT:-}" && -f "${ARL_ROOT}/arl/experiments/eval_backfill.py" ]]; then
  ROOT="$ARL_ROOT"
elif [[ -f "$(pwd)/arl/experiments/eval_backfill.py" ]]; then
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
  if [[ -d "$raw" ]]; then
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$raw"
    return 0
  fi
  if [[ -d "$ROOT/runs/$raw" ]]; then
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$ROOT/runs/$raw"
    return 0
  fi
  echo "ERROR: run directory not found: $raw (also checked $ROOT/runs/$raw)" >&2
  return 1
}

_read_spec_tp() {
  local run_dir="$1"
  local spec="$run_dir/async_eval/spec.json"
  [[ -f "$spec" ]] || return 1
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
  printf '%.60s' "${raw:-swe_backfill}"
}

_ensure_container_deps() {
  local missing=()
  python3 -c "import chz" 2>/dev/null || missing+=(chz)
  python3 -c "import platformdirs" 2>/dev/null || missing+=(platformdirs)
  python3 -c "import wandb" 2>/dev/null || missing+=("wandb==0.24.2")
  if (( ${#missing[@]} > 0 )) && [[ -d /root/share/script/rgt-wheels ]]; then
    echo "[nodesched-backfill] installing missing wheels from /root/share/script/rgt-wheels: ${missing[*]}"
    python3 -m pip install --quiet --no-index --find-links /root/share/script/rgt-wheels "${missing[@]}"
  fi

  local patch_script="/root/share/script/vllm_qwen4_exp_patch/apply_patch.py"
  if python3 -c "import importlib.util, sys; sys.exit(0 if (importlib.util.find_spec('vllm_sail') or importlib.util.find_spec('vllm.config.engram')) else 1)" 2>/dev/null; then
    echo "[nodesched-backfill] native vLLM 0.35+ / vllm_sail detected; skipping legacy vllm_qwen4_exp_patch"
  elif [[ -f "$patch_script" ]]; then
    echo "[nodesched-backfill] verifying vLLM Qwen4Exp patch..."
    python3 "$patch_script" --force --skip-smoke
  fi

  local lut_src="/root/share/script/vllm-sail-wheels/acext-luts-e256"
  if [[ -d "$lut_src" ]]; then
    local lut_dir
    lut_dir="$(python3 -c 'import acext, os; print(os.path.join(os.path.dirname(acext.__file__), "kunlun_config"))' 2>/dev/null || true)"
    if [[ -n "$lut_dir" && -d "$lut_dir" ]]; then
      if ! ls "$lut_dir"/*bf16_bf16_E256*.ini >/dev/null 2>&1; then
        if [[ -w "$lut_dir" ]]; then
          echo "[nodesched-backfill] installing missing acext E256 BF16 LUTs into $lut_dir"
          cp -n "$lut_src"/*.ini "$lut_dir"/
        else
          local merged="/tmp/acext_kunlun_config_${NODESCHED_JOB_ID:-$$}"
          mkdir -p "$merged"
          cp -n "$lut_dir"/*.ini "$merged"/ 2>/dev/null || true
          cp -f "$lut_src"/*.ini "$merged"/
          export ACEXT_GEMM_CONFIG_DIR="$merged"
          echo "[nodesched-backfill] $lut_dir read-only; using merged ACEXT_GEMM_CONFIG_DIR=$merged"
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

_worker_run() {
  local run_dir="$1"
  local ckpt="$2"
  shift 2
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
  echo "[nodesched-backfill] job=${NODESCHED_JOB_ID:-local} name=${NODESCHED_JOB_NAME:-manual} host=${NODESCHED_HOST:-$(hostname)}"
  echo "[nodesched-backfill] run_dir=${run_dir} ckpt=${ckpt}"
  echo "[nodesched-backfill] gpus=${worker_gpus} (NG=${ng}, DP=${dp} x TP=${tp}, util=${util})"
  echo "============================================================"

  _ensure_container_deps
  _setup_worker_caches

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
  export ARL_EVAL_TRAJ_RETRIES="${ARL_EVAL_TRAJ_RETRIES:-2}"

  exec python3 -u -m arl.experiments.eval_backfill --run "$run_dir" "$ckpt" "$@"
}

if [[ "${1:-}" == "--worker" ]]; then
  shift
  _worker_run "$@"
fi

_usage() {
  sed -n '2,38p' "$0" | sed 's/^# \{0,1\}//'
}

if (( $# == 0 )); then
  _usage
  exit 0
fi

SCAN=0
CHECK=0
DRY_RUN=0
LOCAL=0
NGPUS="${NGPUS:-}"
JOB_NAME="${JOB_NAME:-}"
EVAL_UTIL="${EVAL_UTIL:-0.85}"
EVAL_TP="${EVAL_TP:-}"
SAMPLER_DP="${SAMPLER_DP:-}"
ATTEMPT_DIR="${ATTEMPT_DIR:-}"
EXTRA_SAMPLES="${EXTRA_SAMPLES:-0}"
TRAJ_RETRIES="${ARL_EVAL_TRAJ_RETRIES:-2}"
PRIORITY="${PRIORITY:-}"
MAX_TIME="${MAX_TIME:-}"
EXCLUDE="${EXCLUDE:-}"
LOG_DIR="${LOG_DIR:-}"
RETRIES="${RETRIES:-0}"
POSITIONAL=()

while (( $# > 0 )); do
  case "$1" in
    -h|--help)         _usage; exit 0 ;;
    --scan)            SCAN=1; shift ;;
    --check)           CHECK=1; shift ;;
    --dry-run)         DRY_RUN=1; shift ;;
    --local)           LOCAL=1; shift ;;
    -g|--gpus)         NGPUS="$2"; shift 2 ;;
    -n|--name)         JOB_NAME="$2"; shift 2 ;;
    --util)            EVAL_UTIL="$2"; shift 2 ;;
    --tp)              EVAL_TP="$2"; shift 2 ;;
    --dp)              SAMPLER_DP="$2"; shift 2 ;;
    --attempt-dir)     ATTEMPT_DIR="$2"; shift 2 ;;
    --extra-samples)   EXTRA_SAMPLES="$2"; shift 2 ;;
    --traj-retries)    TRAJ_RETRIES="$2"; shift 2 ;;
    -p|--priority)     PRIORITY="$2"; shift 2 ;;
    --max-time)        MAX_TIME="$2"; shift 2 ;;
    --exclude)         EXCLUDE="$2"; shift 2 ;;
    --log-dir)         LOG_DIR="$2"; shift 2 ;;
    --retries)         RETRIES="$2"; shift 2 ;;
    *)                 POSITIONAL+=("$1"); shift ;;
  esac
done

export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

if (( SCAN == 1 )); then
  exec python3 -m arl.experiments.eval_backfill --scan --runs-dir "$ROOT/runs"
fi

if (( ${#POSITIONAL[@]} != 2 )); then
  echo "Usage: $0 [--check|--dry-run|--local] <RUN_DIR_OR_NAME> <CKPT> [options...]" >&2
  echo "       $0 --scan" >&2
  exit 2
fi

if [[ -n "$EVAL_TP" && -n "$SAMPLER_DP" ]]; then
  echo "ERROR: specify either --tp or --dp, not both" >&2
  exit 2
fi

RUN_DIR="$(_resolve_run_dir "${POSITIONAL[0]}")"
CKPT="$(_normalize_ckpt "${POSITIONAL[1]}")"
RUN_NAME="$(basename "$RUN_DIR")"

PY_EXTRA=()
[[ -n "$ATTEMPT_DIR" ]] && PY_EXTRA+=(--attempt-dir "$ATTEMPT_DIR")

if (( CHECK == 1 )); then
  exec python3 -m arl.experiments.eval_backfill --check "$RUN_DIR" "$CKPT" "${PY_EXTRA[@]}"
fi

# Always inspect first (0 GPUs) so we never waste a NodeSched job on a complete checkpoint.
python3 -m arl.experiments.eval_backfill --check "$RUN_DIR" "$CKPT" "${PY_EXTRA[@]}"
MISSING_COUNT="$(python3 -m arl.experiments.eval_backfill --check "$RUN_DIR" "$CKPT" "${PY_EXTRA[@]}" --json | python3 -c 'import json, sys; print(json.load(sys.stdin)["missing_count"])')"
if [[ "$MISSING_COUNT" == "0" ]]; then
  exit 0
fi

WORKER_EXTRA=()
[[ -n "$ATTEMPT_DIR" ]] && WORKER_EXTRA+=(--attempt-dir "$ATTEMPT_DIR")
if [[ -n "$EXTRA_SAMPLES" && "$EXTRA_SAMPLES" != "0" ]]; then
  WORKER_EXTRA+=(--extra-samples "$EXTRA_SAMPLES")
fi

if (( LOCAL == 1 )); then
  export EVAL_UTIL EVAL_TP SAMPLER_DP ARL_EVAL_TRAJ_RETRIES="$TRAJ_RETRIES"
  _worker_run "$RUN_DIR" "$CKPT" "${WORKER_EXTRA[@]}"
fi

SPEC_TP="$(_read_spec_tp "$RUN_DIR" 2>/dev/null || true)"
EFFECTIVE_TP="${EVAL_TP:-$SPEC_TP}"
if [[ -z "$NGPUS" ]]; then
  if [[ -n "$EFFECTIVE_TP" ]]; then
    NGPUS="$EFFECTIVE_TP"
  else
    NGPUS=4
  fi
fi

if [[ -n "$EFFECTIVE_TP" ]] && (( NGPUS % EFFECTIVE_TP != 0 )); then
  echo "ERROR: -g/--gpus=${NGPUS} must be a multiple of sampler_tp=${EFFECTIVE_TP}" >&2
  exit 2
fi
if [[ -n "$SAMPLER_DP" ]] && (( NGPUS % SAMPLER_DP != 0 )); then
  echo "ERROR: -g/--gpus=${NGPUS} must be a multiple of --dp=${SAMPLER_DP}" >&2
  exit 2
fi

if [[ -z "$JOB_NAME" ]]; then
  JOB_NAME="$(_sanitize_job_name "backfill_${RUN_NAME}_${CKPT}")"
fi

WORKER_SCRIPT="$ROOT/script/eval_backfill_ns.sh"
NS_CMD=(
  ns submit
  -n "$JOB_NAME"
  -N 1
  -g "$NGPUS"
  -w "$ROOT"
  -e "ARL_ROOT=$ROOT"
  -e "EVAL_UTIL=$EVAL_UTIL"
  -e "ARL_EVAL_TRAJ_RETRIES=$TRAJ_RETRIES"
)
[[ -n "$EVAL_TP" ]] && NS_CMD+=(-e "EVAL_TP=$EVAL_TP")
[[ -n "$SAMPLER_DP" ]] && NS_CMD+=(-e "SAMPLER_DP=$SAMPLER_DP")
for opt_env in WANDB_API_KEY WANDB_MODE KERNEL_RL_WANDB_PROXY SWE_EVAL_TOKEN_FILE ARL_EVAL_INFRA_RETRY_PERCENT KERNEL_RL_ENGRAM_CONFIG KERNEL_RL_SPECULATIVE_CONFIG KERNEL_RL_MTP_TOKENS EFS_COMPILE_CACHE_ENABLE EFS_COMPILE_CACHE_DIR EFS_COMPILE_CACHE_TAG EFS_COMPILE_CACHE_SAVE; do
  if [[ -n "${!opt_env:-}" ]]; then
    NS_CMD+=(-e "${opt_env}=${!opt_env}")
  fi
done
[[ -n "$PRIORITY" ]] && NS_CMD+=(-p "$PRIORITY")
[[ -n "$LOG_DIR" ]] && NS_CMD+=(--log-dir "$LOG_DIR")
[[ -n "$MAX_TIME" ]] && NS_CMD+=(--max-time "$MAX_TIME")
[[ -n "$EXCLUDE" ]] && NS_CMD+=(--exclude "$EXCLUDE")
[[ -n "$RETRIES" && "$RETRIES" != "0" ]] && NS_CMD+=(--retries "$RETRIES")

NS_CMD+=(
  -- bash "$WORKER_SCRIPT" --worker
  "$(printf '%q' "$RUN_DIR")"
  "$(printf '%q' "$CKPT")"
)
for arg in "${WORKER_EXTRA[@]}"; do
  NS_CMD+=("$(printf '%q' "$arg")")
done

if (( DRY_RUN == 1 )); then
  echo ""
  printf 'DRY-RUN command:\n  '
  printf '%q ' "${NS_CMD[@]}"
  printf '\n'
  exit 0
fi

_add_no_proxy "$(_detect_nodesched_host)"
echo ""
echo "Submitting backfill job '${JOB_NAME}' (1x${NGPUS} GPUs, run=${RUN_NAME}, ckpt=${CKPT}, missing=${MISSING_COUNT})..."
"${NS_CMD[@]}"
echo ""
echo "Useful commands:"
echo "  ns status ${JOB_NAME}"
echo "  ns logs ${JOB_NAME} -f"
echo "  ns cancel ${JOB_NAME}"
