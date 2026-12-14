#!/usr/bin/env bash
# Batch NodeSched (ns) submission helper for the 5 meta-reflective SWE RL runs:
#   1. q4_meta_g2_notk             (Qwen4-35B-A3B, 1x16)
#   2. q4_meta_g2_lr3e6            (Qwen4-35B-A3B, 1x16)
#   3. q4_meta_g2_lam05            (Qwen4-35B-A3B, 1x16)
#   4. q4_acl_df_tk_meta_ns_01_fmt (Qwen4-35B-A3B, 1x16)
#   5. q38fn_acl_meta_ns_01_fmt    (Qwen3.8-Flash-Next, 2x16)
#
# Usage:
#   ./script/submit_meta_runs.sh                       # Submit all 5 jobs
#   ./script/submit_meta_runs.sh --dry-run             # Preview ns submit commands only
#   ./script/submit_meta_runs.sh --list                # List configured jobs and overrides
#   ./script/submit_meta_runs.sh q4_meta_g2_notk ...   # Submit selected job(s) only
#   ./script/submit_meta_runs.sh --cancel              # Cancel existing active job(s) with same name first, then resubmit
#   ./script/submit_meta_runs.sh -- batch_size=16      # Append extra swe10 key=value overrides to every selected job
#
# Environment variables (e.g. PRIORITY=80, EXCLUDE=10.0.134.95, RETRIES=2) are passed
# straight through to the underlying 4d_/4c_ launcher scripts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAUNCHER_Q4="$ROOT/script/4d_train_qwen4_35b_a3b_meta_ns.sh"
LAUNCHER_Q38="$ROOT/script/4c_train_qwen38_flash_next_meta_ns.sh"

ALL_JOBS=(
  q4_meta_g2_notk
  q4_meta_g2_lr3e6
  q4_meta_g2_lam05
  q4_acl_df_tk_meta_ns_01_fmt
  q38fn_acl_meta_ns_01_fmt
)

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
  url="${url#*://}"
  url="${url%%/*}"
  url="${url%%:*}"
  printf '%s' "$url"
}

# Resolve launcher script and per-job overrides for a given job name.
_job_spec() {
  local name="$1"
  JOB_LAUNCHER=""
  JOB_IS_MULTINODE=0
  JOB_ARGS=()
  case "$name" in
    q4_meta_g2_notk)
      JOB_LAUNCHER="$LAUNCHER_Q4"
      JOB_ARGS=(warmup_steps=5 think_cost_lambda=0 format_reward_weight=0.01)
      ;;
    q4_meta_g2_lr3e6)
      JOB_LAUNCHER="$LAUNCHER_Q4"
      JOB_ARGS=(warmup_steps=5 learning_rate=3e-6 think_cost_lambda=-0.01 format_reward_weight=0.01)
      ;;
    q4_meta_g2_lam05)
      JOB_LAUNCHER="$LAUNCHER_Q4"
      JOB_ARGS=(warmup_steps=5 think_cost_lambda=-0.05 format_reward_weight=0.05)
      ;;
    q4_acl_df_tk_meta_ns_01_fmt)
      JOB_LAUNCHER="$LAUNCHER_Q4"
      JOB_ARGS=(warmup_steps=5 think_cost_lambda=-0.01 think_cost_free_tokens=0 format_reward_weight=0.01)
      ;;
    q38fn_acl_meta_ns_01_fmt)
      JOB_LAUNCHER="$LAUNCHER_Q38"
      JOB_IS_MULTINODE=1
      JOB_ARGS=(warmup_steps=5 think_cost_lambda=-0.01 think_cost_free_tokens=0 format_reward_weight=0.01 overwrite=True)
      ;;
    *)
      echo "ERROR: unknown job name '$name'" >&2
      echo "Valid jobs: ${ALL_JOBS[*]}" >&2
      return 1
      ;;
  esac
}

_active_job_ids() {
  local target_name="$1"
  ns ls --mine --json 2>/dev/null | python3 -c '
import json, sys
target = sys.argv[1]
try:
    jobs = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for j in jobs:
    if j.get("name") == target and j.get("state") in ("QUEUED", "STARTING", "RUNNING"):
        print(j["id"])
' "$target_name"
}

DRY_RUN="${DRY_RUN:-0}"
CANCEL_EXISTING=0
LIST_ONLY=0
SELECTED=()
EXTRA_ARGS=()

while (( $# > 0 )); do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --cancel)
      CANCEL_EXISTING=1
      shift
      ;;
    --list)
      LIST_ONLY=1
      shift
      ;;
    -h|--help)
      sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    -*)
      echo "ERROR: unknown option '$1' (use --help for usage)" >&2
      exit 1
      ;;
    *)
      SELECTED+=("$1")
      shift
      ;;
  esac
done

if (( LIST_ONLY == 1 )); then
  for name in "${ALL_JOBS[@]}"; do
    _job_spec "$name"
    printf '%-28s  %-42s  %s\n' "$name" "$(basename "$JOB_LAUNCHER")" "${JOB_ARGS[*]}"
  done
  exit 0
fi

if (( ${#SELECTED[@]} == 0 )); then
  SELECTED=("${ALL_JOBS[@]}")
fi

# Validate all requested job names before doing anything.
for name in "${SELECTED[@]}"; do
  _job_spec "$name"
done

_add_no_proxy "$(_detect_nodesched_host)"
cd "$ROOT"

for name in "${SELECTED[@]}"; do
  _job_spec "$name"
  run_dir="$ROOT/runs/$name"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "================ [DRY-RUN] $name ================"
    if (( JOB_IS_MULTINODE == 1 )); then
      echo "[dry-run] would clear stale metadata: $run_dir/{train,train.json,tasks.json}"
    fi
    JOB_NAME="$name" "$JOB_LAUNCHER" --dry-run "${JOB_ARGS[@]}" "${EXTRA_ARGS[@]}"
    continue
  fi

  active_ids="$(_active_job_ids "$name" || true)"
  if [[ -n "$active_ids" ]]; then
    if (( CANCEL_EXISTING == 1 )); then
      for jid in $active_ids; do
        echo "[$name] cancelling existing active job #$jid..."
        ns cancel "$jid"
      done
      # Wait briefly for cancelled container(s) to stop before cleaning run_dir / resubmitting.
      for _ in $(seq 1 30); do
        [[ -z "$(_active_job_ids "$name" || true)" ]] && break
        sleep 1
      done
    else
      echo "[$name] SKIPPED: already active in NodeSched (job id: $(echo "$active_ids" | tr '\n' ' ')). Re-run with --cancel to cancel & resubmit." >&2
      continue
    fi
  fi

  # For multi-node jobs, clear stale train/, train.json, tasks.json beforehand so rank 1
  # waits cleanly for rank 0 to regenerate them (prevents multi-node overwrite race while
  # keeping frozen tasks.private.jsonl and eval_tasks.private.jsonl intact).
  if (( JOB_IS_MULTINODE == 1 )); then
    echo "[$name] clearing stale multi-node metadata under $run_dir..."
    rm -rf "$run_dir/train" "$run_dir/train.json" "$run_dir/tasks.json"
  fi

  echo "================ Submitting $name ================"
  JOB_NAME="$name" "$JOB_LAUNCHER" "${JOB_ARGS[@]}" "${EXTRA_ARGS[@]}"
done
