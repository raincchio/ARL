#!/usr/bin/env bash
# Agentic GRPO on SWE-bench. Usage: ./script/train_swe_grpo.sh [POLICY=/path] [key=value ...]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONF="${CONF:-$ROOT/script/train_swe_grpo.conf}"
source "$CONF"
PASS=()
for kv in "$@"; do
  [[ "$kv" == *=* ]] || { echo "Expected key=value: $kv"; exit 1; }
  k="${kv%%=*}"
  [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || { echo "Invalid key: $k"; exit 1; }
  if [[ "$k" == sp ]]; then SP="${kv#*=}"; continue; fi
  declare "$kv"
  [[ "$k" =~ ^[A-Z_][A-Z0-9_]*$ ]] || PASS+=("$kv")
done
IFS=',' read -ra TG <<<"$TRAIN_GPUS"
IFS=',' read -ra SG <<<"$SAMPLER_GPUS"
NPROC=${#TG[@]}
source "$ROOT/script/training_runtime.sh"
arl_training_gpu_layout "$TRAIN_GPUS" "$SAMPLER_GPUS" "${COLOCATE:-0}" || exit 1
SP16="${SP16:-${KERNEL_RL_SP16:-0}}"
[[ "$SP16" == 0 || "$SP16" == 1 ]] || { echo "SP16 must be 0 or 1"; exit 1; }
SP="${SP:-${KERNEL_RL_SP_SIZE:-$((SP16 ? 16 : 1))}}"
[[ "$SP" =~ ^(1|4|8|16)$ ]] || { echo "SP must be 1, 4, 8 or 16"; exit 1; }
(( NPROC % SP == 0 )) || { echo "SP must divide the training rank count"; exit 1; }
(( SP > 1 || batch_size >= NPROC )) || { echo "batch_size < training ranks"; exit 1; }
(( SAMPLER_DP > 0 && ${#SG[@]} % SAMPLER_DP == 0 )) || { echo "Invalid SAMPLER_DP"; exit 1; }
log_path="$(date +"$log_path")"
if [[ "$log_path" != /* ]]; then log_path="$ROOT/$log_path"; fi
if [[ -e "$log_path" ]]; then
  base="${log_path%_v*}"; n=1
  while [[ -e "${base}_v$n" ]]; do n=$((n + 1)); done
  log_path="${base}_v$n"
fi
ARGS=("env=coding.swe" "model_name=$POLICY" "log_path=$log_path")
for k in harness meta_harness eval_harness eval_meta_harness meta_rounds meta_reward_gamma \
    meta_max_summary_chars meta_max_feedback_chars meta_summary_reserve_tokens \
    meta_early_stop_on_pass meta_refill_on_early_stop meta_max_refills meta_filter_zero_signal \
    meta_filter_r0_all_pass meta_filter_all_fail \
    tail_extra_rollout tail_extra_off_policy tail_extra_max_groups_per_node tail_extra_max_staleness \
    tail_cutoff_min_completed_ratio tail_cutoff_grace_sec tail_cutoff_max_wall_sec \
    train_set test_set test_fraction test_limit task_limit env_max_turns eval_max_concurrency \
    swe_dataset_split swe_endpoint swe_token_file swe_ssh_host swe_ssh_port swe_python swe_worker_script swe_work_dir swe_proxy swe_memory swe_cpus \
    swe_command_timeout swe_eval_timeout batch_size group_size extra_samples num_epochs shuffle_seed \
    temperature top_p top_k max_tokens prompt_budget_tokens sampling_max_model_len \
    truncated_turn learning_rate warmup_steps warmup_lr_scale grad_clip num_substeps clip_low clip_high \
    adv_estimator group_adv_std group_adv_std_floor whiten_advantages whiten_std length_weighted_baseline \
    format_reward_weight \
    mask_positive_incorrect mask_negative_correct think_cost_lambda think_cost_free_tokens think_cost_cap think_cost_correct_only think_budget think_force_text sampling_replay router_replay save_optimizer \
    eval_every eval_at_start eval_num_samples save_every load_checkpoint_path resume_optimizer start_batch \
    reasoning_effort enable_thinking wandb_project; do
  [[ -z "${!k:-}" ]] || ARGS+=("$k=${!k}")
done
ARGS+=("eval_temperature=$temperature" "eval_top_p=$top_p" "eval_top_k=$top_k")
ARGS+=("wandb_name=$(basename "$log_path")" "${PASS[@]}")
ENV=("PYTHONPATH=$ROOT" "HF_HUB_OFFLINE=1" "TRANSFORMERS_OFFLINE=1"
  "CUDA_VISIBLE_DEVICES=$ARL_TRAIN_VISIBLE_GPUS" "KERNEL_RL_SAMPLER_GPUS=$SAMPLER_GPUS"
  "KERNEL_RL_SAMPLER_DP=$SAMPLER_DP" "KERNEL_RL_SAMPLING_GPU_UTIL=$SAMPLING_UTIL"
  "KERNEL_RL_ZERO_OFFLOAD=$ZERO_OFFLOAD" "KERNEL_RL_MICRO_BSZ=1"
  "KERNEL_RL_PACK_TOKENS=${PACK_TOKENS:-0}" "KERNEL_RL_HEAD_CHUNKS=${HEAD_CHUNKS:-0}"
  "KERNEL_RL_REBALANCE=${REBALANCE:-1}" "KERNEL_RL_SP_SIZE=$SP" "KERNEL_RL_SP16=$((SP == 16))"
  "KERNEL_RL_COLOCATE=${COLOCATE:-0}" "KERNEL_RL_COLOCATE_HEADROOM_GB=${COLOCATE_HEADROOM_GB:-8}")
for k in NCCL_DEBUG PYTORCH_CUDA_ALLOC_CONF DEEPSPEED_TIMEOUT KERNEL_RL_FIXED_RMSNORM KERNEL_RL_WANDB_PROXY; do
  [[ -z "${!k:-}" ]] || ENV+=("$k=${!k}")
done
[[ ! -v KERNEL_RL_WANDB_PROXY ]] || ENV+=("KERNEL_RL_WANDB_PROXY=$KERNEL_RL_WANDB_PROXY")

mkdir -p "$ROOT/logs" || echo "WARNING: could not create $ROOT/logs" >&2
LOG="$ROOT/logs/train_swe_grpo_$(date +%Y%m%d_%H%M%S)_$$.log"
LAUNCH=(python3 -m arl.train)
if (( NPROC > 1 )); then LAUNCH=(torchrun "--nproc_per_node=$NPROC" "--master_port=$PORT" -m arl.train); fi
echo ">>> SWE GRPO: ranks=$NPROC worker=${swe_endpoint:-${swe_ssh_host:-local}} log=$LOG output=$log_path"
cd "$ROOT"
env "${ENV[@]}" "${LAUNCH[@]}" "${ARGS[@]}" 2>&1 | {
  tee --output-error=warn "$LOG" || { echo "WARNING: log output failed ($LOG)" >&2; cat >/dev/null; }
}
