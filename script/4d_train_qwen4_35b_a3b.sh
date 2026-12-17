#!/usr/bin/env bash
# ARL SWE10 Qwen4-35B-A3B (Qwen4-MoE 35.04B / ~3B active + 38.15 GiB frozen CPU PLE) preset.
# Tuned for 16x 96 GiB PPU-ZW810E in colocate mode:
#   - SAMPLER_DP=4 (4 replicas x TP=4): verified ~18.12 GiB vLLM weights+overhead per card,
#     ~43.77 GiB KV cache per card (4.32M tokens/replica, 17.28M tokens/node at util=0.65),
#     leaving ~77 GiB free per card for ZeRO-3 trainer + activations after kv_sleep.
#   - KERNEL_RL_FREEZE_PLE=1: freezes PLE and shards the 38.15 GiB ngram_embedding
#     table in pinned CPU RAM across 16 ranks (2.38 GiB/rank, 0 GiB GPU VRAM, 0 GiB AdamW).
#   - KERNEL_RL_ZERO_OFFLOAD=optimizer + KERNEL_RL_8BIT_CPU_ADAM=1: offloads AdamW states
#     to host RAM (~281 GiB total across 16 ranks).
#   - prefill_tokens=1056 (2 x actual hybrid cache block_size=528 for Qwen4-35B-A3B).
#   - sp=8 + PACK_TOKENS=32768 + HEAD_CHUNKS=8 + router_replay=True + sampling_replay=True.
# Accepts ARM-style key=value overrides (identical to script/4c_train_qwen38_flash_next.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export KERNEL_RL_ZERO3_REDUCE_BUCKET="${KERNEL_RL_ZERO3_REDUCE_BUCKET:-100000000}"
export KERNEL_RL_ZERO3_PREFETCH="${KERNEL_RL_ZERO3_PREFETCH:-0}"
export KERNEL_RL_ZERO_OFFLOAD="${KERNEL_RL_ZERO_OFFLOAD:-optimizer}"
export KERNEL_RL_8BIT_CPU_ADAM="${KERNEL_RL_8BIT_CPU_ADAM:-1}"
export KERNEL_RL_FREEZE_PLE="${KERNEL_RL_FREEZE_PLE:-1}"
export KERNEL_RL_FREEZE_ROUTER="${KERNEL_RL_FREEZE_ROUTER:-0}"
export KERNEL_RL_FREEZE_SHARED_EXPERT="${KERNEL_RL_FREEZE_SHARED_EXPERT:-1}"
export KERNEL_RL_COLOCATE_SYNC_BUDGET_GB="${KERNEL_RL_COLOCATE_SYNC_BUDGET_GB:-3.0}"
export KERNEL_RL_COLOCATE_HEADROOM_GB="${KERNEL_RL_COLOCATE_HEADROOM_GB:-6.0}"

# vLLM PPU runtime defaults for Qwen4-35B-A3B
export VLLM_PPU_MOE_BACKEND="${VLLM_PPU_MOE_BACKEND:-acext}"
export VLLM_PLE_CPU_OFFLOAD="${VLLM_PLE_CPU_OFFLOAD:-1}"
export TORCHINDUCTOR_SHAPE_PADDING="${TORCHINDUCTOR_SHAPE_PADDING:-0}"
# Keep Triton/Inductor caches off overlayfs (/root/.cache) to avoid Errno 16 races across TP workers
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/arl_triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/arl_inductor_cache}"

exec "$ROOT/script/train_swe10.sh" \
  --model /models/Qwen4-35B-A3B \
  --harness mini_swe_agent --eval-async \
  --colocate --sampling-util 0.65 --sampler-dp 4 \
  --sampling-replay --router-replay \
  --batch-size 16 --train-group-size 8 --epochs 50 --extra-samples 0 \
  --eval-group-size 8 --eval-tp 4 --eval-every 10 --keep-best-checkpoints 1 --no-eval-at-start \
  --max-turns 250 --max-tokens 10240 --max-model-len 262144 \
  --prefill-tokens 1056 --prefill-batch-tokens 2048 \
  --enable-prefix-caching --mamba-cache-mode align \
  --pack-tokens 32768 --head-chunks 8 --sp 8 \
  --train-concurrency auto --eval-concurrency -1 \
  --adv-estimator tailrl --think-budget 8192 \
  --temperature 1.0 --top-p 0.95 --top-k 20 \
  --eval-temperature 1.0 --eval-top-p 0.95 --eval-top-k 20 \
  --warmup-steps 30 --warmup-lr-scale 0.5 \
  --think-cost-lambda -0.05 --think-cost-free-tokens 0 \
  --format-reward-weight "${FORMAT_REWARD_WEIGHT:-0.05}" \
  --mask-positive-incorrect --mask-negative-correct \
  --no-save-optimizer --no-save-trajectories --no-save-best-solutions \
  "$@"
