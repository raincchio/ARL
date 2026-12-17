#!/usr/bin/env bash
# ARL SWE10 Qwen3.8-Flash-Next (Qwen4Exp 120B / ~25B active + 95.4 GiB frozen CPU PLE) preset.
# Tuned for 16x 96 GiB PPU-ZW810E in colocate mode:
#   - SAMPLER_DP=2 (2 replicas x TP=8): keeps ~32 GiB vLLM weights resident per card
#     (vs ~63 GiB at TP=4), leaving ~55 GiB for trainer ZeRO-3 + activations.
#   - KERNEL_RL_FREEZE_PLE=1: freezes PLE and shards the 95.4 GiB ngram_embedding
#     table in pinned CPU RAM across 16 ranks (5.96 GiB/rank, 0 GiB GPU VRAM, 0 GiB AdamW).
#   - KERNEL_RL_ZERO_OFFLOAD=optimizer: offloads AdamW states to 2 TiB host RAM.
#   - sp=8 + PACK_TOKENS=32768 + HEAD_CHUNKS=16 + router_replay=True + sampling_replay=True.
# Accepts ARM-style key=value overrides (identical to script/4b_train_qwen36.sh).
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

# vLLM PPU runtime defaults for Qwen3.8-Flash-Next
export VLLM_PLUGINS="${VLLM_PLUGINS:-ppu}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_SAIL_MOE_BACKEND="${VLLM_SAIL_MOE_BACKEND:-acext}"
export VLLM_SAIL_DENSE_BF16_DEEPGEMM="${VLLM_SAIL_DENSE_BF16_DEEPGEMM:-0}"
export VLLM_PPU_MOE_BACKEND="${VLLM_PPU_MOE_BACKEND:-acext}"
export VLLM_PLE_CPU_OFFLOAD="${VLLM_PLE_CPU_OFFLOAD:-1}"
export TORCHINDUCTOR_SHAPE_PADDING="${TORCHINDUCTOR_SHAPE_PADDING:-0}"
# Keep Triton/Inductor/TileLang caches off overlayfs (/root/.cache) to avoid Errno 16 races across TP workers
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/arl_triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/arl_inductor_cache}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-/tmp/arl_tilelang_cache}"

exec "$ROOT/script/train_swe10.sh" \
  --model /models/Qwen/Qwen3.8-Flash-Next \
  --harness mini_swe_agent --eval-async \
  --colocate --sampling-util 0.65 --sampler-dp 2 \
  --sampling-replay --router-replay \
  --batch-size 16 --train-group-size 8 --epochs 50 --extra-samples 0 \
  --eval-group-size 8 --eval-tp 8 --eval-every 10 --keep-best-checkpoints 1 --no-eval-at-start \
  --max-turns 250 --max-tokens 10240 --max-model-len 262144 \
  --prefill-tokens 3584 --prefill-batch-tokens 8192 \
  --enable-prefix-caching --mamba-cache-mode align \
  --pack-tokens 32768 --head-chunks 16 --sp 8 \
  --train-concurrency auto --eval-concurrency -1 \
  --adv-estimator tailrl --think-budget 8192 --reasoning-effort "${REASONING_EFFORT:-medium}" \
  --temperature 1.0 --top-p 0.95 --top-k 20 \
  --eval-temperature 1.0 --eval-top-p 0.95 --eval-top-k 20 \
  --warmup-steps 30 --warmup-lr-scale 0.5 \
  --think-cost-lambda -0.05 --think-cost-free-tokens 0 \
  --format-reward-weight "${FORMAT_REWARD_WEIGHT:-0.05}" \
  --mask-positive-incorrect --mask-negative-correct \
  --no-save-optimizer --no-save-trajectories --no-save-best-solutions \
  "$@"
