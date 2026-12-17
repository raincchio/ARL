#!/usr/bin/env bash
# Multi-node ARL SWE10 Qwen4-35B-A3B (Qwen4-MoE 35.04B + 38.15 GiB frozen CPU PLE) preset.
#
# Designed for N x 16x 96 GiB PPU-ZW810E containers sharing /root/workspace/ARL:
#   - Every node runs 4 x TP=4 colocated vLLM replicas (8 x TP=4 on 2 nodes = 2x rollout throughput).
#   - Zero-copy intra-GPU CUDA IPC weight sync runs in parallel on all nodes (node-local Gloo gather).
#   - ZeRO-3 + Chunked8BitCPUAdamW + CPU-sharded PLE scale across all N*16 ranks over RoCE RDMA
#     (on 2 nodes / 32 ranks: ~19.1 GiB PLE/node, ~140 GiB DeepSpeed CPU RAM/node).
#   - prefill_tokens=9216 (16 x actual hybrid cache block_size=576 for Qwen4-35B-A3B on vLLM 0.35+).
#   - sp=8 keeps every Ulysses SP group strictly intra-node (4 groups on 2 nodes: 0..7, 8..15, 16..23, 24..31).
#   - Default batch_size=32 (16 tasks/node x 8 trajs = 256 trajs/batch); override with batch_size=16 if desired.
#
# Usage (single command from node 0; remote nodes are launched automatically over SSH):
#   ./script/4d_train_qwen4_35b_a3b_multinode.sh \
#     NODES=10.0.134.70,10.0.134.82:9016 \
#     train_ids_file=/root/workspace/ARL/experiments/swe/remaining450_train_ids.txt \
#     eval_ids_file=/root/workspace/ARL/experiments/swe/first50_eval_ids.txt
#
# Or dry-run validation without starting GPUs:
#   ./script/4d_train_qwen4_35b_a3b_multinode.sh --check NODES=10.0.134.70,10.0.134.82:9016
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Under NodeSched (or external torchrun-style schedulers setting NNODES/MASTER_ADDR),
# leave NODES empty so swe10.py uses NNODES/NODE_RANK/MASTER_ADDR/MASTER_PORT directly
# instead of SSH-launching workers. Otherwise preserve legacy SSH multi-node default.
if [[ -n "${NODESCHED_JOB_ID:-}" || ( -n "${MASTER_ADDR:-}" && "${NNODES:-1}" -gt 1 && -z "${NODES:-}" ) ]]; then
  export NODES=""
else
  export NODES="${NODES:-10.0.134.70,10.0.134.82:9016}"
fi
export SOCKET_IFNAME="${SOCKET_IFNAME:-bond0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5}"
export RES_OPTIONS="${RES_OPTIONS:-timeout:1 attempts:2 single-request-reopen}"

export KERNEL_RL_ZERO3_REDUCE_BUCKET="${KERNEL_RL_ZERO3_REDUCE_BUCKET:-100000000}"
export KERNEL_RL_ZERO3_PREFETCH="${KERNEL_RL_ZERO3_PREFETCH:-0}"
export KERNEL_RL_ZERO_OFFLOAD="${KERNEL_RL_ZERO_OFFLOAD:-optimizer}"
export KERNEL_RL_8BIT_CPU_ADAM="${KERNEL_RL_8BIT_CPU_ADAM:-1}"
export KERNEL_RL_FREEZE_PLE="${KERNEL_RL_FREEZE_PLE:-1}"
export KERNEL_RL_FREEZE_ROUTER="${KERNEL_RL_FREEZE_ROUTER:-0}"
export KERNEL_RL_FREEZE_SHARED_EXPERT="${KERNEL_RL_FREEZE_SHARED_EXPERT:-1}"
export KERNEL_RL_COLOCATE_SYNC_BUDGET_GB="${KERNEL_RL_COLOCATE_SYNC_BUDGET_GB:-3.0}"
export KERNEL_RL_COLOCATE_HEADROOM_GB="${KERNEL_RL_COLOCATE_HEADROOM_GB:-6.0}"

# vLLM PPU runtime defaults for Qwen4-35B-A3B (forwarded to all nodes)
export VLLM_PLUGINS="${VLLM_PLUGINS:-ppu}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_SAIL_MOE_BACKEND="${VLLM_SAIL_MOE_BACKEND:-acext}"
export VLLM_PPU_MOE_BACKEND="${VLLM_PPU_MOE_BACKEND:-acext}"
export VLLM_PLE_CPU_OFFLOAD="${VLLM_PLE_CPU_OFFLOAD:-1}"
export TORCHINDUCTOR_SHAPE_PADDING="${TORCHINDUCTOR_SHAPE_PADDING:-0}"
_CACHE_BASE="/tmp"
if [[ -d /mnt/local_tmp && -w /mnt/local_tmp ]]; then
  _CACHE_BASE="/mnt/local_tmp"
fi
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${_CACHE_BASE}/arl_triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${_CACHE_BASE}/arl_inductor_cache}"

exec "$ROOT/script/train_swe10.sh" \
  --model /models/Qwen4-35B-A3B \
  --harness mini_swe_agent --eval-async \
  --colocate --sampling-util 0.65 --sampler-dp 4 \
  --sampling-replay --router-replay \
  --batch-size 32 --train-group-size 8 --epochs 50 --extra-samples 0 \
  --eval-group-size 8 --eval-tp 4 --eval-every 10 --keep-best-checkpoints 1 --no-eval-at-start \
  --max-turns 250 --max-tokens 10240 --max-model-len 262144 \
  --prefill-tokens 9216 --prefill-batch-tokens 16384 \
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
