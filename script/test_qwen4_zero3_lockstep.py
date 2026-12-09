#!/usr/bin/env python3
"""Small-model Qwen4Exp + DeepSpeed ZeRO-3 + Ulysses SP lockstep regression test.

Reproduces and verifies the ZeRO-3 collective mismatch caused by asymmetric
packed sequence counts across DP/SP groups (e.g., Job #64:
``Invalidate trace cache @ step 83: expected module 77, but got module 83``
followed by ``NET/IB collective mismatch error``).

Launch with torchrun (single-node 1x8 or multi-node 2x4, SP=4 x DP=2):
  torchrun --nproc_per_node=8 script/test_qwen4_zero3_lockstep.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import deepspeed
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

from arl.models import qwen4_exp_train, router_replay, sequence_parallel
from arl.models.training_client import (
    _freeze_shared_expert,
    _head_chunk_logprobs,
    _restore_head_rows,
    _set_z3_leaf_moe,
)


def make_small_qwen4_config() -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
        vocab_size=4096,
        bos_token_id=0,
        eos_token_id=0,
        hidden_size=256,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        full_attention_interval=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        hc_count=4,
        hc_lowrank=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_value_head_dim=32,
        indexer_budget=64,
        indexer_compress_ratio=4,
        indexer_head_dim=64,
        indexer_kv_heads=1,
        indexer_n_heads=4,
        num_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=4096,
        make_ngram_vocab_size_divisible_by=64,
        ple_embed_dim=256,
        ple_conv_kernel_size=4,
        ple_layer_ids=[2],
        partial_rotary_factor=0.25,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        tie_word_embeddings=False,
        use_cache=False,
    )


def make_packed_sp_inputs(
    lengths: list[int],
    *,
    sp_group,
    sp_cpu_group,
    vocab_size: int,
    num_layers: int,
    top_k: int,
    num_experts: int,
    head_chunks: int,
    device: torch.device,
    seed: int,
):
    """Build packed varlen_kwargs + targets + router replay indices for an SP group."""
    sp_world = dist.get_world_size(sp_cpu_group)
    sp_rank = dist.get_rank(sp_cpu_group)
    owner = dist.get_rank() - sp_rank
    is_owner = sp_rank == 0

    g = torch.Generator().manual_seed(seed)
    per = []
    for L in lengths:
        ids = torch.randint(1, vocab_size, (L,), dtype=torch.long, generator=g)
        tgt = torch.randint(1, vocab_size, (L,), dtype=torch.long, generator=g)
        # Mark half the tokens inactive (-1) to exercise active_only=True too.
        tgt[: L // 2] = -1
        rr = torch.randint(0, num_experts, (L, num_layers, top_k), dtype=torch.int16, generator=g)
        per.append((ids, tgt, None, None, L, L - L // 2, None, None, rr, None))

    if lengths:
        pack = sequence_parallel.Pack(
            owner=owner,
            indices=list(range(len(lengths))),
            lengths=list(lengths),
            route_shape=(num_layers, top_k),
        )
    else:
        pack = sequence_parallel.Pack(owner=-1, indices=[], lengths=[], route_shape=())

    varlen_kwargs, tgt_row, _slots = sequence_parallel.prepare(
        pack, per, device, pad_id=0, head_chunks=head_chunks, replay=True,
        cpu_group=sp_cpu_group, active_only=True,
    )
    return varlen_kwargs, tgt_row, pack, is_owner


def run_microbatch(engine, varlen_kwargs, tgt_row, pack, is_owner, sp_group, head_chunks: int, is_boundary: bool):
    engine.set_gradient_accumulation_boundary(is_boundary)
    base = engine.module
    lm_head = base.lm_head
    final_norm = getattr(base.model, "norm", None) or base.model.hyper_connection_mixer
    stash: dict[str, torch.Tensor] = {}

    positions = (tgt_row >= 0).nonzero().flatten()
    extra = max(0, head_chunks - positions.numel())
    head_indices = torch.nn.functional.pad(positions, (0, extra))
    head_targets = tgt_row.index_select(0, head_indices).clamp_min(0)

    def _norm_hook(_mod, _inp, out):
        h = out[0] if out.dim() == 3 else out
        h = h.index_select(0, head_indices)
        parts = [
            torch.utils.checkpoint.checkpoint(
                _head_chunk_logprobs, lm_head, hc, tc, None, None, use_reentrant=False
            )
            for hc, tc in zip(
                torch.tensor_split(h, head_chunks),
                torch.tensor_split(head_targets, head_chunks),
            )
        ]
        stash["lp"] = torch.cat(parts)

    handle = final_norm.register_forward_hook(_norm_hook)
    try:
        logits = engine(**varlen_kwargs, logits_to_keep=1).logits
    finally:
        handle.remove()

    lp_row = _restore_head_rows(stash.pop("lp"), positions, tgt_row.numel())
    total = sum(pack.lengths)
    lp_row = sequence_parallel.gather_output(lp_row, total, sp_group)

    router_replay.backward_phase()
    if is_owner and total > 0:
        loss = -lp_row.mean()
    else:
        loss = lp_row[:0].sum()
    engine.backward(loss)
    del logits, lp_row
    return float(loss.detach().item()) if total > 0 else 0.0


def main() -> None:
    os.environ["KERNEL_RL_FREEZE_PLE"] = "1"
    os.environ["KERNEL_RL_FREEZE_ROUTER"] = "0"
    os.environ["KERNEL_RL_FREEZE_SHARED_EXPERT"] = "1"
    os.environ["KERNEL_RL_ROUTER_REPLAY"] = "1"
    os.environ["KERNEL_RL_8BIT_CPU_ADAM"] = "1"

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")

    sp_size = int(os.environ.get("TEST_SP_SIZE", "4"))
    assert world % sp_size == 0 and world // sp_size >= 2, (
        f"Need at least 2 SP groups (world={world}, sp_size={sp_size})"
    )
    sp_group_idx = rank // sp_size
    head_chunks = 4

    cfg = make_small_qwen4_config()
    cfg, attn_impl = qwen4_exp_train.prepare_load_config(cfg)

    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation=attn_impl).to(torch.bfloat16)
    model.config.use_cache = False

    qwen4_exp_train.install_cpu_sharded_ple(model, ".", torch.bfloat16)
    sp_group, sp_cpu_group = sequence_parallel.create_groups(sp_size)
    sequence_parallel.install(model, sp_group)
    qwen4_exp_train.freeze_ple_and_indexer_params(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    _freeze_shared_expert(model)
    router_replay.install(model)
    _set_z3_leaf_moe(model)

    model_parameters = [p for p in model.parameters() if p.requires_grad]
    ds_config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1,
        "bf16": {"enabled": True},
        "data_types": {"grad_accum_dtype": "bf16"},
        "gradient_clipping": 0.05,
        "zero_force_ds_cpu_optimizer": False,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {
            "stage": 3,
            "overlap_comm": False,
            "contiguous_gradients": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 1_000_000,
            "stage3_param_persistence_threshold": 8_192,
            "stage3_prefetch_bucket_size": 500_000,
            "stage3_max_live_parameters": 5_000_000,
            "stage3_max_reuse_distance": 2_000_000,
            "offload_optimizer": {"device": "cpu", "pin_memory": False},
        },
    }
    opt = qwen4_exp_train.Chunked8BitCPUAdamW(model_parameters, lr=1e-4, betas=(0.9, 0.95), eps=1e-8)
    with qwen4_exp_train.lazy_zero3_cpu_grad_buffers(True):
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model_parameters,
            optimizer=opt,
            config=ds_config,
        )
    qwen4_exp_train.install_lazy_zero3_cpu_grad_hooks(engine.optimizer)
    engine.train()

    coord = engine.optimizer.parameter_offload.get_param_coordinator(training=True)
    dense_limit = engine.module.model.layers[3].self_attn.indexer.block_topk * 4 + 3
    if rank == 0:
        print(
            f"[test] world={world}, sp_size={sp_size}, dense_limit={dense_limit}, "
            f"trainable_params={sum(getattr(p, 'ds_numel', p.numel()) for p in model_parameters):,}",
            flush=True,
        )

    # Asymmetric packed micro-batch schedule across SP groups:
    # Step 0 MB 0: both SP groups have 1 long seq (> dense_limit=67) -> trace recorded & COMPLETE.
    # Step 0 MB 1: SP group 0 has 2 long seqs, SP group 1 has 1 long seq -> exact Job #64 trigger!
    # Step 0 MB 2: SP group 0 has 3 long + 1 short, SP group 1 has dummy pack.
    # Step 0 MB 3: SP group 0 has 2 short (<= dense_limit), SP group 1 has 2 long.
    # Step 1: reversed asymmetries across 3 micro-batches.
    steps_schedule = [
        [
            ([128], [128]),
            ([128, 128], [128]),
            ([128, 32, 128, 128], []),
            ([32, 32], [160, 128]),
        ],
        [
            ([32], [128, 128, 128]),
            ([128, 128], []),
            ([160, 32, 128], [128]),
        ],
    ]

    for step_idx, mbs in enumerate(steps_schedule):
        for mb_idx, (lens_g0, lens_g1) in enumerate(mbs):
            lens = lens_g0 if (sp_group_idx % 2 == 0) else lens_g1
            is_boundary = mb_idx == len(mbs) - 1
            if rank == 0:
                print(
                    f"[test] step={step_idx} mb={mb_idx} g0={lens_g0} g1={lens_g1} "
                    f"trace_complete_before={coord.is_complete_trace()}",
                    flush=True,
                )
            varlen_kwargs, tgt_row, pack, is_owner = make_packed_sp_inputs(
                lens,
                sp_group=sp_group,
                sp_cpu_group=sp_cpu_group,
                vocab_size=cfg.vocab_size,
                num_layers=cfg.num_hidden_layers,
                top_k=cfg.num_experts_per_tok,
                num_experts=cfg.num_experts,
                head_chunks=head_chunks,
                device=device,
                seed=1000 * step_idx + 10 * mb_idx + sp_group_idx,
            )
            loss_val = run_microbatch(
                engine, varlen_kwargs, tgt_row, pack, is_owner, sp_group, head_chunks, is_boundary
            )
            router_replay.end()
            # After MB 0 of Step 0, ZeRO-3 trace must be COMPLETE and never invalidated.
            if step_idx > 0 or mb_idx >= 1:
                assert coord.is_complete_trace(), (
                    f"[rank {rank}] ZeRO-3 trace was invalidated at step={step_idx} mb={mb_idx}!"
                )
            if rank == 0:
                print(
                    f"[test] step={step_idx} mb={mb_idx} OK loss={loss_val:.4f} "
                    f"trace_complete_after={coord.is_complete_trace()}",
                    flush=True,
                )
        engine.step()
        dist.barrier()
        if rank == 0:
            print(f"[test] step={step_idx} optimizer step OK", flush=True)

    if rank == 0:
        print("[test] ALL PASS: zero trace invalidations, zero collective mismatches!", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
