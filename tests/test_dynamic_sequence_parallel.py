"""Unit and multi-process numerical parity tests for dynamic SP, cross-rank packing,
length-aligned scheduling, and intra-layer SP collective optimizations."""
from __future__ import annotations

import asyncio
import copy
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from arl.models import qwen4_exp_train, router_replay, sequence_parallel as sp
from arl.models.training_client import LocalTrainingClient
from arl.models.types import Datum, ModelInput, TensorData


# --------------------------------------------------------------------------- #
# Helpers for distributed workers (top-level so mp.spawn can pickle them)
# --------------------------------------------------------------------------- #

class _ToyCausalSPEngine(torch.nn.Module):
    """Causal model whose attention-like cumsum layer respects active SP group."""

    def __init__(self, vocab: int = 19, hidden: int = 8):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.model = torch.nn.Module()
        self.model.norm = torch.nn.Identity()
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
        self.seen_sp_sizes: list[int] = []
        self.head_calls: list[int] = []
        self.lm_head.register_forward_pre_hook(
            lambda _m, args: self.head_calls.append(args[0].shape[-2])
        )

    @property
    def module(self):
        return self

    def forward(self, input_ids, cu_seq_lens_q=None, logits_to_keep=0, **kwargs):
        group = sp.resolve_group(None)
        use_sp = group is not None and dist.is_initialized() and dist.get_world_size(group) > 1
        self.seen_sp_sizes.append(dist.get_world_size(group) if use_sp else 1)

        x = self.proj(self.embed(input_ids))  # [1, S_loc, H]
        if use_sp:
            # Split channels across SP group, compute packed causal cumsum on full seq, scatter back.
            full = sp._gather_positions(x, group)  # [1, S_full, H_loc]
        else:
            full = x
        if cu_seq_lens_q is not None and cu_seq_lens_q.numel() > 2:
            cu = cu_seq_lens_q.tolist()
            parts = [full[:, s0:s1].cumsum(dim=1) for s0, s1 in zip(cu[:-1], cu[1:]) if s1 > s0]
            out_full = torch.cat(parts, dim=1)
        else:
            out_full = full.cumsum(dim=1)
        out = sp._scatter_positions(out_full, group) if use_sp else out_full
        h = self.model.norm(out)
        if logits_to_keep:
            return SimpleNamespace(logits=self.lm_head(h[:, -logits_to_keep:]))
        return SimpleNamespace(logits=self.lm_head(h))

    def set_gradient_accumulation_boundary(self, _last):
        pass

    def backward(self, loss):
        loss.backward()


def _make_datum(seed: int, length: int, active_mask: list[float] | None = None,
                resp_weight: float | None = None, route_layers: int = 0) -> Datum:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, 18, (length,), generator=g)
    tgt = ids.roll(-1)
    if active_mask is None:
        adv = torch.zeros(length, dtype=torch.float32)
        adv[length // 2 :] = torch.linspace(-1.0, 1.0, length - length // 2)
    else:
        adv = torch.tensor(active_mask, dtype=torch.float32)
    old = torch.full((length,), -2.2, dtype=torch.float32)
    inputs = {
        "target_tokens": TensorData.from_torch(tgt),
        "advantages": TensorData.from_torch(adv),
        "logprobs": TensorData.from_torch(old),
    }
    if resp_weight is not None:
        inputs["resp_weight"] = TensorData.from_torch(torch.tensor([resp_weight], dtype=torch.float64))
    if route_layers > 0:
        rr = torch.randint(0, 4, (length, route_layers, 2), dtype=torch.int16, generator=g)
        inputs["routed_experts"] = TensorData.from_torch(rr)
    return Datum(ModelInput.from_ints(ids.tolist()), inputs)


def _worker_dynamic_sp_and_cross_rank_pack(rank: int, uri: str):
    """4-rank distributed parity test:
    Compare static SP=1 reference vs:
      (a) static SP=4 with cross-rank group packing (multi-owner Pack)
      (b) dynamic SP tiers=(1, 2, 4) with mixed short/medium/long datums
      (c) dynamic SP + active_tokens_only + KERNEL_RL_DYNAMIC_HEAD_CHUNKS=1
    """
    os.environ.update(GLOO_SOCKET_IFNAME="lo", WORLD_SIZE="4", RANK=str(rank))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=4)
    try:
        sp_groups = sp.create_tier_groups((1, 2, 4))

        # 8 active datums across 4 ranks (global resp_weight = 4 / 8 = 0.5 each):
        # Mix of short (<=6 -> SP=1), medium (<=12 -> SP=2), and long (16 -> SP=4).
        # Rank 0 owns [16, 4], Rank 1 owns [10, 5], Rank 2 owns [12, 4], Rank 3 owns [6, 5].
        spec_by_rank = {
            0: [(101, 16), (102, 4)],
            1: [(201, 10), (202, 5)],
            2: [(301, 12), (302, 4)],
            3: [(401, 6), (402, 5)],
        }
        my_data = [_make_datum(seed, length, resp_weight=0.5) for seed, length in spec_by_rank[rank]]

        def run_mode(tiers, pack_tokens, local_tokens, active_only, dyn_head):
            torch.manual_seed(1234)
            engine = _ToyCausalSPEngine()
            client = object.__new__(LocalTrainingClient)
            client._inference_only = False
            client._has_value_head = False
            client._const_len_pinned = True
            client._dr_grpo_const_len = 8
            client._tokenizer = SimpleNamespace(pad_token_id=0)
            client._sp_size = max(tiers)
            client._sp_tiers = tiers
            client._sp_groups = {s: sp_groups[s] for s in tiers}
            client._sp_group, client._sp_cpu_group = sp_groups[max(tiers)]
            client.engine = engine
            client.device = torch.device("cpu")
            env = {
                "KERNEL_RL_PACK_TOKENS": str(pack_tokens),
                "KERNEL_RL_HEAD_CHUNKS": "4",
                "KERNEL_RL_ROUTER_REPLAY": "0",
                "KERNEL_RL_SP_LOCAL_TOKENS": str(local_tokens),
                "KERNEL_RL_DYNAMIC_HEAD_CHUNKS": "1" if dyn_head else "0",
                "KERNEL_RL_HEAD_CHUNK_TOKENS": "8",
            }
            cfg = {"active_tokens_only": active_only}
            with patch.dict(os.environ, env):
                out = asyncio.run(client.forward_backward_async(my_data, loss_fn_config=cfg)).result()
            grads = [p.grad.clone() for p in engine.parameters()]
            for g in grads:
                dist.all_reduce(g)
            loss_t = torch.tensor([out.metrics["loss"]], dtype=torch.float64)
            dist.all_reduce(loss_t)
            return loss_t.item(), grads, engine.seen_sp_sizes, len(engine.head_calls)

        # Reference: pure SP=1 (no SP, pack_tokens=20)
        ref_loss, ref_grads, ref_sp, _ = run_mode((1,), pack_tokens=20, local_tokens=20, active_only=False, dyn_head=False)
        assert set(ref_sp) == {1}

        # (a) Static SP=4 with cross-rank multi-owner packing (pack_tokens=24):
        # Total tokens = 62 -> packs across all 4 ranks into 3 packs (not 4+ single-rank packs!)
        sp4_loss, sp4_grads, sp4_sp, _ = run_mode((4,), pack_tokens=24, local_tokens=6, active_only=False, dyn_head=False)
        assert set(sp4_sp) == {4}
        assert len(sp4_sp) == 3, f"Expected 3 cross-rank packs for 62 tokens @ budget 24, got {len(sp4_sp)}"
        torch.testing.assert_close(torch.tensor(sp4_loss), torch.tensor(ref_loss), atol=1e-5, rtol=1e-5)
        for g_a, g_b in zip(sp4_grads, ref_grads):
            torch.testing.assert_close(g_a, g_b, atol=1e-5, rtol=1e-5)

        # (b) Dynamic SP tiers=(1, 2, 4) with local_tokens=6, pack_tokens=24:
        #   len=16 -> SP=4 (1 wave)
        #   len=10, 12 -> SP=2 (1 wave: group 0 has 10, group 1 has 12)
        #   len=4, 5, 4, 6, 5 -> SP=1 (1-2 waves, zero SP comm!)
        dyn_loss, dyn_grads, dyn_sp, dyn_head_static = run_mode(
            (1, 2, 4), pack_tokens=24, local_tokens=6, active_only=True, dyn_head=False
        )
        assert 1 in dyn_sp and 2 in dyn_sp and 4 in dyn_sp, f"Expected tiers 1,2,4 in {dyn_sp}"
        torch.testing.assert_close(torch.tensor(dyn_loss), torch.tensor(ref_loss), atol=1e-5, rtol=1e-5)
        for g_a, g_b in zip(dyn_grads, ref_grads):
            torch.testing.assert_close(g_a, g_b, atol=1e-5, rtol=1e-5)

        # (c) Dynamic SP + Dynamic HEAD_CHUNKS=1: exact parity with fewer lm_head calls!
        dh_loss, dh_grads, _, dyn_head_opt = run_mode(
            (1, 2, 4), pack_tokens=24, local_tokens=6, active_only=True, dyn_head=True
        )
        assert dyn_head_opt < dyn_head_static, f"Expected fewer head calls: {dyn_head_opt} vs {dyn_head_static}"
        torch.testing.assert_close(torch.tensor(dh_loss), torch.tensor(ref_loss), atol=1e-5, rtol=1e-5)
        for g_a, g_b in zip(dh_grads, ref_grads):
            torch.testing.assert_close(g_a, g_b, atol=1e-5, rtol=1e-5)

        # (d) Multi-owner Pack prepare() with router_replay=True: verify tokens & routes
        #     assembled from multiple owners match exact concatenated ground truth.
        sp4_dev, sp4_cpu = sp_groups[4]
        rr_per = []
        if rank == 1:
            rr_per.append((
                torch.tensor([11, 12, 13]), torch.tensor([12, 13, 14]),
                None, None, 3, None, None, None,
                torch.tensor([[[1, 2]], [[3, 4]], [[5, 6]]], dtype=torch.int16),
            ))
        if rank == 3:
            rr_per.append((
                torch.tensor([21, 22]), torch.tensor([22, 23]),
                None, None, 2, None, None, None,
                torch.tensor([[[7, 8]], [[9, 10]]], dtype=torch.int16),
            ))
        multi_pack = sp.Pack(owner=0, indices=[0, 0], lengths=[3, 2], route_shape=(1, 2), owners=(1, 3), sp_size=4)
        with patch.object(sp.router_replay, "begin") as mock_begin:
            args_rr, tgts_rr, slots_rr = sp.prepare(
                multi_pack, rr_per, "cpu", 0, 0, True, sp4_cpu, active_only=False
            )
            assert slots_rr == [(0, 0), (0, 3)]
            assert args_rr["cu_seq_lens_q"].tolist() == [0, 3, 5, 8]
            expected_ids = [[11, 12], [13, 21], [22, 0], [0, 0]][rank]
            expected_tgts = [[12, 13], [14, 22], [23, 0], [0, 0]][rank]
            expected_routes = [
                [[[1, 2]], [[3, 4]]],
                [[[5, 6]], [[7, 8]]],
                [[[9, 10]], [[-1, -1]]],
                [[[-1, -1]], [[-1, -1]]],
            ][rank]
            assert args_rr["input_ids"][0].tolist() == expected_ids
            assert tgts_rr.tolist() == expected_tgts
            assert mock_begin.call_args.args[0].tolist() == expected_routes
    finally:
        dist.destroy_process_group()


def _cpu_flash_attn_varlen(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0, softmax_scale=None, causal=True):
    """Exact CPU PyTorch replacement for flash_attn_varlen_func (GQA + causal + packed)."""
    hq, hkv = q.shape[1], k.shape[1]
    scale = softmax_scale if softmax_scale is not None else (q.shape[-1] ** -0.5)
    cu = cu_q.tolist()
    outs = []
    for s0, s1 in zip(cu[:-1], cu[1:]):
        L = s1 - s0
        if L <= 0:
            continue
        qs = q[s0:s1].transpose(0, 1)  # [Hq, L, D]
        ks = k[s0:s1].transpose(0, 1).repeat_interleave(hq // hkv, dim=0)
        vs = v[s0:s1].transpose(0, 1).repeat_interleave(hq // hkv, dim=0)
        scores = torch.matmul(qs, ks.transpose(-1, -2)) * scale
        if causal:
            mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=q.device), diagonal=1)
            scores = scores.masked_fill(mask, -float("inf"))
        attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        outs.append(torch.matmul(attn, vs).transpose(0, 1))
    return torch.cat(outs, dim=0)


class _CPUSparseAttnFn:
    """Exact CPU PyTorch replacement for _QSASparseAttnFn (selected blocks + local causal tail)."""

    @staticmethod
    def apply(q_suf, k, v, sel_blocks, scaling, start_q, compress_ratio):
        # q_suf: [L - start_q, Hq, D], k/v: [L, Hkv, D], sel_blocks: [L - start_q, topk]
        m, hq, _ = q_suf.shape
        L, hkv, _ = k.shape
        ks = k.repeat_interleave(hq // hkv, dim=1)  # [L, Hq, D]
        vs = v.repeat_interleave(hq // hkv, dim=1)
        rows = []
        for i in range(m):
            t = start_q + i
            allow = torch.zeros(L, dtype=torch.bool, device=q_suf.device)
            for b in sel_blocks[i].tolist():
                allow[b * compress_ratio : (b + 1) * compress_ratio] = True
            # Local partial block up to t (inclusive)
            tail_start = (t // compress_ratio) * compress_ratio
            allow[tail_start : t + 1] = True
            allow[t + 1 :] = False
            idx = allow.nonzero().flatten()
            qi = q_suf[i]  # [Hq, D]
            ki = ks[idx]   # [K, Hq, D]
            vi = vs[idx]   # [K, Hq, D]
            sc = (qi.unsqueeze(0) * ki).sum(dim=-1) * scaling  # [K, Hq]
            w = torch.softmax(sc.float(), dim=0).to(q_suf.dtype)
            rows.append((w.unsqueeze(-1) * vi).sum(dim=0))
        return torch.stack(rows, dim=0)


def _worker_qwen4_sp_collectives_parity(rank: int, uri: str):
    """4-rank parity test on a REAL Qwen4ExpForCausalLM (GDN + QSA + PLE + MoE):
    Verifies forward outputs AND all backward gradients (including conv1d, GDN,
    QSA KV all_gather, QSA sparse indexer, PLE dilated short_conv) match SP=1
    under BOTH SP=4 and dynamic SP switching (SP=4 -> SP=2 -> SP=1), with
    packed multi-sequence inputs crossing rank boundaries + gradient checkpointing.
    """
    os.environ.update(GLOO_SOCKET_IFNAME="lo", WORLD_SIZE="4", RANK=str(rank))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=4)
    try:
        import sys
        import types
        from transformers.models.qwen4_exp import modeling_qwen4_exp
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

        # Provide CPU flash_attn stub so _qsa_packed_attention_core runs end-to-end on CPU.
        fake_fa = types.ModuleType("flash_attn")
        fake_fa.flash_attn_varlen_func = _cpu_flash_attn_varlen

        # 4 layers: 2 GDN (Hk=4, Hv=8 -> 2x delayed repeat!) + 2 QSA (Hq=8, Hkv=2 -> 4x KV all_gather!)
        # + PLE on layer 0 (dilated short conv1d with halo!).
        cfg = Qwen4ExpTextConfig(
            vocab_size=64,
            bos_token_id=0,
            eos_token_id=0,
            hidden_size=32,
            hc_count=2,
            hc_lowrank=8,
            num_hidden_layers=4,
            layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
            full_attention_interval=2,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=8,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts=4,
            num_experts_per_tok=2,
            # Trigger sparse QSA indexer path for seq_len > dense_limit = 2*4 + 3 = 11
            indexer_budget=8,
            indexer_compress_ratio=4,
            indexer_head_dim=8,
            indexer_kv_heads=1,
            indexer_n_heads=2,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=64,
            make_ngram_vocab_size_divisible_by=8,
            split_ngram_parts=1,
            ple_embed_dim=16,
            ple_conv_kernel_size=4,
            ple_layer_ids=[1],
            partial_rotary_factor=0.5,
            rope_parameters={
                "mrope_interleaved": True,
                "mrope_section": [1, 1, 0],
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            use_cache=False,
        )
        cfg._experts_implementation = "eager"

        torch.manual_seed(2026)
        ref_model = Qwen4ExpForCausalLM(cfg).float()
        sp_model = copy.deepcopy(ref_model)

        # Install packed training opts on both; SP model gets tier groups (1, 2, 4).
        qwen4_exp_train.install_training_optimizations(ref_model, sp_group=None)
        tier_groups = sp.create_tier_groups((1, 2, 4))
        sp_group_4, _ = tier_groups[4]
        sp_group_2, _ = tier_groups[2]
        qwen4_exp_train.install_training_optimizations(sp_model, sp_group=sp_group_4)

        # Freeze PLE/indexer exactly as in training, and enable reentrant gradient checkpointing.
        qwen4_exp_train.freeze_ple_and_indexer_params(ref_model)
        qwen4_exp_train.freeze_ple_and_indexer_params(sp_model)
        ref_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        sp_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        ref_model.train()
        sp_model.train()

        # Packed multi-sequence input of total length 32 = [13, 7, 12]:
        # - 13 > dense_limit(11) triggers sparse QSA indexer!
        # - 7 crosses rank 1->2 boundary AND starts mid-rank!
        # - 12 > dense_limit(11) crosses rank 2->3 boundary!
        # - Local len = 32 // 4 = 8 >= conv_halo(3) and >= ple_state_len -> exercises halo exchange!
        lengths = [13, 7, 12]
        total = sum(lengths)
        g_in = torch.Generator().manual_seed(77)
        full_ids = torch.randint(1, 60, (1, total), generator=g_in)
        full_pos = torch.cat([torch.arange(L) for L in lengths])[None]
        offsets = torch.tensor([0, 13, 20, 32], dtype=torch.int32)
        seq_idx = torch.arange(len(lengths), dtype=torch.int32).repeat_interleave(torch.tensor(lengths))[None]
        loss_weights = torch.randn((1, total, cfg.vocab_size), generator=g_in)

        pure_gdn = getattr(
            modeling_qwen4_exp.torch_chunk_gated_delta_rule,
            "__wrapped__",
            modeling_qwen4_exp.torch_chunk_gated_delta_rule,
        )
        with patch.dict(sys.modules, {"flash_attn": fake_fa}), \
             patch.object(qwen4_exp_train, "_QSASparseAttnFn", _CPUSparseAttnFn), \
             patch.object(modeling_qwen4_exp, "torch_chunk_gated_delta_rule", pure_gdn):
            # 1) Single-rank reference forward + backward
            ref_out = ref_model(
                input_ids=full_ids,
                position_ids=full_pos,
                cu_seq_lens_q=offsets,
                cu_seq_lens_k=offsets,
                max_length_q=max(lengths),
                max_length_k=max(lengths),
                seq_idx=seq_idx,
            ).logits
            (ref_out * loss_weights).sum().backward()
            ref_grads = {
                name: p.grad.clone()
                for name, p in ref_model.named_parameters()
                if p.requires_grad and p.grad is not None
            }

            # 2) SP=4 forward + backward with collective counters
            s_loc = total // 4
            lo, hi = rank * s_loc, (rank + 1) * s_loc
            local_ids = full_ids[:, lo:hi].contiguous()
            local_pos = full_pos[:, lo:hi].contiguous()
            local_w = loss_weights[:, lo:hi].contiguous()

            a2a_count = 0
            ag_count = 0
            halo_count = 0
            orig_a2a = dist.all_to_all_single
            orig_ag = dist.all_gather_into_tensor
            orig_halo = sp._HaloShift.forward

            def _count_a2a(*args, **kwargs):
                nonlocal a2a_count
                a2a_count += 1
                return orig_a2a(*args, **kwargs)

            def _count_ag(*args, **kwargs):
                nonlocal ag_count
                ag_count += 1
                return orig_ag(*args, **kwargs)

            def _count_halo(ctx, *args, **kwargs):
                nonlocal halo_count
                halo_count += 1
                return orig_halo(ctx, *args, **kwargs)

            with sp.active_group(sp_group_4), \
                 patch.object(dist, "all_to_all_single", side_effect=_count_a2a), \
                 patch.object(dist, "all_gather_into_tensor", side_effect=_count_ag), \
                 patch.object(sp._HaloShift, "forward", side_effect=_count_halo):
                sp_out = sp_model(
                    input_ids=local_ids,
                    position_ids=local_pos,
                    cu_seq_lens_q=offsets,
                    cu_seq_lens_k=offsets,
                    max_length_q=max(lengths),
                    max_length_k=max(lengths),
                    seq_idx=seq_idx,
                ).logits
                torch.testing.assert_close(sp_out, ref_out[:, lo:hi], atol=1e-4, rtol=1e-4)
                (sp_out * local_w).sum().backward()

            # Verify collective reductions:
            # - Halo exchange ran for 2 GDN conv1d + 1 PLE conv1d = 3 in fwd + 3 in GC recompute = 6!
            ple_state_len = sp_model.model.layers[0].ple.short_conv_state_len
            expected_halo = 6 if s_loc >= ple_state_len else 4
            assert halo_count == expected_halo, f"Expected {expected_halo} halo exchanges, got {halo_count}"
            # - A2A count: per pass (2 GDN * 2 + 2 QSA * 2 = 8) * 3 (fwd + recompute + bwd) = 24
            #   (if PLE fell back to A2A due to tiny seq, add 2*3=6). Old code did 78 A2As!
            expected_a2a = 24 if s_loc >= ple_state_len else 30
            assert a2a_count == expected_a2a, f"Expected {expected_a2a} A2A calls (was 78 before opt), got {a2a_count}"
            # - all_gather count:
            #   fwd: 1 PLE input_ids (cached across recompute!) + 2 QSA fused idx_qk
            #        + 1 cached cos/sin (shared across both QSA layers!) + 2 QSA KV = 6
            #   recompute: 0 PLE + 2 QSA fused idx_qk + 0 cos/sin (still cached!) + 2 QSA KV = 4
            #   Total = 10 (old code did 2*4*2 = 16 indexer all_gathers + 2 PLE = 18!)
            assert ag_count == 10, f"Expected 10 all_gather calls (deduped PLE/cos/sin + fused idx_qk + KV), got {ag_count}"

            # Compare EVERY trainable parameter's gradient against SP=1 reference!
            for name, p in sp_model.named_parameters():
                if not p.requires_grad:
                    continue
                g_sum = p.grad.clone() if p.grad is not None else torch.zeros_like(p)
                dist.all_reduce(g_sum, group=sp_group_4)
                ref_g = ref_grads.get(name, torch.zeros_like(p))
                torch.testing.assert_close(
                    g_sum, ref_g, atol=1e-3, rtol=1e-3,
                    msg=f"Gradient mismatch on {name}",
                )

            # 3) Verify dynamic switching on the SAME model instance: SP=4 -> SP=2 -> SP=1!
            sp_model.zero_grad(set_to_none=True)
            with sp.active_group(sp_group_2):
                s2 = total // 2
                r2 = dist.get_rank(sp_group_2)
                out2 = sp_model(
                    input_ids=full_ids[:, r2 * s2 : (r2 + 1) * s2].contiguous(),
                    position_ids=full_pos[:, r2 * s2 : (r2 + 1) * s2].contiguous(),
                    cu_seq_lens_q=offsets,
                    cu_seq_lens_k=offsets,
                    max_length_q=max(lengths),
                    max_length_k=max(lengths),
                    seq_idx=seq_idx,
                ).logits
                torch.testing.assert_close(out2, ref_out[:, r2 * s2 : (r2 + 1) * s2], atol=1e-4, rtol=1e-4)
                (out2 * loss_weights[:, r2 * s2 : (r2 + 1) * s2]).sum().backward()
            for name, p in sp_model.named_parameters():
                if not p.requires_grad:
                    continue
                g_sum = p.grad.clone() if p.grad is not None else torch.zeros_like(p)
                dist.all_reduce(g_sum, group=sp_group_2)
                ref_g = ref_grads.get(name, torch.zeros_like(p))
                torch.testing.assert_close(
                    g_sum, ref_g, atol=1e-3, rtol=1e-3,
                    msg=f"SP=2 dynamic switch grad mismatch on {name}",
                )

            sp_model.zero_grad(set_to_none=True)
            with sp.active_group(None):
                out1 = sp_model(
                    input_ids=full_ids,
                    position_ids=full_pos,
                    cu_seq_lens_q=offsets,
                    cu_seq_lens_k=offsets,
                    max_length_q=max(lengths),
                    max_length_k=max(lengths),
                    seq_idx=seq_idx,
                ).logits
                torch.testing.assert_close(out1, ref_out, atol=1e-4, rtol=1e-4)
                (out1 * loss_weights).sum().backward()
            for name, p in sp_model.named_parameters():
                if not p.requires_grad:
                    continue
                g1 = p.grad if p.grad is not None else torch.zeros_like(p)
                ref_g = ref_grads.get(name, torch.zeros_like(p))
                torch.testing.assert_close(
                    g1, ref_g, atol=1e-3, rtol=1e-3,
                    msg=f"SP=1 dynamic switch grad mismatch on {name}",
                )
    finally:
        dist.destroy_process_group()


# --------------------------------------------------------------------------- #
# Test Cases
# --------------------------------------------------------------------------- #

class DynamicSequenceParallelTests(unittest.TestCase):
    def test_tiers_and_sp2_validation(self):
        q38_cfg = {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "hc_count": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
        }
        for s in (2, 4, 8):
            sp.validate_model(q38_cfg, 32, s)
        with self.assertRaises(ValueError):
            sp.validate_model(q38_cfg, 32, 16)  # 24 % 16 != 0

        with patch.dict(os.environ, {"KERNEL_RL_SP_SIZE": "8", "KERNEL_RL_DYNAMIC_SP": "1"}, clear=False):
            os.environ.pop("KERNEL_RL_SP_TIERS", None)
            self.assertEqual(sp.configured_tiers(8, world=32, config=q38_cfg), (1, 4, 8))
        with patch.dict(os.environ, {"KERNEL_RL_SP_SIZE": "8", "KERNEL_RL_DYNAMIC_SP": "0"}, clear=False):
            self.assertEqual(sp.configured_tiers(8, world=32, config=q38_cfg), (8,))
        with patch.dict(os.environ, {"KERNEL_RL_SP_SIZE": "8", "KERNEL_RL_SP_TIERS": "1,2,4,8"}, clear=False):
            self.assertEqual(sp.configured_tiers(8, world=32, config=q38_cfg), (1, 2, 4, 8))

    def test_cross_rank_packing_and_length_alignment_reduces_waves(self):
        # 32 ranks, 1 datum of 20K per rank -> 8 datums per SP=8 group.
        # Old single-owner per-rank packing created 8 waves of 20K!
        # Cross-rank group packing at budget=65536 packs 3x20K=60K -> ONLY 3 waves!
        by_rank = [[(r, 0, 20_000, ())] for r in range(32)]
        sched_r0 = sp.plan_dynamic_schedule(
            by_rank, 0, tiers=(8,), pack_budget=65_536, local_budget=8_192
        )
        self.assertEqual(len(sched_r0), 3)
        self.assertEqual([sum(p.lengths) for p in sched_r0], [60_000, 60_000, 40_000])
        self.assertTrue(all(p.sp_size == 8 for p in sched_r0))

        # Check descending length alignment across SP groups:
        by_rank_skew = [[] for _ in range(16)]
        by_rank_skew[0] = [(0, 0, 10_000, ())]
        by_rank_skew[7] = [(7, 0, 100_000, ())]
        by_rank_skew[8] = [(8, 0, 100_000, ())]
        by_rank_skew[15] = [(15, 0, 10_000, ())]
        s_g0 = sp.plan_dynamic_schedule(by_rank_skew, 0, tiers=(8,), pack_budget=65_536, local_budget=8_192)
        s_g1 = sp.plan_dynamic_schedule(by_rank_skew, 8, tiers=(8,), pack_budget=65_536, local_budget=8_192)
        # Both groups must run 100K in wave 0 and 10K in wave 1!
        self.assertEqual([sum(p.lengths) for p in s_g0], [100_000, 10_000])
        self.assertEqual([sum(p.lengths) for p in s_g1], [100_000, 10_000])

    def test_sparse_tier_upward_promotion(self):
        # Case 1: Only 2 ranks have a 10K datum, while all 8 SP=4 groups have a 40K datum.
        # Separate: 1 wave SP=1 + 1 wave SP=4 = 2 waves.
        # Merged into SP=4 (budget 64K): 40K + 10K = 50K <= 64K -> ONLY 1 wave! Must promote!
        by_rank = [[] for _ in range(32)]
        for g in range(8):
            by_rank[g * 4].append((g * 4, 0, 40_000, ()))
        by_rank[1].append((1, 0, 10_000, ()))
        by_rank[5].append((5, 0, 10_000, ()))
        sched = sp.plan_dynamic_schedule(
            by_rank, 0, tiers=(1, 4, 8), pack_budget=65_536, local_budget=16_384
        )
        self.assertEqual(len(sched), 1)
        self.assertEqual(sched[0].sp_size, 4)

        # Case 2: All 32 ranks have a 12K datum -> stays at SP=1 in 1 wave (0 SP comm!).
        all_short = [[(r, 0, 12_000, ())] for r in range(32)]
        sched_short = sp.plan_dynamic_schedule(
            all_short, 0, tiers=(1, 4, 8), pack_budget=65_536, local_budget=16_384
        )
        self.assertEqual(len(sched_short), 1)
        self.assertEqual(sched_short[0].sp_size, 1)

    def test_dynamic_sp_and_cross_rank_pack_distributed_parity(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _worker_dynamic_sp_and_cross_rank_pack,
                args=(Path(directory, "store").as_uri(),),
                nprocs=4,
            )

    def test_qwen4_real_model_sp_collectives_and_dynamic_switch_parity(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _worker_qwen4_sp_collectives_parity,
                args=(Path(directory, "store").as_uri(),),
                nprocs=4,
            )


if __name__ == "__main__":
    unittest.main()
