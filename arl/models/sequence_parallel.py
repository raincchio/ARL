"""Ulysses sequence parallelism for packed Qwen3.5-MoE text training.

Each contiguous SP group cooperates on one packed row at a time. The
original data owner computes its PPO loss. The autograd gather sums the
owner's gradient back into the position shards before ZeRO averages parameters.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist

from arl.models import router_replay
from arl.utils import distributed as du


def configured_size():
    legacy = 16 if os.environ.get("KERNEL_RL_SP16") == "1" else 1
    size = int(os.environ.get("KERNEL_RL_SP_SIZE", legacy))
    if size not in (1, 4, 8, 16):
        raise ValueError("SP size must be 1, 4, 8 or 16")
    return size


def enabled():
    return configured_size() > 1


def create_groups(size):
    """Collective on the ZeRO world. All ranks create subgroups in the same order."""
    world = dist.get_world_size()
    if world % size:
        raise ValueError(f"{world} training ranks cannot form groups of {size}")
    if size == world:
        return dist.group.WORLD, du.gloo_group()
    for start in range(0, world, size):
        ranks = list(range(start, start + size))
        device = dist.new_group(ranks)
        cpu = device
        if dist.get_backend() != "gloo":
            cpu = dist.new_group(ranks, backend="gloo", timeout=timedelta(minutes=120))
        if dist.get_rank() in ranks:
            groups = device, cpu
    return groups


class _Exchange(torch.autograd.Function):
    """[local positions, all heads, ...] <-> [all positions, local heads, ...]."""

    @staticmethod
    def forward(ctx, x, inverse, group):
        ctx.inverse = inverse
        ctx.group = group
        world = dist.get_world_size(group)
        seq, heads, *dims = x.shape
        if inverse:
            send = x.reshape(world, seq // world, heads, *dims)
        else:
            send = x.reshape(seq, world, heads // world, *dims).transpose(0, 1)
        send = send.contiguous()
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)
        if inverse:
            return received.transpose(0, 1).reshape(seq // world, world * heads, *dims)
        return received.flatten(0, 1)

    @staticmethod
    def backward(ctx, grad):
        return _Exchange.apply(grad, not ctx.inverse, ctx.group), None, None


def _gather_positions(x, group):
    return _Exchange.apply(x[0], False, group).unsqueeze(0)


def _scatter_positions(x, group):
    return _Exchange.apply(x[0], True, group).unsqueeze(0)


def _full_attention(module, query, key, value, attention_mask, *, cu_seq_lens_q,
                    max_length_q, scaling, group, dropout=0.0, **kwargs):
    from flash_attn import flash_attn_varlen_func

    repeats = max(1, dist.get_world_size(group) // key.shape[1])
    q = _gather_positions(query.transpose(1, 2), group)[0]
    k = _gather_positions(key.repeat_interleave(repeats, dim=1).transpose(1, 2), group)[0]
    v = _gather_positions(value.repeat_interleave(repeats, dim=1).transpose(1, 2), group)[0]
    out = flash_attn_varlen_func(q, k, v, cu_seq_lens_q, cu_seq_lens_q,
                                 max_length_q, max_length_q, dropout,
                                 softmax_scale=scaling, causal=True)
    return _scatter_positions(out.unsqueeze(0), group), None


def _depthwise_conv(kernel, x, weight, bias, *, group, **kwargs):
    # Convolution channels are independent. Give each rank full position
    # history for its own channels, including the packed sequence boundaries.
    full = _gather_positions(x.transpose(1, 2), group).transpose(1, 2)
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    w = weight.chunk(world)[rank]
    b = bias.chunk(world)[rank] if bias is not None else None
    out = kernel(x=full, weight=w, bias=b, **kwargs)
    return _scatter_positions(out.transpose(1, 2), group).transpose(1, 2)


def _delta_rule(kernel, q, k, v, *, g, beta, group, **kwargs):
    q, k, v, g, beta = [_gather_positions(x, group) for x in (q, k, v, g, beta)]
    out, _ = kernel(q, k, v, g=g, beta=beta, **kwargs)
    return _scatter_positions(out, group), None


def validate_model(config, world, size):
    if size not in (4, 8, 16) or world < size or world % size:
        raise ValueError(f"SP size must be 4, 8 or 16 and divide the training rank count (SP={size}, ranks={world})")
    cfg = config.get("text_config", config)
    mt = cfg.get("model_type")
    if mt not in ("qwen3_5_moe", "qwen3_5_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"):
        raise ValueError("SP requires a Qwen3.5-MoE or Qwen4Exp/Qwen4-MoE text model")
    kv = cfg["num_key_value_heads"]
    if (cfg["num_attention_heads"] % size or (kv % size and size % kv)
            or cfg["linear_num_value_heads"] % size):
        raise ValueError(f"Qwen query, KV or linear attention head counts are incompatible with SP{size}")
    if mt in ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"):
        hc_hidden = int(cfg.get("hc_count", 1)) * int(cfg["hidden_size"])
        conv_dim = (int(cfg["linear_num_key_heads"]) * int(cfg["linear_key_head_dim"]) * 2
                    + int(cfg["linear_num_value_heads"]) * int(cfg["linear_value_head_dim"]))
        if hc_hidden % size or conv_dim % size:
            raise ValueError(f"Qwen4Exp HC/conv channel dimensions ({hc_hidden}, {conv_dim}) are incompatible with SP{size}")


def install(model, group):
    from arl.models import qwen4_exp_train
    from transformers import AttentionInterface

    if qwen4_exp_train.is_qwen4_exp_model(model):
        qwen4_exp_train.install_training_optimizations(model, sp_group=group)
        return

    AttentionInterface.register("arl_ulysses", partial(_full_attention, group=group))
    for block in model.model.layers:
        if block.block_type == "full_attention":
            attn = block.self_attn
            # Keep the text model's FlashAttention mask builder and sampling config.
            attn.config = copy.copy(attn.config)
            attn.config._attn_implementation = "arl_ulysses"
        else:
            attn = block.linear_attn
            if attn.causal_conv1d_fn is None:
                raise RuntimeError("SP needs causal-conv1d for packed linear attention")
            attn.causal_conv1d_fn = partial(_depthwise_conv, attn.causal_conv1d_fn, group=group)
            attn.chunk_gated_delta_rule = partial(_delta_rule, attn.chunk_gated_delta_rule, group=group)


@dataclass
class Pack:
    owner: int
    indices: list[int]
    lengths: list[int]
    route_shape: tuple[int, ...]


def schedule(chunks, per, group):
    """Share small descriptors only. Trajectories and full routing stay on their owner."""
    local = []
    for indices in chunks:
        route = next((per[i][8] for i in indices if per[i][8] is not None), None)
        local.append(Pack(dist.get_rank(), indices, [per[i][4] for i in indices],
                          tuple(route.shape[1:]) if route is not None else ()))
    by_rank = du.all_gather_object(local, group=du.gloo_group())
    size = dist.get_world_size(group)
    start = dist.get_rank() - dist.get_rank(group)
    packs = [pack for rows in by_rank[start:start + size] for pack in rows]
    # All ZeRO ranks must enter the same forward/backward and accumulation boundaries.
    # A fully masked substep still needs one zero backward on every ZeRO rank.
    max_steps = max(sum(map(len, by_rank[i:i + size])) for i in range(0, len(by_rank), size))
    return packs + [Pack(-1, [], [], ())] * (max(1, max_steps) - len(packs))


def _scatter_cpu(tensor, owner, local_len, tail, dtype, fill, group):
    # Routed experts can be much larger than the token IDs. Scatter on CPU to
    # avoid staging the full routing tensor on a single accelerator.
    received = torch.empty((local_len, *tail), dtype=dtype)
    parts = None
    if dist.get_rank() == owner:
        missing = local_len * dist.get_world_size(group) - tensor.size(0)
        if missing:
            tensor = torch.cat((tensor, tensor.new_full((missing, *tail), fill)))
        parts = [part.view(torch.uint8) for part in tensor.contiguous().split(local_len)]
    dist.scatter(received.view(torch.uint8), parts, src=owner, group=group)
    return received


def prepare(pack, per, device, pad_id, head_chunks, replay, cpu_group, *, active_only=False):
    world = dist.get_world_size(cpu_group)
    total = sum(pack.lengths)
    local_len = max(1, head_chunks, (total + world - 1) // world)
    padding = local_len * world - total
    lengths = pack.lengths + ([padding] if padding else [])
    offsets = torch.tensor([0, *lengths]).cumsum(0)
    seq_idx = torch.arange(len(lengths), dtype=torch.int32).repeat_interleave(torch.tensor(lengths))
    start = dist.get_rank(cpu_group) * local_len
    positions = torch.arange(start, start + local_len) - offsets[seq_idx[start:start + local_len].long()]
    owned = dist.get_rank() == pack.owner
    tokens = None
    if owned:
        ids = torch.cat([per[i][0] for i in pack.indices])
        targets = torch.cat([per[i][1][:per[i][4]] for i in pack.indices])
        tokens = torch.stack((ids, targets), dim=1)
    if pack.indices:
        tokens = _scatter_cpu(tokens, pack.owner, local_len, (2,), torch.long, pad_id, cpu_group).to(device)
    else:
        tokens = torch.full((local_len, 2), pad_id, dtype=torch.long, device=device)
    if replay:
        routes = None
        if pack.route_shape:
            if owned:
                routes = router_replay.build_index([per[i][8] for i in pack.indices], pack.lengths, "cpu")
            routes = _scatter_cpu(routes, pack.owner, local_len, pack.route_shape, torch.int16, -1, cpu_group).to(device)
        router_replay.begin(routes)
    cu = offsets.to(device=device, dtype=torch.int32)
    args = dict(input_ids=tokens[:, 0].contiguous()[None], position_ids=positions.to(device)[None],
                cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=max(lengths),
                max_length_k=max(lengths), seq_idx=seq_idx.to(device)[None])
    slots = [(0, off) for off in offsets[:len(pack.lengths)].tolist()]
    targets = tokens[:, 1].contiguous()
    if active_only:
        targets[max(0, total - start):] = -1
    return args, targets, slots


class _GatherOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local, group):
        ctx.group = group
        ctx.local_shape = local.shape
        full = local.new_empty((dist.get_world_size(group) * local.size(0), *local.shape[1:]))
        dist.all_gather_into_tensor(full, local.contiguous(), group=group)
        return full

    @staticmethod
    def backward(ctx, grad):
        local = grad.new_empty(ctx.local_shape)
        dist.reduce_scatter_tensor(local, grad.contiguous(), group=ctx.group)
        return local, None


def gather_output(local, total, group):
    return _GatherOutput.apply(local, group)[:total]
