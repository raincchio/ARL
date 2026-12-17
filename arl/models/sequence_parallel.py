"""Ulysses sequence parallelism for packed Qwen3.5-MoE / Qwen4 text training.

Supports both static SP and tiered dynamic SP (e.g. SP in {1, 4, 8} or
{1, 2, 4, 8}), cross-rank bin-packing within each SP group, length-aligned
lockstep scheduling across SP groups, and optimized intra-layer SP collectives
(halo exchange for causal conv1d, fused multi-tensor All-to-All, and KV
all_gather/reduce_scatter when sp_size > num_kv_heads).

Each datum's owner computes PPO loss on its own slice of the packed row. The
autograd gather sums all owners' gradients back into the position shards before
ZeRO averages parameters across the world, keeping gradients invariant to both
cross-rank packing and per-microbatch SP degree.
"""
from __future__ import annotations

import contextlib
import copy
import math
import os
from dataclasses import dataclass
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist

from arl.models import router_replay
from arl.utils import distributed as du

VALID_SP_SIZES = (1, 2, 4, 8, 16)

_ACTIVE_GROUP = None
_HAS_ACTIVE_OVERRIDE = False
_MICROBATCH_CACHE: dict | None = None


def configured_size() -> int:
    legacy = 16 if os.environ.get("KERNEL_RL_SP16") == "1" else 1
    size = int(os.environ.get("KERNEL_RL_SP_SIZE", legacy))
    if size not in VALID_SP_SIZES:
        raise ValueError(f"SP size must be one of {VALID_SP_SIZES} (got {size})")
    return size


def enabled() -> bool:
    return configured_size() > 1


def dynamic_enabled() -> bool:
    """Whether tiered dynamic SP is enabled (default on whenever SP > 1)."""
    if not enabled():
        return False
    raw = os.environ.get("KERNEL_RL_DYNAMIC_SP", "").strip().lower()
    if raw in ("0", "false", "no"):
        return False
    if raw in ("1", "true", "yes"):
        return True
    if os.environ.get("KERNEL_RL_SP_TIERS", "").strip():
        return True
    return True


def is_valid_for_model(config: dict, world: int, size: int) -> bool:
    if size == 1:
        return True
    try:
        validate_model(config, world, size)
    except ValueError:
        return False
    return True


def configured_tiers(
    max_size: int | None = None,
    *,
    world: int | None = None,
    config: dict | None = None,
) -> tuple[int, ...]:
    """Return sorted ascending SP degrees enabled for this run.

    Defaults to ``(1, 4, 8, 16)`` filtered by ``<= max_size`` (e.g. ``(1, 4, 8)``
    for ``max_size=8``, adding only one 4-GPU intra-island communicator while
    ``SP=1`` needs zero extra communicators). Override via ``KERNEL_RL_SP_TIERS``
    (e.g. ``"1,2,4,8"``). Disable with ``KERNEL_RL_DYNAMIC_SP=0``.
    """
    if max_size is None:
        max_size = configured_size()
    if max_size <= 1:
        return (1,)
    if not dynamic_enabled():
        return (max_size,)

    raw_tiers = os.environ.get("KERNEL_RL_SP_TIERS", "").strip()
    if raw_tiers:
        parsed: list[int] = []
        for tok in raw_tiers.split(","):
            tok = tok.strip()
            if not tok:
                continue
            val = int(tok)
            if val not in VALID_SP_SIZES or val > max_size:
                raise ValueError(
                    f"KERNEL_RL_SP_TIERS={raw_tiers!r} contains invalid tier {val} "
                    f"(must be in {VALID_SP_SIZES} and <= max SP {max_size})"
                )
            parsed.append(val)
        if max_size not in parsed:
            parsed.append(max_size)
        candidates = sorted(set(parsed))
    else:
        # Keep communicator count minimal on PPU: SP=1 needs no extra group,
        # and SP=4 aligns with 4-GPU intra-island fabric.
        base = (1, 4, 8, 16) if max_size >= 4 else (1, max_size)
        candidates = sorted({s for s in base if s <= max_size} | {max_size})

    result: list[int] = []
    for s in candidates:
        if s == 1:
            result.append(1)
            continue
        if world is not None and (world < s or world % s != 0):
            continue
        if config is not None and not is_valid_for_model(config, world or s, s):
            continue
        result.append(s)
    if max_size not in result:
        result.append(max_size)
    return tuple(sorted(set(result)))


def local_token_budget(pack_budget: int, max_size: int) -> int:
    """Target per-GPU local token budget used to assign datums to SP tiers.

    Explicit ``KERNEL_RL_SP_LOCAL_TOKENS`` wins; otherwise defaults to
    ``pack_budget // max_size`` so every dynamic tier stays within the same
    per-GPU activation memory envelope as static ``SP=max_size``.
    """
    raw = os.environ.get("KERNEL_RL_SP_LOCAL_TOKENS", "").strip()
    if raw:
        val = int(float(raw))
        if val > 0:
            return val
    if pack_budget > 0:
        return max(1, pack_budget // max(1, max_size))
    return 8192


@contextlib.contextmanager
def active_group(group):
    """Scope the active SP process group (and per-microbatch scratch cache) for fwd+bwd."""
    global _ACTIVE_GROUP, _HAS_ACTIVE_OVERRIDE, _MICROBATCH_CACHE
    prev_group, prev_flag, prev_cache = _ACTIVE_GROUP, _HAS_ACTIVE_OVERRIDE, _MICROBATCH_CACHE
    _ACTIVE_GROUP, _HAS_ACTIVE_OVERRIDE, _MICROBATCH_CACHE = group, True, {}
    try:
        yield
    finally:
        _ACTIVE_GROUP, _HAS_ACTIVE_OVERRIDE, _MICROBATCH_CACHE = prev_group, prev_flag, prev_cache


def resolve_group(default_group):
    """Return the active per-microbatch SP group if set, else ``default_group``."""
    return _ACTIVE_GROUP if _HAS_ACTIVE_OVERRIDE else default_group


def microbatch_cache() -> dict | None:
    """Return the current micro-batch scratch cache (cleared after backward), or None."""
    return _MICROBATCH_CACHE


def create_groups(size: int):
    """Collective on the ZeRO world. All ranks create subgroups in the same order."""
    if size <= 1:
        return None, None
    world = dist.get_world_size()
    if world % size:
        raise ValueError(f"{world} training ranks cannot form groups of {size}")
    if size == world:
        return dist.group.WORLD, du.gloo_group()
    groups = None
    for start in range(0, world, size):
        ranks = list(range(start, start + size))
        device = dist.new_group(ranks)
        cpu = device
        if dist.get_backend() != "gloo":
            cpu = dist.new_group(ranks, backend="gloo", timeout=timedelta(minutes=120))
        if dist.get_rank() in ranks:
            groups = device, cpu
    return groups


def create_tier_groups(tiers: tuple[int, ...] | list[int]) -> dict[int, tuple]:
    """Collective on the ZeRO world. Create nested SP groups for all configured tiers."""
    result: dict[int, tuple] = {}
    for size in sorted(set(int(s) for s in tiers)):
        result[size] = (None, None) if size <= 1 else create_groups(size)
    return result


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


class _ExchangePacked(torch.autograd.Function):
    """Fused multi-tensor Ulysses all-to-all supporting mixed dtypes & head counts.

    Each input tensor has shape ``[S_loc, H_i, *dims_i]`` with ``H_i % world == 0``.
    All tensors are packed into one contiguous ``uint8`` buffer so a single
    ``all_to_all_single`` exchanges them in both forward and backward.
    """

    @staticmethod
    def forward(ctx, group, *tensors):
        world = dist.get_world_size(group)
        ctx.group = group
        ctx.world = world
        meta = []
        send_parts = []
        for t in tensors:
            seq, heads, *dims = t.shape
            h_loc = heads // world
            part = (
                t.reshape(seq, world, h_loc, *dims)
                .transpose(0, 1)
                .contiguous()
                .view(torch.uint8)
                .reshape(world, -1)
            )
            chunk_bytes = part.shape[1]
            meta.append((seq, heads, tuple(dims), t.dtype, chunk_bytes))
            send_parts.append(part)
        ctx.meta = meta
        send = torch.cat(send_parts, dim=1).contiguous()
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)

        outs = []
        off = 0
        for seq, heads, dims, dtype, chunk_bytes in meta:
            h_loc = heads // world
            raw = received[:, off : off + chunk_bytes].contiguous().view(dtype)
            outs.append(raw.reshape(world * seq, h_loc, *dims))
            off += chunk_bytes
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        world = ctx.world
        group = ctx.group
        send_parts = []
        for grad, (seq, heads, dims, dtype, chunk_bytes) in zip(grads, ctx.meta):
            h_loc = heads // world
            if grad is None:
                part = torch.zeros(
                    (world, chunk_bytes), dtype=torch.uint8,
                    device=next(g.device for g in grads if g is not None),
                )
            else:
                part = (
                    grad.reshape(world, seq, h_loc, *dims)
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(world, -1)
                )
            send_parts.append(part)
        send = torch.cat(send_parts, dim=1).contiguous()
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)

        grad_inputs = []
        off = 0
        for grad, (seq, heads, dims, dtype, chunk_bytes) in zip(grads, ctx.meta):
            if grad is None:
                grad_inputs.append(None)
            else:
                h_loc = heads // world
                raw = received[:, off : off + chunk_bytes].contiguous().view(dtype)
                grad_inputs.append(
                    raw.reshape(world, seq, h_loc, *dims)
                    .transpose(0, 1)
                    .reshape(seq, heads, *dims)
                )
            off += chunk_bytes
        return (None, *grad_inputs)


def _gather_positions_packed(tensors, group):
    """Gather positions across ``group`` for multiple ``[1, S_loc, H_i, ...]`` tensors in 1 A2A."""
    outs = _ExchangePacked.apply(group, *[t[0] for t in tensors])
    return tuple(o.unsqueeze(0) for o in outs)


class _GatherKVHeads(torch.autograd.Function):
    """Fused K/V ``all_gather`` + local head slice when ``sp_world > num_kv_heads``.

    Replaces ``repeat_interleave(sp_world // Hkv)`` + 2× ``all_to_all_single``
    with a single ``all_gather_into_tensor`` over the original ``Hkv`` heads
    (backward: single ``reduce_scatter_tensor(SUM)``), cutting KV traffic by
    ``sp_world / Hkv`` (4× for Hkv=2, SP=8; 8× for Hkv=2, SP=16).
    """

    @staticmethod
    def forward(ctx, k, v, group):
        # k, v: [S_loc, Hkv, D]
        sp_w = dist.get_world_size(group)
        sp_r = dist.get_rank(group)
        seq_loc, hkv, head_dim = k.shape
        repeats = sp_w // hkv
        kv_idx = sp_r // repeats
        ctx.group = group
        ctx.sp_w = sp_w
        ctx.seq_loc = seq_loc
        ctx.hkv = hkv
        ctx.head_dim = head_dim
        ctx.kv_idx = kv_idx

        kv = torch.stack((k, v), dim=1).contiguous()  # [S_loc, 2, Hkv, D]
        full_kv = kv.new_empty((sp_w * seq_loc, 2, hkv, head_dim))
        dist.all_gather_into_tensor(full_kv, kv, group=group)
        k_out = full_kv[:, 0, kv_idx : kv_idx + 1, :].contiguous()
        v_out = full_kv[:, 1, kv_idx : kv_idx + 1, :].contiguous()
        return k_out, v_out

    @staticmethod
    def backward(ctx, grad_k, grad_v):
        dtype = grad_k.dtype if grad_k is not None else grad_v.dtype
        device = grad_k.device if grad_k is not None else grad_v.device
        full_grad = torch.zeros(
            (ctx.sp_w * ctx.seq_loc, 2, ctx.hkv, ctx.head_dim),
            dtype=dtype,
            device=device,
        )
        if grad_k is not None:
            full_grad[:, 0, ctx.kv_idx : ctx.kv_idx + 1, :] = grad_k
        if grad_v is not None:
            full_grad[:, 1, ctx.kv_idx : ctx.kv_idx + 1, :] = grad_v
        local_grad = full_grad.new_empty((ctx.seq_loc, 2, ctx.hkv, ctx.head_dim))
        dist.reduce_scatter_tensor(local_grad, full_grad, op=dist.ReduceOp.SUM, group=ctx.group)
        return local_grad[:, 0], local_grad[:, 1], None


def _gather_kv_heads(k, v, group):
    """Gather K, V (``[S_loc, Hkv, D]``) across ``group`` into ``[S_full, 1, D]`` per rank."""
    return _GatherKVHeads.apply(k, v, group)


class _HaloShift(torch.autograd.Function):
    """Shift the last ``halo`` tokens of ``x`` (``[B, C, S_loc]``) from rank ``r-1`` to ``r``.

    Replaces two full-sequence Ulysses All-to-Alls for depthwise causal conv1d
    with a single P2P neighbor exchange of ``halo`` tokens (e.g. 3 tokens = ~60 KB).
    """

    @staticmethod
    def forward(ctx, x, halo: int, group):
        ctx.group = group
        ctx.halo = halo
        ctx.x_shape = x.shape
        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        recv = x.new_zeros((x.shape[0], x.shape[1], halo))
        ops = []
        if rank + 1 < world:
            send = x[:, :, -halo:].contiguous()
            ops.append(dist.P2POp(dist.isend, send, group=group, group_peer=rank + 1))
        if rank > 0:
            ops.append(dist.P2POp(dist.irecv, recv, group=group, group_peer=rank - 1))
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        return recv

    @staticmethod
    def backward(ctx, grad_recv):
        group = ctx.group
        halo = ctx.halo
        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        grad_tail = grad_recv.new_zeros((ctx.x_shape[0], ctx.x_shape[1], halo))
        ops = []
        if rank > 0:
            send = grad_recv.contiguous()
            ops.append(dist.P2POp(dist.isend, send, group=group, group_peer=rank - 1))
        if rank + 1 < world:
            ops.append(dist.P2POp(dist.irecv, grad_tail, group=group, group_peer=rank + 1))
        if ops:
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        grad_x = grad_recv.new_zeros(ctx.x_shape)
        if rank + 1 < world:
            grad_x[:, :, -halo:] = grad_tail
        return grad_x, None, None


def _halo_shift_right(x: torch.Tensor, halo: int, group) -> torch.Tensor:
    return _HaloShift.apply(x, halo, group)


def _full_attention(module, query, key, value, attention_mask, *, cu_seq_lens_q,
                    max_length_q, scaling, group, dropout=0.0, **kwargs):
    from flash_attn import flash_attn_varlen_func

    group = resolve_group(group)
    if group is None or not dist.is_initialized() or dist.get_world_size(group) <= 1:
        q = query.transpose(1, 2)[0]
        k = key.transpose(1, 2)[0]
        v = value.transpose(1, 2)[0]
        out = flash_attn_varlen_func(q, k, v, cu_seq_lens_q, cu_seq_lens_q,
                                     max_length_q, max_length_q, dropout,
                                     softmax_scale=scaling, causal=True)
        return out.unsqueeze(0), None

    sp_w = dist.get_world_size(group)
    q_t = query.transpose(1, 2)
    k_t = key.transpose(1, 2)
    v_t = value.transpose(1, 2)
    if sp_w > key.shape[1] and sp_w % key.shape[1] == 0:
        q = _gather_positions(q_t, group)[0]
        k, v = _gather_kv_heads(k_t[0], v_t[0], group)
    else:
        q, k, v = [t[0] for t in _gather_positions_packed((q_t, k_t, v_t), group)]
    out = flash_attn_varlen_func(q, k, v, cu_seq_lens_q, cu_seq_lens_q,
                                 max_length_q, max_length_q, dropout,
                                 softmax_scale=scaling, causal=True)
    return _scatter_positions(out.unsqueeze(0), group), None


def _depthwise_conv(kernel, x, weight, bias, *, group, **kwargs):
    group = resolve_group(group)
    if group is None or not dist.is_initialized() or dist.get_world_size(group) <= 1:
        return kernel(x=x, weight=weight, bias=bias, **kwargs)
    # Convolution channels are independent. Give each rank full position
    # history for its own channels, including the packed sequence boundaries.
    full = _gather_positions(x.transpose(1, 2), group).transpose(1, 2)
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    w = weight.chunk(world)[rank]
    b = bias.chunk(world)[rank] if bias is not None else None
    out = kernel(x=full, weight=w, bias=b, **kwargs)
    return _scatter_positions(out.transpose(1, 2), group).transpose(1, 2)


def _delta_rule(kernel, q, k, v, *, g, beta, group, **kwargs):
    group = resolve_group(group)
    if group is None or not dist.is_initialized() or dist.get_world_size(group) <= 1:
        return kernel(q, k, v, g=g, beta=beta, **kwargs)
    q, k, v, g, beta = _gather_positions_packed((q, k, v, g, beta), group)
    out, _ = kernel(q, k, v, g=g, beta=beta, **kwargs)
    return _scatter_positions(out, group), None


def validate_model(config, world, size):
    if size not in (2, 4, 8, 16) or world < size or world % size:
        raise ValueError(f"SP size must be 2, 4, 8 or 16 and divide the training rank count (SP={size}, ranks={world})")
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
    owners: tuple[int, ...] | None = None
    sp_size: int = 0

    def datum_owners(self) -> tuple[int, ...]:
        if self.owners is not None:
            return self.owners
        return (self.owner,) * len(self.indices)

    def local_slots(
        self, rank: int, slots: list[tuple[int, int]]
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Return ``(indices, slots)`` belonging to ``rank`` in this pack."""
        if not self.indices:
            return [], []
        if self.owners is None:
            return (self.indices, slots) if self.owner == rank else ([], [])
        idxs: list[int] = []
        own_slots: list[tuple[int, int]] = []
        for o, idx, sl in zip(self.owners, self.indices, slots):
            if o == rank:
                idxs.append(idx)
                own_slots.append(sl)
        return idxs, own_slots


def _pack_group_items(
    items: list[tuple[int, int, int, tuple[int, ...]]],
    budget: int,
    leader: int,
    sp_size: int,
) -> list[Pack]:
    """Bin-pack ``(owner, idx, length, route_shape)`` items within an SP group (FFD)
    and sort the resulting packs descending by total length for lockstep alignment."""
    if not items:
        return []
    ordered = sorted(items, key=lambda x: (-x[2], x[0], x[1]))
    if budget <= 0:
        bins = [[item] for item in ordered]
    else:
        bins: list[list[tuple[int, int, int, tuple[int, ...]]]] = []
        fills: list[int] = []
        for item in ordered:
            length = item[2]
            for bi, fill in enumerate(fills):
                if fill + length <= budget:
                    bins[bi].append(item)
                    fills[bi] = fill + length
                    break
            else:
                bins.append([item])
                fills.append(length)

    packs: list[Pack] = []
    for b in bins:
        owners_list = [x[0] for x in b]
        indices = [x[1] for x in b]
        lengths = [x[2] for x in b]
        route_shape = next((x[3] for x in b if x[3]), ())
        unique_owners = set(owners_list)
        if len(unique_owners) == 1:
            packs.append(Pack(owners_list[0], indices, lengths, route_shape, None, sp_size))
        else:
            packs.append(Pack(leader, indices, lengths, route_shape, tuple(owners_list), sp_size))
    # Sort descending by total pack length so all SP groups align long-with-long.
    packs.sort(key=lambda p: (-sum(p.lengths), p.owner))
    return packs


def _tier_pack_budget(tier_sp: int, max_sp: int, pack_budget: int, local_budget: int) -> int:
    """Packing token budget for a given SP tier."""
    if pack_budget <= 0:
        return 0
    cap = tier_sp * local_budget
    if tier_sp >= max_sp:
        return max(pack_budget, cap)
    return min(pack_budget, cap)


def _tier_assign_limit(tier_sp: int, local_budget: int) -> int:
    """Maximum single-datum length eligible for ``tier_sp``."""
    return tier_sp * local_budget


def _plan_tier_groups(
    items_by_rank: list[list[tuple[int, int, int, tuple[int, ...]]]],
    tier_sp: int,
    tier_budget: int,
) -> tuple[list[list[Pack]], int]:
    """Pack per-rank items into groups of ``tier_sp`` and return ``(group_packs, max_waves)``."""
    world = len(items_by_rank)
    group_packs: list[list[Pack]] = []
    for start in range(0, world, tier_sp):
        pooled = [item for r in range(start, start + tier_sp) for item in items_by_rank[r]]
        group_packs.append(_pack_group_items(pooled, tier_budget, start, tier_sp))
    max_waves = max((len(gp) for gp in group_packs), default=0)
    return group_packs, max_waves


def plan_dynamic_schedule(
    by_rank_items: list[list[tuple[int, int, int, tuple[int, ...]]]],
    rank: int,
    *,
    tiers: tuple[int, ...],
    pack_budget: int,
    local_budget: int,
) -> list[Pack]:
    """Pure deterministic planner for cross-rank group packing & tiered dynamic SP.

    1. Assigns every datum to the smallest tier ``s`` with ``len <= s * local_budget``.
    2. Promotes a smaller tier upward into the next tier whenever merging strictly
       reduces total micro-batch waves across the world (eliminating sparse-tier
       ZeRO-3 AllGather waves while preserving strict subgroup locality).
    3. Packs datums across all ranks within each SP group (FFD) and sorts packs
       descending by total length to eliminate cross-group straggler bubbles.
    4. Emits tiers from largest SP to smallest SP so peak memory shapes run first.
    """
    world = len(by_rank_items)
    sorted_tiers = tuple(sorted(set(tiers)))
    max_sp = sorted_tiers[-1]

    # Bucket per-rank items by their initial minimal legal tier.
    tier_items: dict[int, list[list[tuple[int, int, int, tuple[int, ...]]]]] = {
        s: [[] for _ in range(world)] for s in sorted_tiers
    }
    for r, items in enumerate(by_rank_items):
        for item in items:
            length = item[2]
            chosen = max_sp
            for s in sorted_tiers:
                if length <= _tier_assign_limit(s, local_budget):
                    chosen = s
                    break
            tier_items[chosen][r].append(item)

    # Sparse-tier upward promotion: merge tier s -> s_next iff strictly fewer waves.
    # Because s divides s_next, every rank in an s-group stays inside the same s_next-group.
    for ti in range(len(sorted_tiers) - 1):
        s_cur = sorted_tiers[ti]
        s_next = sorted_tiers[ti + 1]
        cur_budget = _tier_pack_budget(s_cur, max_sp, pack_budget, local_budget)
        next_budget = _tier_pack_budget(s_next, max_sp, pack_budget, local_budget)
        _, waves_cur = _plan_tier_groups(tier_items[s_cur], s_cur, cur_budget)
        if waves_cur == 0:
            continue
        _, waves_next = _plan_tier_groups(tier_items[s_next], s_next, next_budget)
        merged_items = [
            tier_items[s_cur][r] + tier_items[s_next][r] for r in range(world)
        ]
        _, waves_merged = _plan_tier_groups(merged_items, s_next, next_budget)
        if waves_merged < waves_cur + waves_next:
            tier_items[s_next] = merged_items
            tier_items[s_cur] = [[] for _ in range(world)]

    # Build final lockstep schedule (largest SP tier first for clean allocator reuse).
    schedule_packs: list[Pack] = []
    for s in reversed(sorted_tiers):
        t_budget = _tier_pack_budget(s, max_sp, pack_budget, local_budget)
        group_packs, max_waves = _plan_tier_groups(tier_items[s], s, t_budget)
        if max_waves == 0:
            continue
        my_group_idx = rank // s
        my_packs = group_packs[my_group_idx]
        pad_count = max_waves - len(my_packs)
        schedule_packs.extend(my_packs)
        if pad_count > 0:
            schedule_packs.extend(Pack(-1, [], [], (), None, s) for _ in range(pad_count))

    if not schedule_packs:
        # Fully inactive substep: run 1 zero-loss dummy at the cheapest tier (SP=1 if available).
        schedule_packs.append(Pack(-1, [], [], (), None, sorted_tiers[0]))
    return schedule_packs


def schedule(chunks, per, group):
    """Legacy single-owner pack scheduler (with cross-group length alignment)."""
    local = []
    size = dist.get_world_size(group)
    for indices in chunks:
        route = next((per[i][8] for i in indices if per[i][8] is not None), None)
        local.append(Pack(dist.get_rank(), indices, [per[i][4] for i in indices],
                          tuple(route.shape[1:]) if route is not None else (), None, size))
    by_rank = du.all_gather_object(local, group=du.gloo_group())
    start = dist.get_rank() - dist.get_rank(group)
    packs = [pack for rows in by_rank[start:start + size] for pack in rows]
    packs.sort(key=lambda p: (-sum(p.lengths), p.owner))
    # All ZeRO ranks must enter the same forward/backward and accumulation boundaries.
    # A fully masked substep still needs one zero backward on every ZeRO rank.
    max_steps = max(sum(map(len, by_rank[i:i + size])) for i in range(0, len(by_rank), size))
    return packs + [Pack(-1, [], [], (), None, size)] * (max(1, max_steps) - len(packs))


def schedule_dynamic(
    per,
    pack_budget: int,
    tiers: tuple[int, ...],
    local_budget: int,
) -> list[Pack]:
    """Share tiny datum descriptors across the world and plan cross-rank packed + dynamic SP."""
    rank = dist.get_rank()
    local_items = [
        (rank, i, int(p[4]), tuple(p[8].shape[1:]) if p[8] is not None else ())
        for i, p in enumerate(per)
    ]
    by_rank = du.all_gather_object(local_items, group=du.gloo_group())
    return plan_dynamic_schedule(
        by_rank,
        rank,
        tiers=tiers,
        pack_budget=pack_budget,
        local_budget=local_budget,
    )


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


def _assemble_multi_owner_cpu(
    pack: Pack,
    per,
    total: int,
    tail: tuple[int, ...],
    dtype: torch.dtype,
    fill: int,
    cpu_group,
    extract_fn,
) -> torch.Tensor | None:
    """Gather owned slices from multiple owners within one SP group onto group rank 0 (CPU)."""
    rank = dist.get_rank()
    sp_rank = dist.get_rank(cpu_group)
    leader = rank - sp_rank
    owners = pack.datum_owners()

    # Map each owner -> list of (offset_in_pack, datum_idx, length)
    by_owner: dict[int, list[tuple[int, int, int]]] = {}
    off = 0
    for o, idx, length in zip(owners, pack.indices, pack.lengths):
        by_owner.setdefault(o, []).append((off, idx, length))
        off += length

    full = torch.full((total, *tail), fill, dtype=dtype) if rank == leader else None
    for o in sorted(by_owner):
        entries = by_owner[o]
        n_rows = sum(length for _, _, length in entries)
        if o == leader:
            if rank == leader:
                for pos, idx, length in entries:
                    chunk = extract_fn(per[idx], length)
                    if chunk is not None:
                        full[pos : pos + length] = chunk
        else:
            if rank == o:
                buf = torch.full((n_rows, *tail), fill, dtype=dtype)
                cur = 0
                for _, idx, length in entries:
                    chunk = extract_fn(per[idx], length)
                    if chunk is not None:
                        buf[cur : cur + length] = chunk
                    cur += length
                dist.send(buf.contiguous().view(torch.uint8), dst=leader, group=cpu_group)
            elif rank == leader:
                buf = torch.empty((n_rows, *tail), dtype=dtype)
                dist.recv(buf.view(torch.uint8), src=o, group=cpu_group)
                cur = 0
                for pos, _, length in entries:
                    full[pos : pos + length] = buf[cur : cur + length]
                    cur += length
    return full


def _extract_tokens(entry, length: int) -> torch.Tensor:
    return torch.stack((entry[0], entry[1][:length]), dim=1)


def _extract_route(entry, length: int) -> torch.Tensor | None:
    rr = entry[8]
    if rr is None:
        return None
    return rr[:length].to(device="cpu", dtype=torch.int16)


def prepare(pack, per, device, pad_id, head_chunks, replay, cpu_group, *, active_only=False):
    world = dist.get_world_size(cpu_group) if cpu_group is not None else 1
    sp_rank = dist.get_rank(cpu_group) if cpu_group is not None else 0
    total = sum(pack.lengths)
    local_len = max(1, head_chunks, (total + world - 1) // world)
    padding = local_len * world - total
    lengths = pack.lengths + ([padding] if padding else [])
    offsets = torch.tensor([0, *lengths]).cumsum(0)
    seq_idx = torch.arange(len(lengths), dtype=torch.int32).repeat_interleave(torch.tensor(lengths))
    start = sp_rank * local_len
    positions = torch.arange(start, start + local_len) - offsets[seq_idx[start:start + local_len].long()]

    rank = dist.get_rank() if dist.is_initialized() else 0
    owners = pack.datum_owners() if pack.indices else ()
    unique_owners = set(owners)
    multi_owner = len(unique_owners) > 1

    if world == 1:
        if pack.indices:
            ids = torch.cat([per[i][0] for i in pack.indices])
            targets = torch.cat([per[i][1][:per[i][4]] for i in pack.indices])
            tokens = torch.stack((ids, targets), dim=1)
            if padding:
                tokens = torch.cat((tokens, tokens.new_full((padding, 2), pad_id)))
            tokens = tokens.to(device)
        else:
            tokens = torch.full((local_len, 2), pad_id, dtype=torch.long, device=device)
        if replay:
            routes = None
            if pack.route_shape and pack.indices:
                routes = router_replay.build_index([per[i][8] for i in pack.indices], pack.lengths, "cpu")
                if padding:
                    routes = torch.cat((routes, routes.new_full((padding, *pack.route_shape), -1)))
                routes = routes.to(device)
            router_replay.begin(routes)
    else:
        leader = rank - sp_rank
        if pack.indices:
            if multi_owner:
                tokens_full = _assemble_multi_owner_cpu(
                    pack, per, total, (2,), torch.long, pad_id, cpu_group, _extract_tokens
                )
                scatter_src = leader
            else:
                scatter_src = owners[0]
                tokens_full = None
                if rank == scatter_src:
                    ids = torch.cat([per[i][0] for i in pack.indices])
                    targets = torch.cat([per[i][1][:per[i][4]] for i in pack.indices])
                    tokens_full = torch.stack((ids, targets), dim=1)
            tokens = _scatter_cpu(tokens_full, scatter_src, local_len, (2,), torch.long, pad_id, cpu_group).to(device)
        else:
            tokens = torch.full((local_len, 2), pad_id, dtype=torch.long, device=device)
        if replay:
            routes = None
            if pack.route_shape:
                if multi_owner:
                    routes_full = _assemble_multi_owner_cpu(
                        pack, per, total, pack.route_shape, torch.int16, -1, cpu_group, _extract_route
                    )
                    scatter_src = leader
                else:
                    scatter_src = owners[0]
                    routes_full = None
                    if rank == scatter_src:
                        routes_full = router_replay.build_index([per[i][8] for i in pack.indices], pack.lengths, "cpu")
                routes = _scatter_cpu(
                    routes_full, scatter_src, local_len, pack.route_shape, torch.int16, -1, cpu_group
                ).to(device)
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
    if group is None or not dist.is_initialized() or dist.get_world_size(group) <= 1:
        return local[:total]
    return _GatherOutput.apply(local, group)[:total]
