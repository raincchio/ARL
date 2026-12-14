"""vLLM 0.35+ Qwen4Exp QSA Prefill fast-path (dense prefix + BQ=2 block-union + fused Triton gate epilogue).

Ported from the vLLM 0.27 Qwen4Exp PPU optimization patch onto vLLM 0.35's split
decode/prefill QSA architecture (`Qwen4ExpQSAImpl` + `QSAIndexer`). Applied via a
zero-overhead `sitecustomize` import hook on `PYTHONPATH` so spawned `EngineCore`
and `Worker_TP*` processes inherit it cleanly without mutating `site-packages`.

Set `KERNEL_RL_QSA_PREFILL_OPT=0` to disable.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import cast

logger = logging.getLogger(__name__)

_HOOK_DIR = Path(__file__).resolve().parent / "_qsa_prefill_hook"


def is_enabled() -> bool:
    return os.environ.get("KERNEL_RL_QSA_PREFILL_OPT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )


def ensure_worker_hook() -> bool:
    """Ensure spawned vLLM worker processes auto-install the QSA prefill patch."""
    if not is_enabled():
        return False
    hook_str = str(_HOOK_DIR)
    if not (_HOOK_DIR / "sitecustomize.py").is_file():
        return False

    cur = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur.split(os.pathsep) if p] if cur else []
    if hook_str not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([hook_str, *parts]) if parts else hook_str

    qsa_mod = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa")
    if qsa_mod is not None:
        apply_qsa_prefill_patch(qsa_mod)
    return True


def _build_kernels():
    import torch
    from vllm.triton_utils import HAS_TRITON, tl, triton

    if not HAS_TRITON:
        return None

    @triton.jit
    def _apply_gate_inplace_kernel(out_ptr, gate_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        o = tl.load(out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        res = (o * tl.sigmoid(g)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, res, mask=mask)

    @triton.jit
    def _qsa_sort_bq2_kernel(
        blocks_ptr,
        cu_q_ptr,
        seq_lens_ptr,
        sorted_ptr,
        stride_b_row,
        stride_s_tile,
        tiles_per_req,
        BLOCK_TOPK: tl.constexpr,
        SKIP_DENSE_TOKENS: tl.constexpr,
    ):
        tile = tl.program_id(0)
        req = tl.program_id(1)
        q_start = tl.load(cu_q_ptr + req)
        q_end = tl.load(cu_q_ptr + req + 1)
        q_len = q_end - q_start
        r0 = q_start + tile * 2
        out_tile = req * tiles_per_req + tile
        SENTINEL: tl.constexpr = 0x7FFFFFFF
        if r0 >= q_end:
            return
        r1 = r0 + 1
        has1 = r1 < q_end
        seq_len = tl.load(seq_lens_ptr + req)
        prefix = seq_len - q_len
        if (
            SKIP_DENSE_TOKENS > 0
            and prefix + tl.minimum((tile + 1) * 2, q_len) <= SKIP_DENSE_TOKENS
        ):
            u_offs = tl.arange(0, 2 * BLOCK_TOPK)
            tl.store(sorted_ptr + out_tile * stride_s_tile + u_offs, SENTINEL)
            return
        offs = tl.arange(0, BLOCK_TOPK)
        b0 = tl.load(blocks_ptr + r0 * stride_b_row + offs)
        vis0 = prefix + (r0 - q_start) + 1
        valid0 = (b0 >= 0) & (vis0 > SKIP_DENSE_TOKENS)
        k0 = tl.where(valid0, (b0 << 1), SENTINEL)
        b1 = tl.load(
            blocks_ptr + tl.minimum(r1, q_end - 1) * stride_b_row + offs,
            mask=has1,
            other=-1,
        )
        vis1 = prefix + (r1 - q_start) + 1
        valid1 = has1 & (b1 >= 0) & (vis1 > SKIP_DENSE_TOKENS)
        k1 = tl.where(valid1, (b1 << 1) | 1, SENTINEL)
        keys = tl.join(k0, k1).reshape(2 * BLOCK_TOPK)
        skeys = tl.sort(keys)
        u_offs = tl.arange(0, 2 * BLOCK_TOPK)
        tl.store(sorted_ptr + out_tile * stride_s_tile + u_offs, skeys)

    @triton.jit
    def _qsa_compact_bq2_kernel(
        sorted_ptr,
        cu_q_ptr,
        union_ptr,
        masks_ptr,
        counts_ptr,
        stride_s_tile,
        stride_u_tile,
        tiles_per_req,
        CAP: tl.constexpr,
    ):
        tile = tl.program_id(0)
        req = tl.program_id(1)
        q_start = tl.load(cu_q_ptr + req)
        q_end = tl.load(cu_q_ptr + req + 1)
        out_tile = req * tiles_per_req + tile
        if q_start + tile * 2 >= q_end:
            tl.store(counts_ptr + out_tile, 0)
            return
        SENTINEL: tl.constexpr = 0x7FFFFFFF
        offs = tl.arange(0, CAP)
        base = sorted_ptr + out_tile * stride_s_tile
        cur = tl.load(base + offs)
        prev = tl.load(base + offs - 1, mask=offs > 0, other=SENTINEL)
        nxt = tl.load(base + offs + 1, mask=offs < CAP - 1, other=SENTINEL)
        valid = cur != SENTINEL
        blk = cur >> 1
        qbit = cur & 1
        prev_blk = tl.where(prev != SENTINEL, prev >> 1, -1)
        nxt_blk = tl.where(nxt != SENTINEL, nxt >> 1, -1)
        is_first = valid & ((offs == 0) | (blk != prev_blk))
        has_pair = is_first & (offs < CAP - 1) & (nxt_blk == blk)
        mask_val = (1 << qbit) | tl.where(has_pair, 1 << (nxt & 1), 0)
        dst_idx = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
        tl.store(union_ptr + out_tile * stride_u_tile + dst_idx, blk, mask=is_first)
        tl.store(
            masks_ptr + out_tile * stride_u_tile + dst_idx, mask_val, mask=is_first
        )
        tl.store(counts_ptr + out_tile, tl.sum(is_first.to(tl.int32)))

    @triton.jit
    def _qsa_prefill_paged_dense_prefix_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_table_ptr,
        cu_q_ptr,
        seq_lens_ptr,
        out_ptr,
        stride_q_row,
        stride_q_head,
        stride_k_blk,
        stride_k_tok,
        stride_k_head,
        stride_v_blk,
        stride_v_tok,
        stride_v_head,
        stride_bt_req,
        stride_o_row,
        stride_o_head,
        GROUP: tl.constexpr,
        DIM: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BQ: tl.constexpr,
        BH: tl.constexpr,
        BN: tl.constexpr,
        SCALE: tl.constexpr,
        DENSE_LIMIT: tl.constexpr,
    ):
        tile = tl.program_id(0)
        req = tl.program_id(1)
        kv_head = tl.program_id(2)
        q_start = tl.load(cu_q_ptr + req).to(tl.int64)
        q_end = tl.load(cu_q_ptr + req + 1).to(tl.int64)
        q_len = q_end - q_start
        seq_len = tl.load(seq_lens_ptr + req).to(tl.int64)
        prefix = seq_len - q_len
        first = q_start + tile * BQ
        if first >= q_end or prefix + tile * BQ >= DENSE_LIMIT:
            return
        m = tl.arange(0, BQ * BH)
        d = tl.arange(0, DIM)
        row = first + m // BH
        head = kv_head * GROUP + m % BH
        visible = prefix + (row - q_start) + 1
        active = (row < q_end) & (m % BH < GROUP) & (visible <= DENSE_LIMIT)
        qv = tl.load(
            q_ptr
            + row[:, None] * stride_q_row
            + head[:, None] * stride_q_head
            + d[None, :],
            mask=active[:, None],
            other=0.0,
        )
        qv = (qv.to(tl.float32) * SCALE * 1.4426950408).to(qv.dtype)
        acc = tl.zeros((BQ * BH, DIM), tl.float32)
        normalizer = tl.zeros((BQ * BH,), tl.float32)
        maximum = tl.full((BQ * BH,), -float("inf"), tl.float32)
        n = tl.arange(0, BN)
        key_end = tl.minimum(DENSE_LIMIT, tl.minimum(seq_len, prefix + (tile + 1) * BQ))
        bt_req = block_table_ptr + req * stride_bt_req
        for start in range(0, key_end, BN):
            tok = start + n
            valid = tok < key_end
            if PAGE_SIZE >= BN and PAGE_SIZE % BN == 0:
                blk_idx = start // PAGE_SIZE
                phys_blk = tl.load(bt_req + blk_idx).to(tl.int64)
                in_blk = tok - blk_idx * PAGE_SIZE
                kval = tl.load(
                    k_cache_ptr
                    + phys_blk * stride_k_blk
                    + in_blk[None, :] * stride_k_tok
                    + kv_head * stride_k_head
                    + d[:, None],
                    mask=valid[None, :],
                    other=0.0,
                )
                vval = tl.load(
                    v_cache_ptr
                    + phys_blk * stride_v_blk
                    + in_blk[:, None] * stride_v_tok
                    + kv_head * stride_v_head
                    + d[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
            else:
                page_idx = tok // PAGE_SIZE
                in_blk = tok - page_idx * PAGE_SIZE
                phys_blk = tl.load(bt_req + page_idx, mask=valid, other=0).to(tl.int64)
                kval = tl.load(
                    k_cache_ptr
                    + phys_blk[None, :] * stride_k_blk
                    + in_blk[None, :] * stride_k_tok
                    + kv_head * stride_k_head
                    + d[:, None],
                    mask=valid[None, :],
                    other=0.0,
                )
                vval = tl.load(
                    v_cache_ptr
                    + phys_blk[:, None] * stride_v_blk
                    + in_blk[:, None] * stride_v_tok
                    + kv_head * stride_v_head
                    + d[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
            scores = tl.dot(qv, kval)
            scores = tl.where(
                active[:, None] & valid[None, :] & (tok[None, :] < visible[:, None]),
                scores,
                -float("inf"),
            )
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2(maximum - safe_max)
            p = tl.exp2(scores - safe_max[:, None])
            acc = tl.dot(p.to(vval.dtype), vval, acc * alpha[:, None])
            normalizer = normalizer * alpha + tl.sum(p, 1)
            maximum = new_max
        result = acc / tl.where(normalizer > 0, normalizer, 1.0)[:, None]
        tl.store(
            out_ptr
            + row[:, None] * stride_o_row
            + head[:, None] * stride_o_head
            + d[None, :],
            result.to(out_ptr.dtype.element_ty),
            mask=active[:, None],
        )

    @triton.jit(do_not_specialize=["tiles_per_req"])
    def _qsa_prefill_paged_union_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_table_ptr,
        union_ptr,
        masks_ptr,
        counts_ptr,
        cu_q_ptr,
        seq_lens_ptr,
        out_ptr,
        stride_q_row,
        stride_q_head,
        stride_k_blk,
        stride_k_tok,
        stride_k_head,
        stride_v_blk,
        stride_v_tok,
        stride_v_head,
        stride_bt_req,
        stride_u_tile,
        stride_o_row,
        stride_o_head,
        tiles_per_req,
        GROUP: tl.constexpr,
        DIM: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BQ: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        TAIL: tl.constexpr,
        SCALE: tl.constexpr,
        DENSE_LIMIT: tl.constexpr,
    ):
        tile = tl.program_id(0)
        req = tl.program_id(1)
        kv_head = tl.program_id(2)
        q_start = tl.load(cu_q_ptr + req).to(tl.int64)
        q_end = tl.load(cu_q_ptr + req + 1).to(tl.int64)
        q_len = q_end - q_start
        first = q_start + tile * BQ
        if first >= q_end:
            return
        seq_len = tl.load(seq_lens_ptr + req).to(tl.int64)
        prefix = seq_len - q_len
        if (
            DENSE_LIMIT > 0
            and prefix + tl.minimum((tile + 1) * BQ, q_len) <= DENSE_LIMIT
        ):
            return
        m = tl.arange(0, BM)
        d = tl.arange(0, DIM)
        PAD_GROUP: tl.constexpr = BM // BQ
        query_in_tile = m // PAD_GROUP
        row = first + query_in_tile
        head = kv_head * GROUP + m % PAD_GROUP
        visible = prefix + (row - q_start) + 1
        row_valid = (query_in_tile < BQ) & (m % PAD_GROUP < GROUP) & (row < q_end)
        if DENSE_LIMIT > 0:
            row_valid = row_valid & (visible > DENSE_LIMIT)
        qv = tl.load(
            q_ptr
            + row[:, None] * stride_q_row
            + head[:, None] * stride_q_head
            + d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        qv = (qv.to(tl.float32) * SCALE * 1.4426950408).to(qv.dtype)
        acc = tl.zeros((BM, DIM), tl.float32)
        normalizer = tl.zeros((BM,), tl.float32)
        maximum = tl.full((BM,), -float("inf"), tl.float32)
        out_tile = req * tiles_per_req + tile
        count = tl.load(counts_ptr + out_tile)
        bt_req = block_table_ptr + req * stride_bt_req
        n = tl.arange(0, BN)
        for start in tl.range(0, count * 4, BN, disallow_acc_multi_buffer=True):
            block_col = (start + n) // 4
            comp_blk = tl.load(
                union_ptr + out_tile * stride_u_tile + block_col,
                mask=block_col < count,
                other=0,
            )
            bits = tl.load(
                masks_ptr + out_tile * stride_u_tile + block_col,
                mask=block_col < count,
                other=0,
            )
            tok = comp_blk * 4 + (n % 4)
            valid = (block_col < count) & (tok < seq_len)
            page_idx = tok // PAGE_SIZE
            in_page = tok - page_idx * PAGE_SIZE
            phys_blk = tl.load(bt_req + page_idx, mask=valid, other=0).to(tl.int64)
            kval = tl.load(
                k_cache_ptr
                + phys_blk[None, :] * stride_k_blk
                + in_page[None, :] * stride_k_tok
                + kv_head * stride_k_head
                + d[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            selected = ((bits[None, :] >> query_in_tile[:, None]) & 1) != 0
            score = tl.dot(qv, kval)
            score = tl.where(
                selected
                & row_valid[:, None]
                & valid[None, :]
                & (tok[None, :] < visible[:, None]),
                score,
                -float("inf"),
            )
            new_max = tl.maximum(maximum, tl.max(score, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2(maximum - safe_max)
            p = tl.exp2(score - safe_max[:, None])
            vval = tl.load(
                v_cache_ptr
                + phys_blk[:, None] * stride_v_blk
                + in_page[:, None] * stride_v_tok
                + kv_head * stride_v_head
                + d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(vval.dtype), vval, acc * alpha[:, None])
            normalizer = normalizer * alpha + tl.sum(p, 1)
            maximum = new_max
        t = tl.arange(0, TAIL)
        tok = ((prefix + first - q_start + 1) // 4) * 4 + t
        valid = tok < seq_len
        page_idx = tok // PAGE_SIZE
        in_page = tok - page_idx * PAGE_SIZE
        phys_blk = tl.load(bt_req + page_idx, mask=valid, other=0).to(tl.int64)
        kval = tl.load(
            k_cache_ptr
            + phys_blk[None, :] * stride_k_blk
            + in_page[None, :] * stride_k_tok
            + kv_head * stride_k_head
            + d[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        vval = tl.load(
            v_cache_ptr
            + phys_blk[:, None] * stride_v_blk
            + in_page[:, None] * stride_v_tok
            + kv_head * stride_v_head
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        selected = (tok[None, :] >= (visible[:, None] // 4) * 4) & (
            tok[None, :] < visible[:, None]
        )
        score = tl.dot(qv, kval)
        score = tl.where(
            selected & row_valid[:, None] & valid[None, :], score, -float("inf")
        )
        new_max = tl.maximum(maximum, tl.max(score, 1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2(maximum - safe_max)
        p = tl.exp2(score - safe_max[:, None])
        acc = tl.dot(p.to(vval.dtype), vval, acc * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(p, 1)
        result = acc / tl.where(normalizer > 0, normalizer, 1.0)[:, None]
        tl.store(
            out_ptr
            + row[:, None] * stride_o_row
            + head[:, None] * stride_o_head
            + d[None, :],
            result.to(out_ptr.dtype.element_ty),
            mask=row_valid[:, None],
        )

    def _apply_gate_inplace(out_slice: torch.Tensor, gate_slice: torch.Tensor) -> None:
        if out_slice.numel() == 0:
            return
        if out_slice.is_contiguous() and gate_slice.is_contiguous():
            n = out_slice.numel()
            _apply_gate_inplace_kernel[(triton.cdiv(n, 1024),)](
                out_slice, gate_slice, n, BLOCK=1024, num_warps=4
            )
        else:
            out_slice.copy_(
                (out_slice.float() * torch.sigmoid(gate_slice.float())).to(out_slice.dtype)
            )

    def qsa_prefill_paged_dense_attention(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        max_query_len: int,
        out: torch.Tensor,
        dense_limit: int = 2048,
    ) -> torch.Tensor:
        num_tokens, num_heads, head_dim = q.shape
        num_reqs = seq_lens.shape[0]
        if num_tokens == 0 or num_reqs == 0 or max_query_len <= 0:
            return out
        page_size = k_cache.shape[1]
        num_kv_heads = k_cache.shape[2]
        group = num_heads // num_kv_heads
        bh = triton.next_power_of_2(group)
        bq = 2 if bh >= 16 else 4
        if bq * bh < 16:
            bq = max(bq, 16 // bh)
        bn = 64
        tiles = triton.cdiv(min(max_query_len, dense_limit), bq)
        scale = head_dim**-0.5
        _qsa_prefill_paged_dense_prefix_kernel[(tiles, num_reqs, num_kv_heads)](
            q,
            k_cache,
            v_cache,
            block_table,
            query_start_loc,
            seq_lens,
            out,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            GROUP=group,
            DIM=head_dim,
            PAGE_SIZE=page_size,
            BQ=bq,
            BH=bh,
            BN=bn,
            SCALE=scale,
            DENSE_LIMIT=dense_limit,
            num_warps=4,
            num_stages=2,
        )
        return out

    def qsa_prefill_paged_union_attention(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        selected_blocks: torch.Tensor,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        max_query_len: int,
        out: torch.Tensor,
        dense_limit: int = 2048,
    ) -> torch.Tensor:
        num_tokens, num_heads, head_dim = q.shape
        num_reqs = seq_lens.shape[0]
        if num_tokens == 0 or num_reqs == 0 or max_query_len <= 0:
            return out
        page_size = k_cache.shape[1]
        num_kv_heads = k_cache.shape[2]
        group = num_heads // num_kv_heads
        block_topk = selected_blocks.shape[1]
        bq = 2
        pad_group = max(8, triton.next_power_of_2(group))
        bm = bq * pad_group
        bn = 16
        tiles_u = triton.cdiv(max_query_len, bq)
        total_tiles = tiles_u * num_reqs
        cap = 2 * block_topk
        scale = head_dim**-0.5

        qsa_prefill_paged_dense_attention(
            q,
            k_cache,
            v_cache,
            block_table,
            query_start_loc,
            seq_lens,
            max_query_len,
            out,
            dense_limit=dense_limit,
        )

        sorted_buf = torch.empty((total_tiles, cap), dtype=torch.int32, device=q.device)
        union_buf = torch.empty((total_tiles, cap), dtype=torch.int32, device=q.device)
        masks_buf = torch.empty((total_tiles, cap), dtype=torch.int32, device=q.device)
        counts_buf = torch.empty((total_tiles,), dtype=torch.int32, device=q.device)
        _qsa_sort_bq2_kernel[(tiles_u, num_reqs)](
            selected_blocks,
            query_start_loc,
            seq_lens,
            sorted_buf,
            selected_blocks.stride(0),
            sorted_buf.stride(0),
            tiles_u,
            BLOCK_TOPK=block_topk,
            SKIP_DENSE_TOKENS=dense_limit,
            num_warps=4,
        )
        _qsa_compact_bq2_kernel[(tiles_u, num_reqs)](
            sorted_buf,
            query_start_loc,
            union_buf,
            masks_buf,
            counts_buf,
            sorted_buf.stride(0),
            union_buf.stride(0),
            tiles_u,
            CAP=cap,
            num_warps=4,
        )

        _qsa_prefill_paged_union_kernel[(tiles_u, num_reqs, num_kv_heads)](
            q,
            k_cache,
            v_cache,
            block_table,
            union_buf,
            masks_buf,
            counts_buf,
            query_start_loc,
            seq_lens,
            out,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            block_table.stride(0),
            union_buf.stride(0),
            out.stride(0),
            out.stride(1),
            tiles_u,
            GROUP=group,
            DIM=head_dim,
            PAGE_SIZE=page_size,
            BQ=bq,
            BM=bm,
            BN=bn,
            TAIL=16,
            SCALE=scale,
            DENSE_LIMIT=dense_limit,
            num_warps=1 if bm <= 16 else 4,
            num_stages=2,
        )
        return out

    return (
        qsa_prefill_paged_dense_attention,
        qsa_prefill_paged_union_attention,
        _apply_gate_inplace,
    )


_KERNELS = None


def apply_qsa_prefill_patch(qsa_module) -> bool:
    """Install dense-prefix + BQ=2 block-union QSA prefill fast paths on vLLM 0.35."""
    global _KERNELS
    if not is_enabled():
        return False
    if getattr(qsa_module, "_QSA_PREFILL_OPT_APPLIED", False):
        return True

    import torch

    if _KERNELS is None:
        _KERNELS = _build_kernels()
    if _KERNELS is None:
        return False
    qsa_prefill_dense, qsa_prefill_union, apply_gate_inplace = _KERNELS

    QSAImpl = getattr(qsa_module, "Qwen4ExpQSAImpl", None)
    QSAIndexer = getattr(qsa_module, "QSAIndexer", None)
    QSANvidiaMeta = getattr(qsa_module, "Qwen4ExpQSANvidiaMetadata", None)
    if QSAImpl is None or QSAIndexer is None or QSANvidiaMeta is None:
        return False

    from vllm.forward_context import get_forward_context
    from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadata
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_ops

    orig_impl_forward = QSAImpl.forward
    orig_indexer_forward = QSAIndexer.forward

    def _patched_indexer_forward(
        self,
        projected_qk,
        positions,
        out=None,
        *,
        attn,
        qkv=None,
        slot_mapping=None,
        main_kv_cache=None,
    ):
        skip_prefill_sel = False
        if (
            not self.skip_topk
            and attn.index_group is None
            and not attn.impl.is_nvfp4
            and not attn.flashinfer_qsa_supported
            and attn.kv_cache_torch_dtype == torch.bfloat16
            and not torch.cuda.is_current_stream_capturing()
        ):
            meta = self._metadata()
            if meta is not None:
                _, comp_meta = meta
                if (
                    comp_meta.num_prefills > 0
                    and comp_meta.max_seq_len <= self.token_topk
                ):
                    skip_prefill_sel = True
        if not skip_prefill_sel:
            return orig_indexer_forward(
                self,
                projected_qk,
                positions,
                out,
                attn=attn,
                qkv=qkv,
                slot_mapping=slot_mapping,
                main_kv_cache=main_kv_cache,
            )
        saved = qsa_indexer_ops.qsa_select_paged_prefill
        qsa_indexer_ops.qsa_select_paged_prefill = lambda *a, **kw: None
        try:
            return orig_indexer_forward(
                self,
                projected_qk,
                positions,
                out,
                attn=attn,
                qkv=qkv,
                slot_mapping=slot_mapping,
                main_kv_cache=main_kv_cache,
            )
        finally:
            qsa_indexer_ops.qsa_select_paged_prefill = saved

    def _patched_impl_forward(
        self,
        layer,
        query,
        kv_cache,
        attn_metadata,
        output,
        *,
        token_to_req,
        use_prefill_config,
        output_gate,
        block_indices,
        positions,
    ):
        if (
            self.index_group is not None
            or self.is_nvfp4
            or self.kv_cache_dtype not in ("auto", "bfloat16")
            or not isinstance(attn_metadata, QSANvidiaMeta)
            or attn_metadata.flashinfer_prefill is not None
            or attn_metadata.num_actual_tokens == 0
            or attn_metadata.num_decode_tokens == attn_metadata.num_actual_tokens
            or layer.indexer.skip_topk
            or torch.cuda.is_current_stream_capturing()
        ):
            return orig_impl_forward(
                self,
                layer,
                query,
                kv_cache,
                attn_metadata,
                output,
                token_to_req=token_to_req,
                use_prefill_config=use_prefill_config,
                output_gate=output_gate,
                block_indices=block_indices,
                positions=positions,
            )

        fwd_meta = get_forward_context().attn_metadata
        if isinstance(fwd_meta, list):
            fwd_meta = fwd_meta[0]
        comp_meta = (
            cast(QSAIndexerMetadata, fwd_meta.get(layer.indexer.compressed_key_cache.prefix))
            if isinstance(fwd_meta, dict)
            else None
        )
        if comp_meta is None:
            return orig_impl_forward(
                self,
                layer,
                query,
                kv_cache,
                attn_metadata,
                output,
                token_to_req=token_to_req,
                use_prefill_config=use_prefill_config,
                output_gate=output_gate,
                block_indices=block_indices,
                positions=positions,
            )

        num_tokens = attn_metadata.num_actual_tokens
        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens
        num_prefills = comp_meta.num_prefills
        num_prefill_tokens = num_tokens - num_decode_tokens
        num_reqs = num_decodes + num_prefills

        if (
            num_prefills <= 0
            or comp_meta.num_decodes != num_decodes
            or comp_meta.num_decode_tokens != num_decode_tokens
            or comp_meta.query_start_loc.shape[0] < num_reqs + 1
            or comp_meta.seq_lens.shape[0] < num_reqs
            or attn_metadata.block_table.shape[0] < num_reqs
        ):
            return orig_impl_forward(
                self,
                layer,
                query,
                kv_cache,
                attn_metadata,
                output,
                token_to_req=token_to_req,
                use_prefill_config=use_prefill_config,
                output_gate=output_gate,
                block_indices=block_indices,
                positions=positions,
            )

        token_topk = layer.indexer.token_topk
        compress_ratio = layer.indexer.compress_ratio
        block_topk = layer.block_topk
        max_seq_len = comp_meta.max_seq_len
        max_query_len = comp_meta.max_query_len

        use_dense = max_seq_len <= token_topk
        use_union = (
            not use_dense
            and compress_ratio == 4
            and block_topk > 0
            and (block_topk & (block_topk - 1)) == 0
            and max_query_len >= 64
            and max_query_len * num_prefills <= 4 * num_prefill_tokens
        )

        if not use_dense and not use_union:
            return orig_impl_forward(
                self,
                layer,
                query,
                kv_cache,
                attn_metadata,
                output,
                token_to_req=token_to_req,
                use_prefill_config=use_prefill_config,
                output_gate=output_gate,
                block_indices=block_indices,
                positions=positions,
            )

        q_act = query[:num_tokens]
        out_act = output[:num_tokens]
        gate_act = output_gate[:num_tokens]
        bidx_act = block_indices[:num_tokens]
        pos_act = positions[:num_tokens]
        t2r_act = token_to_req[:num_tokens]

        if num_decode_tokens > 0:
            self.attend(
                layer,
                q_act[:num_decode_tokens],
                kv_cache,
                bidx_act[:num_decode_tokens],
                attn_metadata.block_table,
                t2r_act[:num_decode_tokens],
                False,
                out_act[:num_decode_tokens],
                gate_act[:num_decode_tokens],
                positions=pos_act[:num_decode_tokens],
            )

        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        prefill_bt = attn_metadata.block_table[num_decodes:num_reqs]
        prefill_cu_q = comp_meta.query_start_loc[num_decodes : num_reqs + 1]
        prefill_seq_lens = comp_meta.seq_lens[num_decodes:num_reqs]

        if use_dense:
            qsa_prefill_dense(
                q_act,
                key_cache,
                value_cache,
                prefill_bt,
                prefill_cu_q,
                prefill_seq_lens,
                max_query_len,
                out_act,
                dense_limit=token_topk,
            )
        else:
            qsa_prefill_union(
                q_act,
                key_cache,
                value_cache,
                bidx_act,
                prefill_bt,
                prefill_cu_q,
                prefill_seq_lens,
                max_query_len,
                out_act,
                dense_limit=token_topk,
            )
        apply_gate_inplace(
            out_act[num_decode_tokens:num_tokens],
            gate_act[num_decode_tokens:num_tokens],
        )
        return output

    QSAIndexer.forward = _patched_indexer_forward
    QSAImpl.forward = _patched_impl_forward
    qsa_module._QSA_PREFILL_OPT_APPLIED = True
    logger.info("[qwen4_qsa_prefill] Enabled QSA dense-prefix + BQ=2 block-union prefill fast path")
    _install_qsa_prefill_warmup(qsa_prefill_dense, qsa_prefill_union, apply_gate_inplace)
    _apply_ppu_qsa_decode_patch()
    return True


def _install_qsa_prefill_warmup(qsa_prefill_dense, qsa_prefill_union, apply_gate_inplace) -> None:
    """Wrap vLLM's ``warmup_qsa_sparse_paged_attention`` to precompile custom QSA prefill kernels.

    Eliminates first-request Triton JIT spikes for ``_apply_gate_inplace_kernel``,
    ``_qsa_prefill_paged_dense_prefix_kernel``, ``_qsa_sort_bq2_kernel``,
    ``_qsa_compact_bq2_kernel``, and ``_qsa_prefill_paged_union_kernel``.
    """
    try:
        import torch
        from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    except Exception:
        return
    orig_warmup = getattr(qsa_ops, "warmup_qsa_sparse_paged_attention", None)
    if orig_warmup is None or getattr(qsa_ops, "_ARL_QSA_PREFILL_WARMUP_INSTALLED", False):
        return

    def _wrapped_warmup_sparse_attn(
        kv_cache,
        block_table,
        *,
        num_query_heads: int,
        block_topk: int,
        compress_ratio: int,
        physical_indices: bool = False,
    ):
        ret = orig_warmup(
            kv_cache,
            block_table,
            num_query_heads=num_query_heads,
            block_topk=block_topk,
            compress_ratio=compress_ratio,
            physical_indices=physical_indices,
        )
        if not physical_indices and kv_cache.dtype == torch.bfloat16 and kv_cache.is_cuda:
            try:
                dev = kv_cache.device
                page_size = int(kv_cache.shape[1])
                head_dim = int(kv_cache.shape[-1] // 2)
                key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
                num_kv_heads = int(key_cache.shape[2])
                token_topk = int(block_topk * compress_ratio)
                # Tiny 2-token prefill warmup exercising both dense-prefix and BQ=2 sparse union
                # kernels with the exact model (Hq, Hkv, head_dim, page_size, block_topk).
                q_dummy = torch.zeros((2, num_query_heads, head_dim), dtype=torch.bfloat16, device=dev)
                g_dummy = torch.zeros_like(q_dummy)
                out_dummy = torch.empty_like(q_dummy)
                bt_dummy = torch.zeros((1, max(2, block_table.shape[1])), dtype=torch.int32, device=dev)
                cu_q = torch.tensor([0, 2], dtype=torch.int32, device=dev)
                seq_dense = torch.tensor([min(2, page_size)], dtype=torch.int32, device=dev)
                qsa_prefill_dense(
                    q_dummy, key_cache, value_cache, bt_dummy, cu_q, seq_dense, 2, out_dummy,
                    dense_limit=token_topk,
                )
                bidx_dummy = torch.zeros((2, block_topk), dtype=torch.int32, device=dev)
                seq_sparse = torch.tensor([token_topk + 2], dtype=torch.int32, device=dev)
                qsa_prefill_union(
                    q_dummy, key_cache, value_cache, bidx_dummy, bt_dummy, cu_q, seq_sparse, 2, out_dummy,
                    dense_limit=token_topk,
                )
                apply_gate_inplace(out_dummy, g_dummy)
                logger.info(
                    "[qwen4_qsa_prefill] Warmed custom QSA prefill Triton kernels "
                    "(Hq=%d, Hkv=%d, D=%d, page=%d, topk=%d)",
                    num_query_heads, num_kv_heads, head_dim, page_size, token_topk,
                )
            except Exception as exc:
                logger.debug("[qwen4_qsa_prefill] QSA prefill warmup skipped: %s", exc)
        return ret

    qsa_ops.warmup_qsa_sparse_paged_attention = _wrapped_warmup_sparse_attn
    qsa_ops._ARL_QSA_PREFILL_WARMUP_INSTALLED = True


def _qsa_decode_opt_enabled() -> bool:
    return os.environ.get("KERNEL_RL_QSA_DECODE_OPT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )


def _apply_ppu_qsa_decode_patch() -> bool:
    """Tune QSA decode split-k attention and indexer Triton launch configs for PPU-ZW810E.

    Upstream vLLM 0.35 defaults in ``ops/qsa.py`` and ``ops/qsa_indexer.py`` were
    tuned on GB300 (e.g. ``num_splits=64`` for ``B<=24`` and ``tpp=1..2, num_warps=2``
    for the indexer). Microbenchmarks on PPU-ZW810E (CC 8.0, TP=4 Qwen4-35B-A3B) show:
      - ``_qsa_sparse_paged_gqa_splitk_kernel``: single-pass ``(BLOCK_N=128, splits=1, warps=4)``
        for ``bp<=16`` is +24%..+31% faster (eliminating split-k merge + FP32 workspace);
        ``splits=4`` for ``bp<=32`` (+1%..+6.5%) and ``splits=8`` for ``bp<=80`` (+7.2% at B=75).
      - ``_qsa_mqa_paged_uniform_kernel`` (indexer): ``tpp=4/8/16, num_warps=4`` cuts CTA grid
        overhead and improves indexer latency by +17%..+43% across B=16..96.

    Set ``KERNEL_RL_QSA_DECODE_OPT=0`` to disable.
    """
    if not _qsa_decode_opt_enabled():
        return False
    try:
        import torch
        import triton
        from vllm.platforms import current_platform
        from vllm.models.qwen4_exp.nvidia import qsa_indexer as qsa_indexer_mod
        from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
        from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_ops
    except Exception:
        return False

    try:
        if not (current_platform.is_ppu() and current_platform.get_device_capability() == (8, 0)):
            return False
    except Exception:
        return False

    if getattr(qsa_ops, "_PPU_QSA_DECODE_OPT_APPLIED", False):
        return True

    # 1. Patch _select_config for _qsa_sparse_paged_gqa_splitk_kernel (BF16 decode)
    orig_select_config = qsa_ops._select_config

    def _ppu_select_config(
        num_rows: int,
        num_kv_heads: int,
        use_prefill_config: bool,
        num_columns: int,
        is_fp8: bool = False,
    ) -> tuple[int, int, int, int]:
        if not use_prefill_config and not is_fp8:
            bp = num_rows * num_kv_heads
            if bp <= 16:
                bn, nw, sp = 128, 4, 1
            elif bp <= 32:
                bn, nw, sp = 32, 1, 4
            elif bp <= 80:
                bn, nw, sp = 32, 1, 8
            else:
                return orig_select_config(num_rows, num_kv_heads, use_prefill_config, num_columns, is_fp8)
            nt = triton.cdiv(num_columns, bn)
            return bn, nw, nt, min(sp, nt)
        return orig_select_config(num_rows, num_kv_heads, use_prefill_config, num_columns, is_fp8)

    qsa_ops._select_config = _ppu_select_config
    qsa_ops._PPU_QSA_DECODE_OPT_APPLIED = True

    # 2. Patch QSA indexer decode tiles_per_program + num_warps=4 (runtime + warmup)
    orig_tpp = qsa_indexer_ops._decode_tiles_per_program
    orig_select_decode = qsa_indexer_ops.qsa_select_paged_decode
    orig_warmup_mqa = getattr(qsa_indexer_ops, "warmup_qsa_mqa_paged_decode", None)
    orig_warmup_indexer = getattr(qsa_indexer_ops, "warmup_qsa_indexer", None)

    def _ppu_decode_tpp(num_requests: int, columns: int) -> int:
        max_tiles = max(1, triton.cdiv(columns, qsa_indexer_ops._DECODE_BLOCK_N))
        if num_requests <= 8:
            tpp = 4
        elif num_requests <= 24:
            tpp = 8
        else:
            tpp = 16
        return min(tpp, max_tiles)

    def _ppu_qsa_select_paged_decode(
        q,
        k_cache,
        page_table,
        visible_blocks,
        token_topk: int,
        compress_ratio: int,
        decode_query_len: int,
        block_indices,
        topk_backend: str = "auto",
    ) -> None:
        if k_cache.dtype != torch.bfloat16:
            return orig_select_decode(
                q, k_cache, page_table, visible_blocks, token_topk,
                compress_ratio, decode_query_len, block_indices, topk_backend,
            )
        num_requests = q.shape[0] // decode_query_len
        columns = page_table.shape[1] * k_cache.shape[1]
        logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
        tiles_per_program = _ppu_decode_tpp(num_requests, columns)
        use_pdl = qsa_indexer_ops._use_decode_pdl(num_requests, columns, tiles_per_program)
        grid = (
            num_requests,
            triton.cdiv(columns, qsa_indexer_ops._DECODE_BLOCK_N * tiles_per_program),
        )
        qsa_indexer_ops._qsa_mqa_paged_uniform_kernel[grid](
            q,
            k_cache,
            page_table,
            visible_blocks,
            logits,
            *q.stride()[:-1],
            *k_cache.stride()[:2],
            *page_table.stride()[:-1],
            *logits.stride()[:-1],
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=qsa_indexer_ops._DECODE_BLOCK_N,
            TILES_PER_PROG=tiles_per_program,
            STAGES=2,
            launch_pdl=use_pdl,
            num_warps=4,
        )
        qsa_indexer_ops._topk(
            logits,
            visible_blocks,
            token_topk,
            compress_ratio,
            block_indices,
            torch.empty((qsa_indexer_ops._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device),
            topk_backend,
            prefill=False,
        )

    qsa_indexer_ops._decode_tiles_per_program = _ppu_decode_tpp
    qsa_indexer_ops.qsa_select_paged_decode = _ppu_qsa_select_paged_decode
    if hasattr(qsa_indexer_mod, "qsa_select_paged_decode"):
        qsa_indexer_mod.qsa_select_paged_decode = _ppu_qsa_select_paged_decode

    # Ensure startup warmup precompiles num_warps=4 for tpp in {4, 8, 16} (zero runtime JIT spikes)
    def _warm_ppu_indexer_tpp(k_cache, page_table, num_heads: int, head_dim: int, max_num_reqs: int) -> None:
        if k_cache.dtype != torch.bfloat16:
            return
        try:
            from vllm.v1.worker.gpu.triton_warmup import TritonWarmupTensor
            page_size = k_cache.shape[1]
            page_table_width = page_table.shape[1]
            columns = page_table_width * page_size
            k_ptr = TritonWarmupTensor(k_cache.dtype, shape=tuple(k_cache.shape))
            pt_ptr = TritonWarmupTensor(page_table.dtype, shape=(max_num_reqs, page_table_width))
            vb_ptr = TritonWarmupTensor(torch.int32)
            q_ptr = TritonWarmupTensor(k_cache.dtype, shape=(1, num_heads, head_dim))
            l_ptr = TritonWarmupTensor(torch.float32, shape=(1, columns))
            for tpp in (4, 8, 16):
                eff_tpp = min(tpp, max(1, triton.cdiv(columns, qsa_indexer_ops._DECODE_BLOCK_N)))
                qsa_indexer_ops._qsa_mqa_paged_uniform_kernel.warmup(
                    q_ptr, k_ptr, pt_ptr, vb_ptr, l_ptr,
                    num_heads * head_dim, head_dim,
                    k_cache.stride(0), k_cache.stride(1),
                    page_table.stride(0), columns,
                    PAGE_SIZE=page_size, PAGE_TABLE_WIDTH=page_table_width,
                    NUM_HEADS=num_heads, HEAD_DIM=head_dim,
                    DECODE_QUERY_LEN=1, BLOCK_N=qsa_indexer_ops._DECODE_BLOCK_N,
                    TILES_PER_PROG=eff_tpp, STAGES=2, launch_pdl=False,
                    num_warps=4,
                    grid=(1, triton.cdiv(columns, qsa_indexer_ops._DECODE_BLOCK_N * eff_tpp)),
                )
        except Exception as exc:
            logger.debug("[qwen4_qsa_prefill] PPU QSA indexer warmup skipped: %s", exc)

    if orig_warmup_mqa is not None:
        def _ppu_warmup_qsa_mqa_paged_decode(
            k_cache, page_table, *, num_heads: int, head_dim: int,
            max_decode_query_len: int, max_num_reqs: int, max_num_batched_tokens: int,
        ):
            ret = orig_warmup_mqa(
                k_cache, page_table, num_heads=num_heads, head_dim=head_dim,
                max_decode_query_len=max_decode_query_len,
                max_num_reqs=max_num_reqs,
                max_num_batched_tokens=max_num_batched_tokens,
            )
            _warm_ppu_indexer_tpp(k_cache, page_table, num_heads, head_dim, max_num_reqs)
            return ret

        qsa_indexer_ops.warmup_qsa_mqa_paged_decode = _ppu_warmup_qsa_mqa_paged_decode

    if orig_warmup_indexer is not None:
        def _ppu_warmup_qsa_indexer(
            k_cache, page_table, num_heads: int, head_dim: int, max_num_reqs: int, profiles
        ):
            ret = orig_warmup_indexer(k_cache, page_table, num_heads, head_dim, max_num_reqs, profiles)
            _warm_ppu_indexer_tpp(k_cache, page_table, num_heads, head_dim, max_num_reqs)
            return ret

        qsa_indexer_ops.warmup_qsa_indexer = _ppu_warmup_qsa_indexer

    logger.info(
        "[qwen4_qsa_prefill] Enabled PPU-ZW810E QSA decode Triton configs "
        "(splitk: bp<=16 single-pass BN=128/nw=4, bp<=32 sp=4, bp<=80 sp=8; indexer: tpp=4/8/16, nw=4)"
    )
    return True
