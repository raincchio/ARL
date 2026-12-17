"""Training adaptations and kernels for Qwen3.8-Flash-Next (Qwen4Exp).

Design goals (verified for 16x PPU-ZW810E colocate + ZeRO-3 + SP=8):
  1. Frozen CPU-pinned vocab-sharded PLE (`ngram_embedding`, 95.43 GiB BF16):
     - Skipped during HF `from_pretrained` / ZeRO-3 partitioned init (0 GiB GPU VRAM,
       0 GiB AdamW state, no 16x duplicate host copies).
     - Each training rank loads only its contiguous vocab slice directly from the
       checkpoint safetensors into pinned host RAM (5.96 GiB/rank on 16 ranks =
       95.43 GiB total node RAM).
     - Forward uses a Triton UVA gather kernel reading pinned host RAM directly
       from GPU + `all_gather(ngram_ids)` / `reduce_scatter(SUM)` across ranks
       with bounded peak workspace (~80 MB).
     - Packed sequence boundaries (`cu_seq_lens_q`) reset N-gram history alongside
       `eos_token_id` so packed trajectories never bleed across boundaries.
  2. Fast vectorized GPU QSA Indexer + O(L)-memory QSA Sparse Attention:
     - Eliminates HF's Python token loop (`for query_idx in range(seq_length)`)
       and 4D `[1, 1, L, L]` causal/indexer mask materialization.
     - Sequences with `L <= token_budget + compress_ratio - 1` (<= 2051) and the
       prefix `[0, 4 * block_topk)` of longer sequences run exact FlashAttention-2
       (`flash_attn_varlen_func`) with zero indexer overhead.
     - Longer positions `[4 * block_topk, L)` compute exact top-k 4-token blocks in
       tiled GPU chunks under `torch.no_grad()` and run a custom Triton QSA sparse
       forward + backward autograd function (`O(L)` memory, GQA-aware).
  3. Exact packed-boundary isolation for GDN (`linear_attn`) and PLE `conv1d`,
     plus full Ulysses Sequence Parallelism (`sp=4` / `sp=8` / `sp=16`) across
     QSA attention, GDN linear attention, and PLE dilated depthwise conv.
  4. Enables HF's native `grouped_mm` MoE expert path (`_experts_implementation`),
     replacing the 512-iteration Python `for` loop on `Qwen4ExpTextExperts`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import shutil
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_SHARD_KEY_RE = re.compile(r"^(.*\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")
_SINGLE_KEY_RE = re.compile(r"^(.*\.ple\.ple_embedding\.ngram_embedding)\.weight$")


# --------------------------------------------------------------------------- #
# Config / feature detection
# --------------------------------------------------------------------------- #

QWEN4_MODEL_TYPES = ("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")
QWEN4_MOE_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")


def _extract_model_type(cfg) -> str:
    if cfg is None:
        return ""
    if isinstance(cfg, dict):
        sub = cfg.get("text_config") or cfg
        return str(sub.get("model_type", cfg.get("model_type", "")))
    sub = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return str(getattr(sub, "model_type", getattr(cfg, "model_type", "")))


def is_qwen4_moe_config(cfg) -> bool:
    """Return True if ``cfg`` (dict or PretrainedConfig) is a Qwen4-MoE (e.g. Qwen4-35B-A3B) model."""
    return _extract_model_type(cfg) in QWEN4_MOE_MODEL_TYPES


def is_qwen4_exp_config(cfg) -> bool:
    """Return True if ``cfg`` (dict or PretrainedConfig) is a Qwen4Exp or Qwen4-MoE model."""
    return _extract_model_type(cfg) in QWEN4_MODEL_TYPES


def is_qwen4_exp_model(model) -> bool:
    return is_qwen4_exp_config(getattr(model, "config", None))


def freeze_ple_enabled() -> bool:
    """Default ON (1) for Qwen4Exp: PLE is frozen and CPU-offloaded."""
    raw = os.environ.get("KERNEL_RL_FREEZE_PLE", "1").strip().lower()
    return raw not in ("0", "false", "no")


def preserve_mtp_enabled() -> bool:
    """Whether ``preserve_ple_shards_on_save`` also extracts frozen ``mtp.*`` tensors.

    Defaults to ON when MTP speculative decoding is requested via
    ``KERNEL_RL_MTP_TOKENS`` / ``KERNEL_RL_SPECULATIVE_CONFIG`` or explicitly via
    ``KERNEL_RL_PRESERVE_MTP=1``. Set ``KERNEL_RL_PRESERVE_MTP=0`` to force off.
    """
    raw = os.environ.get("KERNEL_RL_PRESERVE_MTP", "").strip().lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    if os.environ.get("KERNEL_RL_SPECULATIVE_CONFIG", "").strip():
        return True
    raw_mtp = os.environ.get("KERNEL_RL_MTP_TOKENS", "").strip()
    try:
        return bool(raw_mtp and int(raw_mtp) > 0)
    except ValueError:
        return False


def cpu_adam_8bit_enabled() -> bool:
    """Default ON (1) for Qwen4Exp ZeRO-3 CPU optimizer offload.

    Standard FP32 DeepSpeedCPUAdam on 125.5B trainable params consumes ~2.3 TiB
    of host RAM (fp32 master + fp32 grad + fp32 grad_accum + fp32 m,v), which
    exceeds a 2.0 TiB node. Enabling ``Chunked8BitCPUAdamW`` + BF16 grad_accum +
    lazy subgroup FP32 grad buffers cuts DeepSpeed CPU RAM to ~0.94 TiB (~1.4 TiB
    saved) while keeping exact FP32 master weights and GPU-accelerated updates.
    """
    raw = os.environ.get("KERNEL_RL_8BIT_CPU_ADAM", "1").strip().lower()
    return raw not in ("0", "false", "no")


def activation_offload_tokens() -> int:
    """Local sequence-length threshold above which gradient-checkpointed decoder-layer
    inputs are offloaded to CPU RAM (default 16384 -> >131k full tokens under SP=8).

    Qwen4Exp uses ``hc_count=4`` (10,240 BF16 width = 20 KiB/token/layer). Across 48
    layers at ~252k tokens (``S_local=31.5k``), saved layer inputs alone consume
    ~28.8 GiB, causing OOM on 96 GiB colocate GPUs (56.6 GiB trainer cap) when ZeRO-3
    gathers an MoE layer's 3.125 GiB / 1.5625 GiB expert weights. Offloading only the
    checkpoint-saved layer inputs above this threshold frees ~18-30 GiB on long
    trajectories with zero overhead on normal chunks. Set ``0`` to disable.
    """
    raw = os.environ.get("KERNEL_RL_ACTIVATION_OFFLOAD_TOKENS", "16384").strip()
    if not raw:
        return 16384
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "[qwen4_exp] invalid KERNEL_RL_ACTIVATION_OFFLOAD_TOKENS=%r; using 16384", raw
        )
        return 16384


def moe_chunk_tokens() -> int:
    """Local token chunk size inside ``Qwen4ExpTextExperts`` (default 8192).

    HF ``grouped_mm`` materializes FP32 ``weighted_out`` (and its ``inv_perm`` copy)
    of shape ``[S_local * top_k, hidden_size]``, peaking at ~10-14 GiB on 252k
    trajectories (``S_local=31.5k, top_k=10``). Splitting ``experts.forward`` into
    token chunks (with inner gradient checkpointing when grad is enabled) caps MoE
    activation peak at ~2.7 GiB while remaining strictly inside the ``z3_leaf_module``
    (``layer.mlp``) so ZeRO-3's all-gather count and trace stay identical across ranks.
    Normal chunks (``<= 8192`` local tokens) take the unchunked fast path. Set ``0`` to
    disable.
    """
    raw = os.environ.get("KERNEL_RL_MOE_CHUNK_TOKENS", "8192").strip()
    if not raw:
        return 8192
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "[qwen4_exp] invalid KERNEL_RL_MOE_CHUNK_TOKENS=%r; using 8192", raw
        )
        return 8192


def _normalize_qwen4_text_dict(raw_dict: dict) -> dict:
    data = dict(raw_dict)
    if data.get("model_type") in ("qwen4_moe", "qwen4_moe_text"):
        data["model_type"] = "qwen4_exp_text"
    return data


def load_hf_config(model_name: str):
    """Load HF config, mapping ``qwen4_moe`` checkpoints onto ``Qwen4ExpConfig`` when needed.

    Qwen4-35B-A3B uses ``model_type="qwen4_moe"`` / ``"qwen4_moe_text"`` which is
    architecturally identical to ``qwen4_exp``. When the installed ``transformers``
    does not yet register ``qwen4_moe`` natively, construct HF's native
    ``Qwen4ExpConfig`` / ``Qwen4ExpTextConfig`` directly from ``config.json``.
    """
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    cfg_path = Path(model_name.split(":")[0]) / "config.json"
    if cfg_path.is_file():
        raw = json.loads(cfg_path.read_text())
        if isinstance(raw, dict) and is_qwen4_moe_config(raw):
            top_mt = str(raw.get("model_type", ""))
            if top_mt not in CONFIG_MAPPING:
                from transformers.models.qwen4_exp.configuration_qwen4_exp import (
                    Qwen4ExpConfig,
                    Qwen4ExpTextConfig,
                )

                if isinstance(raw.get("text_config"), dict):
                    mapped = dict(raw)
                    mapped["model_type"] = "qwen4_exp"
                    mapped["text_config"] = _normalize_qwen4_text_dict(raw["text_config"])
                    if isinstance(raw.get("vision_config"), dict):
                        vc = dict(raw["vision_config"])
                        if vc.get("model_type") in ("qwen4_moe", "qwen4_moe_vision"):
                            vc["model_type"] = "qwen4_exp_vision"
                        mapped["vision_config"] = vc
                    return Qwen4ExpConfig(**mapped)
                return Qwen4ExpTextConfig(**_normalize_qwen4_text_dict(raw))
    return AutoConfig.from_pretrained(model_name)


def ensure_hf_text_config(text_cfg, model_name: str | None = None):
    """Ensure ``text_cfg`` is HF's ``Qwen4ExpTextConfig`` (not vLLM's override).

    In colocate mode, rank 0 spawns vLLM before initializing the trainer. vLLM's
    ``get_config`` registers ``vllm.models.qwen4_exp.config.Qwen4ExpConfig`` into
    transformers' ``CONFIG_MAPPING``, whose ``Qwen4ExpTextConfig`` lacks HF fields
    such as ``seed`` and ``number_of_conv_states`` and leaves ``layer_types`` as
    ``"full_attention"`` instead of ``"qwen_sparse_attention"``. Rebuilding from
    HF's native class guarantees rank 0 and ranks 1..N construct identical modules.
    """
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    if isinstance(text_cfg, Qwen4ExpTextConfig):
        return text_cfg
    raw_dict = None
    if model_name:
        cfg_path = Path(model_name.split(":")[0]) / "config.json"
        if cfg_path.is_file():
            data = json.loads(cfg_path.read_text())
            raw_dict = data.get("text_config", data)
    if raw_dict is None:
        raw_dict = text_cfg.to_dict()
    return Qwen4ExpTextConfig(**_normalize_qwen4_text_dict(raw_dict))


def prepare_load_config(text_cfg, model_name: str | None = None):
    """Configure Qwen4Exp text_cfg before ``from_pretrained`` and return ``(text_cfg, attn_impl)``.

    - Rebuilds authentic HF ``Qwen4ExpTextConfig`` if vLLM shadowed ``CONFIG_MAPPING``.
    - Activates ``grouped_mm`` on ``Qwen4ExpTextExperts`` (replaces 512-iter loop).
    - Returns ``"sdpa"`` because ``Qwen4ExpForCausalLM._supports_flash_attn=False``;
      our packed QSA kernel is installed right after load.
    """
    text_cfg = ensure_hf_text_config(text_cfg, model_name=model_name)
    text_cfg._experts_implementation = "grouped_mm"
    return text_cfg, "sdpa"


def vllm_hf_overrides(cfg: dict) -> dict:
    """Return vLLM ``hf_overrides`` to map ``qwen4_moe`` onto ``qwen4_exp`` when needed."""
    if not isinstance(cfg, dict) or not is_qwen4_moe_config(cfg):
        return {}
    try:
        from vllm.model_executor.models import ModelRegistry

        supported = set(ModelRegistry.get_supported_archs())
        archs = cfg.get("architectures") or []
        if archs and all(a in supported for a in archs):
            return {}
    except Exception:
        pass
    if isinstance(cfg.get("text_config"), dict):
        overrides: dict = {
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "text_config": {"model_type": "qwen4_exp_text"},
        }
        if isinstance(cfg.get("vision_config"), dict):
            overrides["vision_config"] = {"model_type": "qwen4_exp"}
        return overrides
    return {
        "model_type": "qwen4_exp_text",
        "architectures": ["Qwen4ExpForCausalLM"],
    }


def vllm_env_defaults() -> dict[str, str]:
    """Recommended PPU environment defaults when spawning Qwen4Exp/Qwen4-MoE vLLM samplers."""
    env = {
        "VLLM_SAIL_MOE_BACKEND": "acext",
        "VLLM_SAIL_DENSE_BF16_DEEPGEMM": "0",
        "VLLM_PPU_MOE_BACKEND": "acext",
        "VLLM_PLE_CPU_OFFLOAD": "1",
        "TORCHINDUCTOR_SHAPE_PADDING": "0",
    }
    # Avoid overlayfs (/root/.cache or /root/.triton) Triton/Inductor races across TP workers.
    if not os.environ.get("TRITON_CACHE_DIR") or os.environ.get("TRITON_CACHE_DIR", "").startswith("/root/"):
        env["TRITON_CACHE_DIR"] = "/tmp/arl_triton_cache"
    if not os.environ.get("TORCHINDUCTOR_CACHE_DIR") or os.environ.get("TORCHINDUCTOR_CACHE_DIR", "").startswith("/root/"):
        env["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/arl_inductor_cache"
    return env


# --------------------------------------------------------------------------- #
# Triton UVA vocab-sharded PLE embedding gather (pinned CPU -> GPU, no_grad)
# --------------------------------------------------------------------------- #

@triton.jit
def _triton_uva_sharded_gather_kernel(
    weight_ptr,          # int64 raw host address of pinned CPU shard [local_rows, D]
    ids_ptr,             # int64 [N] global vocab ids (-1 = pad)
    output_ptr,          # bf16/fp16 [N, D] GPU output
    embedding_dim,
    row_start,
    row_end,
    IS_FP16: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= row_start) & (global_idx < row_end)
    local_idx = tl.where(in_range, global_idx - row_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if IS_FP16:
        w_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float16))
        vals = tl.load(w_ptr + local_idx * embedding_dim + offsets, mask=mask & in_range, other=0.0)
        tl.store(output_ptr + row_id * embedding_dim + offsets, tl.where(in_range, vals, 0.0).to(tl.float16), mask=mask)
    else:
        w_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
        vals = tl.load(w_ptr + local_idx * embedding_dim + offsets, mask=mask & in_range, other=0.0)
        tl.store(output_ptr + row_id * embedding_dim + offsets, tl.where(in_range, vals, 0.0).to(tl.bfloat16), mask=mask)


def _uva_sharded_gather(
    cpu_shard: torch.Tensor,
    row_start: int,
    row_end: int,
    ids: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Gather ``ids`` from a pinned CPU shard into a GPU tensor (0 for out-of-range)."""
    flat_ids = ids.reshape(-1).contiguous()
    n = flat_ids.numel()
    dim = cpu_shard.shape[1]
    out = torch.empty((n, dim), dtype=dtype, device=ids.device)
    if n == 0 or row_end <= row_start:
        out.zero_()
        return out.view(*ids.shape, dim)
    block_d = triton.next_power_of_2(dim)
    _triton_uva_sharded_gather_kernel[(n,)](
        cpu_shard.data_ptr(),
        flat_ids,
        out,
        dim,
        row_start,
        row_end,
        IS_FP16=(dtype == torch.float16),
        BLOCK_D=block_d,
    )
    return out.view(*ids.shape, dim)


@contextlib.contextmanager
def skip_ngram_embedding_during_load(text_cfg):
    """Skip allocating/loading the 95.43 GiB PLE ``ngram_embedding`` inside ZeRO-3.

    When ``freeze_ple_enabled()`` is True for Qwen4Exp, ``Qwen4ExpTextNGramEmbedding``
    skips creating its ``nn.Embedding`` parameter during ``from_pretrained`` and
    ignores ``*ngram_embedding*`` keys. ``install_cpu_sharded_ple`` then loads
    only this rank's vocab slice directly into pinned CPU RAM.
    """
    if not (is_qwen4_exp_config(text_cfg) and freeze_ple_enabled()):
        yield
        return

    from transformers.models.qwen4_exp import modeling_qwen4_exp as q4m

    orig_init = q4m.Qwen4ExpTextNGramEmbedding.__init__
    orig_ignore = list(getattr(q4m.Qwen4ExpPreTrainedModel, "_keys_to_ignore_on_load_unexpected", None) or [])

    def _patched_init(self, config, embedding_dim: int, layer_idx: int, ple_layer_index: int = 0):
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        head_dim_per_ngram = embedding_dim // self.ngram_heads
        self.seed = getattr(config, "seed", 1234)
        self.eos_token_id = (
            config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
        )
        self.head_vocab_sizes = []
        self.head_offsets = []
        self.total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = q4m._find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(self.total_vocab_size)
            self.total_vocab_size += size

        self.layer_multipliers = nn.Buffer(
            q4m._build_layer_multipliers(self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed)
        )
        self.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(self.head_vocab_sizes, dtype=torch.long))
        self.ngram_heads_offsets = nn.Buffer(torch.tensor(self.head_offsets, dtype=torch.long))
        ngram_vocab_divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(self.total_vocab_size / ngram_vocab_divisor) * ngram_vocab_divisor
        self._padded_vocab_size = padded_vocab_size
        self._head_dim_per_ngram = head_dim_per_ngram
        self.ngram_embedding = None  # Populated as pinned CPU shard after load

    q4m.Qwen4ExpTextNGramEmbedding.__init__ = _patched_init
    q4m.Qwen4ExpPreTrainedModel._keys_to_ignore_on_load_unexpected = orig_ignore + [r".*ngram_embedding.*"]
    try:
        yield
    finally:
        q4m.Qwen4ExpTextNGramEmbedding.__init__ = orig_init
        q4m.Qwen4ExpPreTrainedModel._keys_to_ignore_on_load_unexpected = orig_ignore


def _find_checkpoint_ngram_entries(model_dir: Path, layer_idx: int) -> list[tuple[str, Path]]:
    """Return ordered list of ``(tensor_key, safetensors_file)`` for a layer's ngram_embedding."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text()).get("weight_map", {})
    else:
        st_path = model_dir / "model.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"No safetensors index or model.safetensors in {model_dir}")
        from safetensors import safe_open

        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    marker = f"layers.{layer_idx}.ple.ple_embedding.ngram_embedding"
    sharded: list[tuple[int, str, Path]] = []
    single: list[tuple[str, Path]] = []
    for key, rel_file in weight_map.items():
        if marker not in key:
            continue
        m_sh = _SHARD_KEY_RE.match(key)
        if m_sh:
            sharded.append((int(m_sh.group(2)), key, model_dir / rel_file))
        elif _SINGLE_KEY_RE.match(key):
            single.append((key, model_dir / rel_file))
    if sharded:
        sharded.sort(key=lambda x: x[0])
        return [(k, p) for _, k, p in sharded]
    if single:
        return single
    raise RuntimeError(f"Could not find ngram_embedding keys for layer {layer_idx} in {model_dir}")


def _load_vocab_shard_pinned_cpu(
    entries: list[tuple[str, Path]],
    total_rows: int,
    head_dim: int,
    row_start: int,
    row_end: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load rows ``[row_start, row_end)`` directly from safetensors into pinned CPU RAM."""
    from safetensors import safe_open

    local_rows = max(0, row_end - row_start)
    pinned = torch.empty((local_rows, head_dim), dtype=dtype, pin_memory=torch.cuda.is_available())
    if local_rows == 0:
        return pinned

    cur_row = 0
    copied = 0
    for key, file_path in entries:
        with safe_open(str(file_path), framework="pt", device="cpu") as f:
            sl = f.get_slice(key)
            shard_rows, shard_dim = sl.get_shape()
            if shard_dim != head_dim:
                raise ValueError(f"PLE shard {key} dim {shard_dim} != expected {head_dim}")
            shard_end = cur_row + shard_rows
            ov_start = max(cur_row, row_start)
            ov_end = min(shard_end, row_end)
            if ov_start < ov_end:
                src_lo = ov_start - cur_row
                src_hi = ov_end - cur_row
                dst_lo = ov_start - row_start
                dst_hi = ov_end - row_start
                chunk = sl[src_lo:src_hi, :]
                pinned[dst_lo:dst_hi].copy_(chunk.to(dtype=dtype))
                copied += ov_end - ov_start
            cur_row = shard_end
    if copied != local_rows:
        raise RuntimeError(
            f"PLE shard load mismatch: expected {local_rows} rows for [{row_start}, {row_end}), "
            f"copied {copied} (checkpoint total rows={cur_row}, expected={total_rows})"
        )
    return pinned


def _compute_packed_ngram_ids(
    mod,
    full_input_ids: torch.Tensor,
    cu_seq_lens: torch.Tensor | None,
) -> torch.Tensor:
    """Compute `[B, S, ngram_heads]` global N-gram IDs with packed boundary resets.

    Resets N-gram history at both ``eos_token_id`` (matching HF) and every
    sequence start in ``cu_seq_lens`` (preventing cross-trajectory bleed in
    packed batches).
    """
    input_ids = full_input_ids.long()
    bsz, seq_len = input_ids.shape
    dev = input_ids.device
    eos_id = int(mod.eos_token_id)

    positions = torch.arange(seq_len, device=dev, dtype=torch.long)
    # Mark positions where a segment begins: after any EOS token, or at any cu_seq_lens start.
    # For token at pos p, history cannot look before segment_start[p].
    is_eos = input_ids == eos_id  # [B, S]
    prev_eos = torch.cat(
        [torch.full((bsz, 1), -1, dtype=torch.long, device=dev),
         torch.where(is_eos, positions.unsqueeze(0), -1)[:, :-1]],
        dim=1,
    )
    seg_start = torch.cummax(prev_eos, dim=1).values + 1  # [B, S]

    if cu_seq_lens is not None and bsz == 1 and cu_seq_lens.numel() > 2:
        # Mark every packed sequence boundary as a segment start as well.
        starts = torch.zeros(seq_len, dtype=torch.long, device=dev)
        cu_list = cu_seq_lens.tolist()
        for s in cu_list[:-1]:
            if 0 <= s < seq_len:
                starts[s] = s
        packed_start = torch.cummax(starts, dim=0).values.unsqueeze(0)
        seg_start = torch.maximum(seg_start, packed_start)

    pos_in_seg = positions.unsqueeze(0) - seg_start  # [B, S]
    shifted_tokens = [input_ids]
    for shift in range(1, mod.ngram_size):
        src_pos = (positions - shift).clamp_min(0).unsqueeze(0).expand(bsz, -1)
        shifted = input_ids.gather(dim=1, index=src_pos)
        valid = pos_in_seg >= shift
        shifted_tokens.append(torch.where(valid, shifted, input_ids.new_full((), eos_id)))

    multipliers = mod.layer_multipliers.to(dev)
    vocab_sizes = mod.ngram_heads_vocab_sizes.to(dev)
    offsets = mod.ngram_heads_offsets.to(dev)
    blocks = []
    for ngram in range(2, mod.ngram_size + 1):
        start_idx = (ngram - 2) * mod.heads_per_ngram
        end_idx = start_idx + mod.heads_per_ngram
        mixed_ids = shifted_tokens[0] * multipliers[0]
        for pos in range(1, ngram):
            mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[pos] * multipliers[pos])
        ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), vocab_sizes[start_idx:end_idx].view(1, 1, -1))
        blocks.append(ngram_ids + offsets[start_idx:end_idx].view(1, 1, -1))
    return torch.cat(blocks, dim=-1)  # [B, S, ngram_heads]


def _compute_packed_ngram_ids_sp(mod, input_ids: torch.Tensor, cu_seq_lens=None) -> torch.Tensor:
    """Compute exact local packed n-gram IDs with SP-aware full-sequence boundary isolation."""
    from arl.models import sequence_parallel

    sp_group = sequence_parallel.resolve_group(getattr(mod, "_q4_sp_group", None))
    if sp_group is not None and dist.is_initialized() and dist.get_world_size(sp_group) > 1:
        sp_world = dist.get_world_size(sp_group)
        sp_rank = dist.get_rank(sp_group)
        local_len = input_ids.shape[1]
        mb_cache = sequence_parallel.microbatch_cache()
        cache_key = ("ple_ngram_ids", id(mod), id(sp_group), local_len)
        cached = mb_cache.get(cache_key) if mb_cache is not None else None
        if cached is not None:
            return cached
        full_ids = torch.empty(
            (input_ids.shape[0], local_len * sp_world), dtype=input_ids.dtype, device=input_ids.device
        )
        dist.all_gather_into_tensor(full_ids[0], input_ids[0].contiguous(), group=sp_group)
        full_ngram_ids = _compute_packed_ngram_ids(mod, full_ids, cu_seq_lens)
        local_ngram_ids = full_ngram_ids[:, sp_rank * local_len : (sp_rank + 1) * local_len, :].contiguous()
        if mb_cache is not None:
            mb_cache[cache_key] = local_ngram_ids
        return local_ngram_ids
    return _compute_packed_ngram_ids(mod, input_ids, cu_seq_lens)


def _sharded_uva_ngram_forward(self, input_ids: torch.Tensor, past_key_values=None, cu_seq_lens=None) -> torch.Tensor:
    """Frozen CPU-sharded UVA lookup for ``Qwen4ExpTextNGramEmbedding``."""
    with torch.no_grad():
        dev = input_ids.device
        local_ngram_ids = _compute_packed_ngram_ids_sp(self, input_ids, cu_seq_lens)

        bsz, seq_len, n_heads = local_ngram_ids.shape
        head_dim = self._head_dim_per_ngram
        ple_dim = n_heads * head_dim
        dtype = self._ple_dtype

        world = dist.get_world_size() if dist.is_initialized() else 1
        if world == 1:
            emb = _uva_sharded_gather(
                self._ple_cpu_shard, self._ple_row_start, self._ple_row_end, local_ngram_ids, dtype
            )
            return emb.reshape(bsz, seq_len, ple_dim)

        # Multi-rank vocab-sharded lookup:
        # 1) Align local token counts across DP/SP ranks (different DP packs may differ in length).
        n_tok_local = bsz * seq_len
        n_tok_t = torch.tensor([n_tok_local], dtype=torch.long, device=dev)
        all_lens = torch.empty((world,), dtype=torch.long, device=dev)
        dist.all_gather_into_tensor(all_lens, n_tok_t)
        max_tok = int(all_lens.max().item())

        flat_local = local_ngram_ids.reshape(n_tok_local, n_heads)
        if n_tok_local < max_tok:
            padded_local = torch.full((max_tok, n_heads), -1, dtype=torch.long, device=dev)
            padded_local[:n_tok_local] = flat_local
        else:
            padded_local = flat_local.contiguous()

        all_ids = torch.empty((world, max_tok, n_heads), dtype=torch.long, device=dev)
        dist.all_gather_into_tensor(all_ids, padded_local)

        # 2) Chunked UVA gather + reduce_scatter_tensor(SUM) keeps peak GPU temp <= ~80 MB.
        #    Because rank vocab ranges are disjoint, exactly one rank contributes a non-zero row
        #    for each valid ID, so SUM recovers the exact embedding.
        chunk_tok = max(1, min(max_tok, max(64, 16384 // max(1, world))))
        out_full = torch.empty((max_tok, ple_dim), dtype=dtype, device=dev)
        for c0 in range(0, max_tok, chunk_tok):
            c1 = min(max_tok, c0 + chunk_tok)
            c_len = c1 - c0
            gathered = _uva_sharded_gather(
                self._ple_cpu_shard,
                self._ple_row_start,
                self._ple_row_end,
                all_ids[:, c0:c1, :],
                dtype,
            ).reshape(world, c_len, ple_dim)
            dist.reduce_scatter_tensor(out_full[c0:c1], gathered, op=dist.ReduceOp.SUM)
            del gathered
        return out_full[:n_tok_local].reshape(bsz, seq_len, ple_dim)


def install_cpu_sharded_ple(model, model_name: str, dtype: torch.dtype) -> int:
    """Attach pinned CPU-sharded PLE tables to every ``Qwen4ExpTextNGramEmbedding``."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding

    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    model_dir = Path(model_name.split(":")[0])
    installed = 0
    for mod in model.modules():
        if not isinstance(mod, Qwen4ExpTextNGramEmbedding):
            continue
        total_rows = getattr(mod, "_padded_vocab_size", None)
        head_dim = getattr(mod, "_head_dim_per_ngram", None)
        if total_rows is None:
            # Fallback if ngram_embedding wasn't skipped (e.g. unit test constructed via from_config)
            w = mod.ngram_embedding.weight.detach()
            total_rows, head_dim = w.shape
            rows_per_rank = (total_rows + world - 1) // world
            row_start = min(rank * rows_per_rank, total_rows)
            row_end = min((rank + 1) * rows_per_rank, total_rows)
            pinned = torch.empty(
                (max(0, row_end - row_start), head_dim),
                dtype=dtype,
                pin_memory=torch.cuda.is_available(),
            )
            if row_end > row_start:
                pinned.copy_(w[row_start:row_end].to(device="cpu", dtype=dtype))
            mod.ngram_embedding = None
        else:
            rows_per_rank = (total_rows + world - 1) // world
            row_start = min(rank * rows_per_rank, total_rows)
            row_end = min((rank + 1) * rows_per_rank, total_rows)
            entries = _find_checkpoint_ngram_entries(model_dir, mod.layer_idx)
            pinned = _load_vocab_shard_pinned_cpu(entries, total_rows, head_dim, row_start, row_end, dtype)

        mod._padded_vocab_size = total_rows
        mod._head_dim_per_ngram = head_dim
        mod._ple_cpu_shard = pinned
        mod._ple_row_start = row_start
        mod._ple_row_end = row_end
        mod._ple_dtype = dtype
        mod._ple_source_dir = str(model_dir)
        mod._q4_cpu_sharded = True
        mod.forward = types.MethodType(_sharded_uva_ngram_forward, mod)
        installed += 1
        if rank == 0:
            logger.info(
                "[qwen4_exp] PLE layer %d ngram_embedding CPU-sharded across %d rank(s): "
                "total=%d x %d (%.2f GiB), local_shard=[%d:%d] (%.2f GiB pinned CPU, 0 GiB GPU)",
                mod.layer_idx, world, total_rows, head_dim,
                total_rows * head_dim * pinned.element_size() / 2**30,
                row_start, row_end, pinned.numel() * pinned.element_size() / 2**30,
            )
    return installed


def freeze_ple_and_indexer_params(model) -> tuple[int, int]:
    """Freeze PLE params (when enabled) and QSA indexer params (zero-grad topk)."""
    n_ple = 0
    n_idx = 0
    do_ple = freeze_ple_enabled()
    for name, p in model.named_parameters():
        if do_ple and ".ple." in name:
            if p.requires_grad:
                p.requires_grad = False
                n_ple += 1
        elif ".self_attn.indexer." in name:
            # QSA indexer produces discrete top-k indices -> mathematically zero gradient.
            # Freezing avoids dead trainable params inside ZeRO-3 optimizer state.
            if p.requires_grad:
                p.requires_grad = False
                n_idx += 1
    if n_ple or n_idx:
        logger.info("[qwen4_exp] frozen %d PLE param(s) (KERNEL_RL_FREEZE_PLE=%d) and %d QSA indexer param(s)",
                    n_ple, int(do_ple), n_idx)
    return n_ple, n_idx


def preserve_ple_shards_on_save(base_model_name: str, out_dir: str) -> None:
    """Symlink frozen PLE ngram_embedding shards from base checkpoint into saved ``out_dir``.

    Also normalizes ``layer_types`` ("qwen_sparse_attention" -> "full_attention") in
    ``config.json`` so saved checkpoints reload cleanly in both HF and vLLM.
    """
    base_dir = Path(base_model_name.split(":")[0])
    dst_dir = Path(out_dir)

    # 1) Normalize layer_types in config.json for vLLM compatibility.
    cfg_path = dst_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        tc = cfg.get("text_config", cfg)
        if isinstance(tc.get("layer_types"), list):
            fixed = ["full_attention" if x == "qwen_sparse_attention" else x for x in tc["layer_types"]]
            if fixed != tc["layer_types"]:
                tc["layer_types"] = fixed
                cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    # 1b) Copy custom remote-code helpers (e.g. Qwen4 tokenizer/processor modules) if present.
    for py_name in ("tokenization_qwen4.py", "encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py"):
        src_py = base_dir / py_name
        dst_py = dst_dir / py_name
        if src_py.is_file() and not dst_py.is_file():
            shutil.copy2(src_py, dst_py)

    if not freeze_ple_enabled() and not preserve_mtp_enabled():
        return

    # 2) Link/copy ngram_embedding shards (and optionally isolated mtp.* tensors) from base_dir.
    base_idx_path = base_dir / "model.safetensors.index.json"
    if not base_idx_path.is_file():
        return
    base_wm: dict[str, str] = json.loads(base_idx_path.read_text()).get("weight_map", {})
    ple_wm = {k: v for k, v in base_wm.items() if "ngram_embedding" in k} if freeze_ple_enabled() else {}
    mtp_wm = (
        {k: v for k, v in base_wm.items() if k.startswith("mtp.") or ".mtp." in k}
        if preserve_mtp_enabled()
        else {}
    )
    if not ple_wm and not mtp_wm:
        return

    dst_idx_path = dst_dir / "model.safetensors.index.json"
    if dst_idx_path.is_file():
        dst_idx = json.loads(dst_idx_path.read_text())
        dst_wm = dst_idx.setdefault("weight_map", {})
    elif (dst_dir / "model.safetensors").is_file():
        from safetensors import safe_open

        with safe_open(str(dst_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            dst_wm = {k: "model.safetensors" for k in f.keys()}
        dst_idx = {"metadata": {}, "weight_map": dst_wm}
    else:
        return

    # Detect whether dst keys use "model.language_model." or "model." prefix.
    has_mm_prefix = any(k.startswith("model.language_model.") for k in dst_wm)
    for k, fname in ple_wm.items():
        # Avoid colliding with freshly written shard filenames by prefixing symlinks.
        link_name = f"ple_frozen_{fname}"
        src_file = (base_dir / fname).resolve()
        dst_file = dst_dir / link_name
        if not dst_file.exists():
            try:
                os.symlink(src_file, dst_file)
            except OSError:
                shutil.copy2(src_file, dst_file)
        out_key = k
        if not has_mm_prefix and out_key.startswith("model.language_model."):
            out_key = "model." + out_key[len("model.language_model."):]
        dst_wm[out_key] = link_name

    # Extract only frozen mtp.* tensors into an isolated safetensors file (base shards mix mtp.*
    # with trained main-model weights, so symlinking whole shards would overwrite policy weights).
    missing_mtp = {k: v for k, v in mtp_wm.items() if k not in dst_wm}
    if missing_mtp:
        from safetensors import safe_open
        from safetensors.torch import save_file

        mtp_file = "mtp_frozen.safetensors"
        mtp_path = dst_dir / mtp_file
        if not mtp_path.is_file():
            by_file: dict[str, list[str]] = {}
            for k, fname in missing_mtp.items():
                by_file.setdefault(fname, []).append(k)
            tensors: dict[str, torch.Tensor] = {}
            for fname, keys in by_file.items():
                with safe_open(str(base_dir / fname), framework="pt", device="cpu") as sf:
                    for k in keys:
                        tensors[k] = sf.get_tensor(k)
            save_file(tensors, str(mtp_path))
        for k in missing_mtp:
            dst_wm[k] = mtp_file

    dst_idx_path.write_text(json.dumps(dst_idx, indent=2, sort_keys=True))


# --------------------------------------------------------------------------- #
# Triton QSA Sparse Attention Forward + Backward (exact, O(L) memory, GQA)
# --------------------------------------------------------------------------- #

@triton.jit
def _qsa_sparse_fwd_kernel(
    Q, K, V, Out, LSE,
    SelBlocks,           # [L_sparse, K_blk] int32
    stride_q_t, stride_q_h, stride_q_d,
    stride_k_t, stride_k_h, stride_k_d,
    stride_v_t, stride_v_h, stride_v_d,
    stride_o_t, stride_o_h, stride_o_d,
    stride_lse_t, stride_lse_h,
    stride_sb_t, stride_sb_k,
    scale,
    start_q,             # int32 offset of first sparse query in [0, L)
    L_kv,
    K_blk,
    GQA_GROUP: tl.constexpr,
    COMPRESS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    qi = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // GQA_GROUP
    t = start_q + qi

    d_offs = tl.arange(0, HEAD_DIM)
    q_vec = tl.load(Q + qi * stride_q_t + hq * stride_q_h + d_offs * stride_q_d).to(tl.float32)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    sub_offs = tl.arange(0, COMPRESS)  # [0, 1, 2, 3]
    b_offs = tl.arange(0, BLOCK_B)

    k_base = K + hkv * stride_k_h
    v_base = V + hkv * stride_v_h
    sb_row = SelBlocks + qi * stride_sb_t

    for bi in range(0, K_blk, BLOCK_B):
        blk_idx = bi + b_offs
        blk_mask = blk_idx < K_blk
        b_ids = tl.load(sb_row + blk_idx * stride_sb_k, mask=blk_mask, other=-1)  # [BLOCK_B]
        tok_pos = b_ids[:, None] * COMPRESS + sub_offs[None, :]  # [BLOCK_B, C]
        tok_pos_flat = tl.reshape(tok_pos, (BLOCK_B * COMPRESS,))
        tok_valid = (tok_pos_flat >= 0) & (tok_pos_flat <= t) & (tok_pos_flat < L_kv)
        safe_pos = tl.where(tok_valid, tok_pos_flat, 0)

        k_tile = tl.load(
            k_base + safe_pos[:, None] * stride_k_t + d_offs[None, :] * stride_k_d,
            mask=tok_valid[:, None],
            other=0.0,
        ).to(tl.float32)  # [BLOCK_N, D]
        scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scale
        scores = tl.where(tok_valid, scores, -float("inf"))

        m_block = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(tok_valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_tile = tl.load(
            v_base + safe_pos[:, None] * stride_v_t + d_offs[None, :] * stride_v_d,
            mask=tok_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_new

    # Always include causal tail tokens: [((t + 1) // C) * C .. t] (0..C-1 tokens)
    tail_start = ((t + 1) // COMPRESS) * COMPRESS
    tail_len = (t + 1) - tail_start
    if tail_len > 0:
        t_pos = tail_start + sub_offs
        t_valid = sub_offs < tail_len
        safe_t = tl.where(t_valid, t_pos, 0)
        k_tail = tl.load(
            k_base + safe_t[:, None] * stride_k_t + d_offs[None, :] * stride_k_d,
            mask=t_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        s_tail = tl.sum(k_tail * q_vec[None, :], axis=1) * scale
        s_tail = tl.where(t_valid, s_tail, -float("inf"))
        m_tail = tl.max(s_tail, axis=0)
        m_new = tl.maximum(m_i, m_tail)
        alpha = tl.exp(m_i - m_new)
        p_tail = tl.where(t_valid, tl.exp(s_tail - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p_tail, axis=0)
        v_tail = tl.load(
            v_base + safe_t[:, None] * stride_v_t + d_offs[None, :] * stride_v_d,
            mask=t_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p_tail[:, None] * v_tail, axis=0)
        m_i = m_new

    out_vec = acc / l_i
    lse_val = m_i + tl.log(l_i)
    tl.store(Out + qi * stride_o_t + hq * stride_o_h + d_offs * stride_o_d, out_vec.to(Out.dtype.element_ty))
    tl.store(LSE + qi * stride_lse_t + hq * stride_lse_h, lse_val)


@triton.jit
def _qsa_sparse_bwd_dq_kernel(
    Q, K, V, dO, LSE, Delta, dQ,
    SelBlocks,
    stride_q_t, stride_q_h, stride_q_d,
    stride_k_t, stride_k_h, stride_k_d,
    stride_v_t, stride_v_h, stride_v_d,
    stride_do_t, stride_do_h, stride_do_d,
    stride_lse_t, stride_lse_h,
    stride_dq_t, stride_dq_h, stride_dq_d,
    stride_sb_t, stride_sb_k,
    scale,
    start_q,
    L_kv,
    K_blk,
    GQA_GROUP: tl.constexpr,
    COMPRESS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    qi = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // GQA_GROUP
    t = start_q + qi

    d_offs = tl.arange(0, HEAD_DIM)
    q_vec = tl.load(Q + qi * stride_q_t + hq * stride_q_h + d_offs * stride_q_d).to(tl.float32)
    do_vec = tl.load(dO + qi * stride_do_t + hq * stride_do_h + d_offs * stride_do_d).to(tl.float32)
    lse_val = tl.load(LSE + qi * stride_lse_t + hq * stride_lse_h)
    delta_val = tl.load(Delta + qi * stride_lse_t + hq * stride_lse_h)

    dq_acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    sub_offs = tl.arange(0, COMPRESS)
    b_offs = tl.arange(0, BLOCK_B)

    k_base = K + hkv * stride_k_h
    v_base = V + hkv * stride_v_h
    sb_row = SelBlocks + qi * stride_sb_t

    for bi in range(0, K_blk, BLOCK_B):
        blk_idx = bi + b_offs
        blk_mask = blk_idx < K_blk
        b_ids = tl.load(sb_row + blk_idx * stride_sb_k, mask=blk_mask, other=-1)
        tok_pos = b_ids[:, None] * COMPRESS + sub_offs[None, :]
        tok_pos_flat = tl.reshape(tok_pos, (BLOCK_B * COMPRESS,))
        tok_valid = (tok_pos_flat >= 0) & (tok_pos_flat <= t) & (tok_pos_flat < L_kv)
        safe_pos = tl.where(tok_valid, tok_pos_flat, 0)

        k_tile = tl.load(
            k_base + safe_pos[:, None] * stride_k_t + d_offs[None, :] * stride_k_d,
            mask=tok_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        v_tile = tl.load(
            v_base + safe_pos[:, None] * stride_v_t + d_offs[None, :] * stride_v_d,
            mask=tok_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scale
        p = tl.where(tok_valid, tl.exp(scores - lse_val), 0.0)
        dp = tl.sum(v_tile * do_vec[None, :], axis=1)
        ds = p * (dp - delta_val) * scale
        dq_acc += tl.sum(ds[:, None] * k_tile, axis=0)

    tail_start = ((t + 1) // COMPRESS) * COMPRESS
    tail_len = (t + 1) - tail_start
    if tail_len > 0:
        t_pos = tail_start + sub_offs
        t_valid = sub_offs < tail_len
        safe_t = tl.where(t_valid, t_pos, 0)
        k_tail = tl.load(
            k_base + safe_t[:, None] * stride_k_t + d_offs[None, :] * stride_k_d,
            mask=t_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        v_tail = tl.load(
            v_base + safe_t[:, None] * stride_v_t + d_offs[None, :] * stride_v_d,
            mask=t_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k_tail * q_vec[None, :], axis=1) * scale
        p = tl.where(t_valid, tl.exp(scores - lse_val), 0.0)
        dp = tl.sum(v_tail * do_vec[None, :], axis=1)
        ds = p * (dp - delta_val) * scale
        dq_acc += tl.sum(ds[:, None] * k_tail, axis=0)

    tl.store(dQ + qi * stride_dq_t + hq * stride_dq_h + d_offs * stride_dq_d, dq_acc.to(dQ.dtype.element_ty))


@triton.jit
def _qsa_sparse_bwd_dkv_kernel(
    Q, K, V, dO, LSE, Delta, dK_fp32, dV_fp32,
    SelBlocks,
    stride_q_t, stride_q_h, stride_q_d,
    stride_k_t, stride_k_h, stride_k_d,
    stride_v_t, stride_v_h, stride_v_d,
    stride_do_t, stride_do_h, stride_do_d,
    stride_lse_t, stride_lse_h,
    stride_dk_t, stride_dk_h, stride_dk_d,
    stride_sb_t, stride_sb_k,
    scale,
    start_q,
    L_kv,
    K_blk,
    GQA_GROUP: tl.constexpr,
    COMPRESS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Accumulate dK, dV for one sparse query across all GQA heads sharing ``hkv``."""
    qi = tl.program_id(0)
    hkv = tl.program_id(1)
    t = start_q + qi
    d_offs = tl.arange(0, HEAD_DIM)
    sub_offs = tl.arange(0, COMPRESS)

    k_base = K + hkv * stride_k_h
    v_base = V + hkv * stride_v_h
    dk_base = dK_fp32 + hkv * stride_dk_h
    dv_base = dV_fp32 + hkv * stride_dk_h
    sb_row = SelBlocks + qi * stride_sb_t
    hq_start = hkv * GQA_GROUP

    for bi in range(0, K_blk):
        b_id = tl.load(sb_row + bi * stride_sb_k)
        tok_pos = b_id * COMPRESS + sub_offs
        tok_valid = (b_id >= 0) & (tok_pos <= t) & (tok_pos < L_kv)
        safe_pos = tl.where(tok_valid, tok_pos, 0)

        k_tile = tl.load(
            k_base + safe_pos[:, None] * stride_k_t + d_offs[None, :] * stride_k_d,
            mask=tok_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        v_tile = tl.load(
            v_base + safe_pos[:, None] * stride_v_t + d_offs[None, :] * stride_v_d,
            mask=tok_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        dk_acc = tl.zeros((COMPRESS, HEAD_DIM), dtype=tl.float32)
        dv_acc = tl.zeros((COMPRESS, HEAD_DIM), dtype=tl.float32)

        for g in tl.static_range(0, GQA_GROUP):
            hq = hq_start + g
            q_vec = tl.load(Q + qi * stride_q_t + hq * stride_q_h + d_offs * stride_q_d).to(tl.float32)
            do_vec = tl.load(dO + qi * stride_do_t + hq * stride_do_h + d_offs * stride_do_d).to(tl.float32)
            lse_val = tl.load(LSE + qi * stride_lse_t + hq * stride_lse_h)
            delta_val = tl.load(Delta + qi * stride_lse_t + hq * stride_lse_h)
            scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scale
            p = tl.where(tok_valid, tl.exp(scores - lse_val), 0.0)
            dp = tl.sum(v_tile * do_vec[None, :], axis=1)
            ds = p * (dp - delta_val) * scale
            dv_acc += p[:, None] * do_vec[None, :]
            dk_acc += ds[:, None] * q_vec[None, :]

        tl.atomic_add(
            dk_base + safe_pos[:, None] * stride_dk_t + d_offs[None, :] * stride_dk_d,
            dk_acc,
            mask=tok_valid[:, None],
        )
        tl.atomic_add(
            dv_base + safe_pos[:, None] * stride_dk_t + d_offs[None, :] * stride_dk_d,
            dv_acc,
            mask=tok_valid[:, None],
        )

    tail_start = ((t + 1) // COMPRESS) * COMPRESS
    tail_len = (t + 1) - tail_start
    if tail_len > 0:
        t_pos = tail_start + sub_offs
        t_valid = sub_offs < tail_len
        safe_t = tl.where(t_valid, t_pos, 0)
        k_tail = tl.load(
            k_base + safe_t[:, None] * stride_k_t + d_offs[None, :] * stride_k_d,
            mask=t_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        v_tail = tl.load(
            v_base + safe_t[:, None] * stride_v_t + d_offs[None, :] * stride_v_d,
            mask=t_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        dk_acc = tl.zeros((COMPRESS, HEAD_DIM), dtype=tl.float32)
        dv_acc = tl.zeros((COMPRESS, HEAD_DIM), dtype=tl.float32)
        for g in tl.static_range(0, GQA_GROUP):
            hq = hq_start + g
            q_vec = tl.load(Q + qi * stride_q_t + hq * stride_q_h + d_offs * stride_q_d).to(tl.float32)
            do_vec = tl.load(dO + qi * stride_do_t + hq * stride_do_h + d_offs * stride_do_d).to(tl.float32)
            lse_val = tl.load(LSE + qi * stride_lse_t + hq * stride_lse_h)
            delta_val = tl.load(Delta + qi * stride_lse_t + hq * stride_lse_h)
            scores = tl.sum(k_tail * q_vec[None, :], axis=1) * scale
            p = tl.where(t_valid, tl.exp(scores - lse_val), 0.0)
            dp = tl.sum(v_tail * do_vec[None, :], axis=1)
            ds = p * (dp - delta_val) * scale
            dv_acc += p[:, None] * do_vec[None, :]
            dk_acc += ds[:, None] * q_vec[None, :]
        tl.atomic_add(
            dk_base + safe_t[:, None] * stride_dk_t + d_offs[None, :] * stride_dk_d,
            dk_acc,
            mask=t_valid[:, None],
        )
        tl.atomic_add(
            dv_base + safe_t[:, None] * stride_dk_t + d_offs[None, :] * stride_dk_d,
            dv_acc,
            mask=t_valid[:, None],
        )


class _QSASparseAttnFn(torch.autograd.Function):
    """Exact QSA sparse attention for queries ``[start_q, L)`` attending to ``selected_blocks``."""

    @staticmethod
    def forward(ctx, q_sparse, k, v, selected_blocks, scale: float, start_q: int, compress_ratio: int):
        q_sparse = q_sparse.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        selected_blocks = selected_blocks.contiguous()
        l_sparse, h_q, head_dim = q_sparse.shape
        l_kv, h_kv, _ = k.shape
        k_blk = selected_blocks.shape[1]
        gqa = h_q // h_kv
        out = torch.empty_like(q_sparse)
        lse = torch.empty((l_sparse, h_q), dtype=torch.float32, device=q_sparse.device)
        block_b = 4  # 4 * 4 = 16 KV tokens per tile
        _qsa_sparse_fwd_kernel[(l_sparse, h_q)](
            q_sparse, k, v, out, lse, selected_blocks,
            q_sparse.stride(0), q_sparse.stride(1), q_sparse.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            lse.stride(0), lse.stride(1),
            selected_blocks.stride(0), selected_blocks.stride(1),
            scale, start_q, l_kv, k_blk,
            GQA_GROUP=gqa, COMPRESS=compress_ratio, HEAD_DIM=head_dim, BLOCK_B=block_b,
        )
        ctx.save_for_backward(q_sparse, k, v, out, lse, selected_blocks)
        ctx.scale = scale
        ctx.start_q = start_q
        ctx.compress_ratio = compress_ratio
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q_sparse, k, v, out, lse, selected_blocks = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        l_sparse, h_q, head_dim = q_sparse.shape
        l_kv, h_kv, _ = k.shape
        k_blk = selected_blocks.shape[1]
        gqa = h_q // h_kv
        delta = (grad_out.float() * out.float()).sum(dim=-1).contiguous()  # [L_sparse, H_q]

        dq = torch.empty_like(q_sparse)
        _qsa_sparse_bwd_dq_kernel[(l_sparse, h_q)](
            q_sparse, k, v, grad_out, lse, delta, dq, selected_blocks,
            q_sparse.stride(0), q_sparse.stride(1), q_sparse.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
            lse.stride(0), lse.stride(1),
            dq.stride(0), dq.stride(1), dq.stride(2),
            selected_blocks.stride(0), selected_blocks.stride(1),
            ctx.scale, ctx.start_q, l_kv, k_blk,
            GQA_GROUP=gqa, COMPRESS=ctx.compress_ratio, HEAD_DIM=head_dim, BLOCK_B=4,
        )

        dk_fp32 = torch.zeros((l_kv, h_kv, head_dim), dtype=torch.float32, device=k.device)
        dv_fp32 = torch.zeros((l_kv, h_kv, head_dim), dtype=torch.float32, device=v.device)
        _qsa_sparse_bwd_dkv_kernel[(l_sparse, h_kv)](
            q_sparse, k, v, grad_out, lse, delta, dk_fp32, dv_fp32, selected_blocks,
            q_sparse.stride(0), q_sparse.stride(1), q_sparse.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
            lse.stride(0), lse.stride(1),
            dk_fp32.stride(0), dk_fp32.stride(1), dk_fp32.stride(2),
            selected_blocks.stride(0), selected_blocks.stride(1),
            ctx.scale, ctx.start_q, l_kv, k_blk,
            GQA_GROUP=gqa, COMPRESS=ctx.compress_ratio, HEAD_DIM=head_dim,
        )
        return dq, dk_fp32.to(k.dtype), dv_fp32.to(v.dtype), None, None, None, None


@torch.no_grad()
def _qsa_select_blocks_for_seq(
    indexer,
    q_idx: torch.Tensor,     # [L, index_n_heads, index_head_dim] (after q_layernorm + RoPE)
    raw_keys: torch.Tensor,  # [L, index_head_dim]
    cos: torch.Tensor,       # [L, rotary_dim]
    sin: torch.Tensor,       # [L, rotary_dim]
    q_chunk: int = 512,
    pooled_keys_normed: torch.Tensor | None = None,  # [n_blocks, index_head_dim] after k_layernorm
) -> torch.Tensor:
    """Vectorized GPU QSA block selection for a single sequence of length ``L > 4 * block_topk``.

    Returns ``selected_blocks`` of shape ``[L - start_q, block_topk]`` (int32),
    matching HF ``Qwen4ExpTextQSAIndexer`` exactly in O(L) memory.
    """
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    seq_len = q_idx.shape[0]
    c = indexer.compress_ratio
    block_topk = indexer.block_topk
    start_q = block_topk * c  # queries < start_q see all causal tokens densely
    n_blocks = seq_len // c

    # Compressed block keys: mean over C tokens -> k_layernorm -> RoPE at block start
    if pooled_keys_normed is not None:
        pooled_keys = pooled_keys_normed
    else:
        key_groups = raw_keys[: n_blocks * c].view(n_blocks, c, indexer.index_head_dim)
        pooled_keys = key_groups.float().mean(dim=1).to(raw_keys.dtype)
        pooled_keys = indexer.k_layernorm(pooled_keys)
    group_starts = torch.arange(0, n_blocks * c, c, device=q_idx.device, dtype=torch.long)
    block_k = apply_rotary_pos_emb(
        pooled_keys.unsqueeze(0).unsqueeze(1),  # [1, 1, n_blocks, D]
        cos=cos.index_select(0, group_starts).unsqueeze(0),
        sin=sin.index_select(0, group_starts).unsqueeze(0),
        unsqueeze_dim=1,
    ).squeeze(0).squeeze(0).float()  # [n_blocks, D]
    block_k_t = block_k.transpose(0, 1).contiguous()  # [D, n_blocks]

    l_sparse = seq_len - start_q
    selected = torch.empty((l_sparse, block_topk), dtype=torch.int32, device=q_idx.device)
    inv_sqrt_d = 1.0 / math.sqrt(indexer.index_head_dim)
    blk_ids = torch.arange(n_blocks, device=q_idx.device, dtype=torch.int32).unsqueeze(0)

    for q0 in range(0, l_sparse, q_chunk):
        q1 = min(l_sparse, q0 + q_chunk)
        # q_sub: [M, H_idx, D] -> scores_h: [M, H_idx, n_blocks]
        q_sub = q_idx[start_q + q0 : start_q + q1].float()
        scores = torch.matmul(q_sub, block_k_t)  # [M, H_idx, n_blocks]
        scores = torch.relu(scores).sum(dim=1) * inv_sqrt_d  # [M, n_blocks]
        # Only complete blocks strictly inside [0, t] are visible: num_complete_blocks(t) = (t + 1) // C
        t_pos = torch.arange(start_q + q0, start_q + q1, device=q_idx.device, dtype=torch.int32)
        num_complete = ((t_pos + 1) // c).unsqueeze(1)  # [M, 1]
        scores = scores.masked_fill(blk_ids >= num_complete, -float("inf"))
        top_idx = scores.topk(block_topk, dim=-1).indices.to(torch.int32)
        selected[q0:q1] = top_idx.sort(dim=-1).values
    return selected


def _qsa_packed_attention_core(
    q: torch.Tensor,          # [S, H_q, D]
    k: torch.Tensor,          # [S, H_kv, D]
    v: torch.Tensor,          # [S, H_kv, D]
    cu_seq_lens: torch.Tensor,
    max_seq_len: int,
    scaling: float,
    indexer,
    index_q_full: torch.Tensor | None,
    raw_keys_full: torch.Tensor | None,
    cos_full: torch.Tensor | None,
    sin_full: torch.Tensor | None,
    pooled_keys_by_seg: dict[tuple[int, int], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Run exact packed QSA attention: FlashAttn-2 for dense parts, Triton sparse for long tails."""
    from flash_attn import flash_attn_varlen_func

    c = indexer.compress_ratio
    block_topk = indexer.block_topk
    dense_limit = block_topk * c + (c - 1)  # <= 2051: every causal token fits in budget

    if max_seq_len <= dense_limit:
        return flash_attn_varlen_func(
            q, k, v, cu_seq_lens, cu_seq_lens, max_seq_len, max_seq_len,
            dropout_p=0.0, softmax_scale=scaling, causal=True,
        )

    cu_list = cu_seq_lens.tolist()
    outs = []
    start_q = block_topk * c
    for s0, s1 in zip(cu_list[:-1], cu_list[1:]):
        L = s1 - s0
        if L <= 0:
            continue
        q_s, k_s, v_s = q[s0:s1], k[s0:s1], v[s0:s1]
        if L <= dense_limit:
            cu_1 = torch.tensor([0, L], dtype=torch.int32, device=q.device)
            outs.append(
                flash_attn_varlen_func(
                    q_s, k_s, v_s, cu_1, cu_1, L, L,
                    dropout_p=0.0, softmax_scale=scaling, causal=True,
                )
            )
        else:
            # Prefix [0, start_q): dense causal FlashAttention-2
            cu_pre = torch.tensor([0, start_q], dtype=torch.int32, device=q.device)
            out_pre = flash_attn_varlen_func(
                q_s[:start_q], k_s[:start_q], v_s[:start_q], cu_pre, cu_pre, start_q, start_q,
                dropout_p=0.0, softmax_scale=scaling, causal=True,
            )
            # Suffix [start_q, L): exact QSA sparse attention
            sel_blocks = _qsa_select_blocks_for_seq(
                indexer,
                index_q_full[s0:s1],
                raw_keys_full[s0:s1],
                cos_full[s0:s1],
                sin_full[s0:s1],
                pooled_keys_normed=(
                    pooled_keys_by_seg.get((s0, s1)) if pooled_keys_by_seg is not None else None
                ),
            )
            out_suf = _QSASparseAttnFn.apply(
                q_s[start_q:], k_s, v_s, sel_blocks, scaling, start_q, c,
            )
            outs.append(torch.cat([out_pre, out_suf], dim=0))
    return torch.cat(outs, dim=0)


# --------------------------------------------------------------------------- #
# Module forward replacements (packed + Ulysses SP)
# --------------------------------------------------------------------------- #

def _qwen4_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    past_key_values=None,
    **kwargs,
):
    """Fast packed (+ optional Ulysses SP) QSA attention replacing HF's O(L^2) loop."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_rotary_pos_emb

    cu_q = kwargs.get("cu_seq_lens_q")
    if past_key_values is not None or (cu_q is None and hidden_states.shape[0] > 1):
        # Fallback for non-packed multi-row batches or cached inference: build cu_seqlens
        # from 2D padding mask if available, or run per-row packed!
        bsz, seq_len, _ = hidden_states.shape
        if past_key_values is None:
            # Build packed cu_seqlens over the [B, T] rows (handling right-padded attention_mask)
            cos_all, sin_all = position_embeddings
            row_outs = []
            for b in range(bsz):
                row_len = seq_len
                if attention_mask is not None and attention_mask.ndim == 2:
                    row_len = max(1, int(attention_mask[b].sum().item()))
                cu_1 = torch.tensor([0, row_len], dtype=torch.int32, device=hidden_states.device)
                r_out, _ = _qwen4_attention_forward(
                    self,
                    hidden_states[b : b + 1, :row_len],
                    (cos_all[b : b + 1, :row_len], sin_all[b : b + 1, :row_len]),
                    attention_mask=None,
                    past_key_values=None,
                    cu_seq_lens_q=cu_1,
                    max_length_q=row_len,
                )
                if row_len < seq_len:
                    r_out = F.pad(r_out, (0, 0, 0, seq_len - row_len))
                row_outs.append(r_out)
            return torch.cat(row_outs, dim=0), None
        return self._q4_orig_forward(
            hidden_states, position_embeddings, attention_mask=attention_mask,
            past_key_values=past_key_values, **kwargs,
        )

    input_shape = hidden_states.shape[:-1]  # (1, S_local)
    seq_local = input_shape[1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings
    cos = cos[:, -seq_local:, :]
    sin = sin[:, -seq_local:, :]

    if cu_q is None:
        cu_q = torch.tensor([0, seq_local], dtype=torch.int32, device=hidden_states.device)
        max_len_q = seq_local
    else:
        max_len_q = int(kwargs.get("max_length_q") or (cu_q[1:] - cu_q[:-1]).max().item())

    query_states, gate = torch.chunk(
        self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)
    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)  # [1, Hq, S_loc, D]
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    from arl.models import sequence_parallel

    sp_group = sequence_parallel.resolve_group(getattr(self, "_q4_sp_group", None))
    use_sp = sp_group is not None and dist.is_initialized() and dist.get_world_size(sp_group) > 1
    indexer = self.indexer
    dense_limit = indexer.block_topk * indexer.compress_ratio + (indexer.compress_ratio - 1)

    # Indexer runs under no_grad. To keep DeepSpeed ZeRO-3's prefetch trace
    # invariant across short (<= dense_limit), single-long, and multi-long packs
    # across ranks, always invoke each of the 3 indexer submodules EXACTLY ONCE
    # in the same order: index_qk_proj -> q_layernorm -> k_layernorm.
    # Previously k_layernorm ran inside _qsa_select_blocks_for_seq once per long
    # sequence in the pack, causing rank-divergent trace invalidation ("expected
    # o_proj, got k_layernorm") and NCCL collective mismatch on ZeRO-3 prefetch.
    index_q_full = raw_keys_full = cos_full = sin_full = None
    pooled_keys_by_seg: dict[tuple[int, int], torch.Tensor] | None = None
    if max_len_q > dense_limit:
        with torch.no_grad():
            qk = indexer.index_qk_proj(hidden_states)
            idx_q, idx_k = torch.split(
                qk,
                [indexer.index_n_heads * indexer.index_head_dim, indexer.index_kv_heads * indexer.index_head_dim],
                dim=-1,
            )
            idx_q = indexer.q_layernorm(idx_q.reshape(1, seq_local, indexer.index_n_heads, indexer.index_head_dim))
            idx_q = apply_rotary_pos_emb(idx_q, cos=cos, sin=sin, unsqueeze_dim=2)[0]  # [S_loc, H_idx, D_idx]
            idx_k = idx_k.reshape(seq_local, indexer.index_head_dim)
            if use_sp:
                sp_w = dist.get_world_size(sp_group)
                full_len = seq_local * sp_w
                # 1) Fuse idx_q + idx_k into a single all_gather_into_tensor.
                q_flat_dim = indexer.index_n_heads * indexer.index_head_dim
                k_flat_dim = indexer.index_head_dim
                idx_qk_local = torch.cat((idx_q.reshape(seq_local, q_flat_dim), idx_k), dim=-1).contiguous()
                idx_qk_full = idx_qk_local.new_empty((full_len, q_flat_dim + k_flat_dim))
                dist.all_gather_into_tensor(idx_qk_full, idx_qk_local, group=sp_group)
                index_q_full = idx_qk_full[:, :q_flat_dim].reshape(
                    full_len, indexer.index_n_heads, indexer.index_head_dim
                )
                raw_keys_full = idx_qk_full[:, q_flat_dim:]
                # 2) Deduplicate cos/sin all_gather across all QSA layers (fwd + GC recompute).
                mb_cache = sequence_parallel.microbatch_cache()
                rope_key = ("qsa_rope_full", id(sp_group), seq_local, cos.shape[-1], cos.dtype)
                cached_rope = mb_cache.get(rope_key) if mb_cache is not None else None
                if cached_rope is not None:
                    cos_full, sin_full = cached_rope
                else:
                    rope_dim = cos.shape[-1]
                    cs_local = torch.cat((cos[0], sin[0]), dim=-1).contiguous()
                    cs_full = cs_local.new_empty((full_len, rope_dim * 2))
                    dist.all_gather_into_tensor(cs_full, cs_local, group=sp_group)
                    cos_full, sin_full = cs_full[:, :rope_dim].contiguous(), cs_full[:, rope_dim:].contiguous()
                    if mb_cache is not None:
                        mb_cache[rope_key] = (cos_full, sin_full)
            else:
                index_q_full, raw_keys_full, cos_full, sin_full = idx_q, idx_k, cos[0], sin[0]

            # Pool all long sequences in the pack and run k_layernorm ONCE as a single batch.
            c = indexer.compress_ratio
            cu_list = cu_q.tolist()
            seg_keys: list[tuple[int, int]] = []
            seg_counts: list[int] = []
            pooled_parts: list[torch.Tensor] = []
            for s0, s1 in zip(cu_list[:-1], cu_list[1:]):
                L = s1 - s0
                if L > dense_limit:
                    n_blocks = L // c
                    key_groups = raw_keys_full[s0 : s0 + n_blocks * c].view(n_blocks, c, indexer.index_head_dim)
                    pooled_parts.append(key_groups.float().mean(dim=1).to(raw_keys_full.dtype))
                    seg_keys.append((s0, s1))
                    seg_counts.append(n_blocks)
            if pooled_parts:
                normed_all = indexer.k_layernorm(torch.cat(pooled_parts, dim=0))
                pooled_keys_by_seg = dict(zip(seg_keys, torch.split(normed_all, seg_counts, dim=0)))
            else:
                _ = indexer.k_layernorm(raw_keys_full[:1])
    else:
        with torch.no_grad():
            _qk1 = indexer.index_qk_proj(hidden_states[:, :1])
            _q1, _k1 = torch.split(
                _qk1,
                [indexer.index_n_heads * indexer.index_head_dim, indexer.index_kv_heads * indexer.index_head_dim],
                dim=-1,
            )
            _ = indexer.q_layernorm(_q1.reshape(1, 1, indexer.index_n_heads, indexer.index_head_dim))
            _ = indexer.k_layernorm(_k1.reshape(1, indexer.index_head_dim))

    if use_sp:
        sp_w = dist.get_world_size(sp_group)
        q_t = query_states.transpose(1, 2)
        k_t = key_states.transpose(1, 2)
        v_t = value_states.transpose(1, 2)
        if sp_w > key_states.shape[1] and sp_w % key_states.shape[1] == 0:
            q_in = sequence_parallel._gather_positions(q_t, sp_group)[0]
            k_in, v_in = sequence_parallel._gather_kv_heads(k_t[0], v_t[0], sp_group)
        else:
            q_in, k_in, v_in = [
                t[0] for t in sequence_parallel._gather_positions_packed((q_t, k_t, v_t), sp_group)
            ]
        out_full = _qsa_packed_attention_core(
            q_in, k_in, v_in, cu_q, max_len_q, self.scaling,
            indexer, index_q_full, raw_keys_full, cos_full, sin_full,
            pooled_keys_by_seg=pooled_keys_by_seg,
        )
        attn_output = sequence_parallel._scatter_positions(out_full.unsqueeze(0), sp_group)  # [1, S_loc, Hq, D]
    else:
        q_in = query_states.transpose(1, 2)[0]
        k_in = key_states.transpose(1, 2)[0]
        v_in = value_states.transpose(1, 2)[0]
        attn_output = _qsa_packed_attention_core(
            q_in, k_in, v_in, cu_q, max_len_q, self.scaling,
            indexer, index_q_full, raw_keys_full, cos_full, sin_full,
            pooled_keys_by_seg=pooled_keys_by_seg,
        ).unsqueeze(0)

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = self.o_proj(attn_output)
    return attn_output, None


def _packed_depthwise_conv1d_halo(
    x_w: torch.Tensor,
    w3: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    halo: int,
    dilation: int,
    cu_seqlens: torch.Tensor | None,
    sp_group,
) -> torch.Tensor:
    """Exact depthwise causal conv1d under SP via O(halo) P2P halo exchange.

    ``x_w`` has shape ``[1, C, S_loc]`` with ``S_loc >= halo``. Preserves exact
    packed sequence boundaries (zeroing left context across ``cu_seqlens`` splits)
    and exact gradients w.r.t. both ``x_w`` and ``w3``.
    """
    from arl.models import sequence_parallel

    _, channels, seq_loc = x_w.shape
    sp_rank = dist.get_rank(sp_group)
    sp_world = dist.get_world_size(sp_group)
    g_start = sp_rank * seq_loc
    g_end = g_start + seq_loc

    prev_tail = (
        sequence_parallel._halo_shift_right(x_w, halo, sp_group)
        if halo > 0
        else x_w.new_empty((1, channels, 0))
    )

    if cu_seqlens is None or cu_seqlens.numel() <= 2:
        cu_list = [0, seq_loc * sp_world]
    else:
        cu_list = cu_seqlens.tolist()

    parts: list[torch.Tensor] = []
    for s0, s1 in zip(cu_list[:-1], cu_list[1:]):
        if s1 <= g_start or s0 >= g_end:
            continue
        a = max(s0, g_start)
        b = min(s1, g_end)
        if b <= a:
            continue
        x_seg = x_w[:, :, a - g_start : b - g_start]
        if halo == 0:
            padded = x_seg
        elif a > g_start:
            # Segment starts inside this rank: strictly zero left context.
            padded = F.pad(x_seg, (halo, 0))
        else:
            avail_hist = g_start - s0
            keep = min(halo, avail_hist)
            if keep == halo:
                padded = torch.cat((prev_tail, x_seg), dim=-1)
            elif keep > 0:
                zeros = x_w.new_zeros((1, channels, halo - keep))
                padded = torch.cat((zeros, prev_tail[:, :, halo - keep :], x_seg), dim=-1)
            else:
                padded = F.pad(x_seg, (halo, 0))
        parts.append(F.conv1d(padded, weight=w3, bias=bias, dilation=dilation, groups=channels))
    out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    if halo > 0 and prev_tail.requires_grad:
        # Ensure every rank (including rank 0 or ranks starting right on a packed
        # boundary where prev_tail is unused) enters _HaloShift.backward in lockstep.
        out = out + prev_tail.sum() * 0.0
    return out


def _packed_causal_conv1d(x: torch.Tensor, weight: torch.Tensor, bias, activation: str | None, cu_seqlens):
    """Exact depthwise causal conv1d with packed sequence boundary isolation."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import ACT2FN

    _, channels, seq_len = x.shape
    pad = weight.shape[-1] - 1
    w3 = weight.unsqueeze(1)
    x_w = x.to(weight.dtype)

    if cu_seqlens is None or x.shape[0] != 1 or cu_seqlens.numel() <= 2:
        out = F.conv1d(x_w, weight=w3, bias=bias, padding=pad, groups=channels)[:, :, :seq_len]
    else:
        cu_list = cu_seqlens.tolist()
        parts = []
        for s0, s1 in zip(cu_list[:-1], cu_list[1:]):
            L = s1 - s0
            if L <= 0:
                continue
            seg = F.conv1d(x_w[:, :, s0:s1], weight=w3, bias=bias, padding=pad, groups=channels)[:, :, :L]
            parts.append(seg)
        out = torch.cat(parts, dim=-1)
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(x.dtype)


def _packed_chunk_gdn(q, k, v, g, beta, cu_seqlens, output_final_state=False):
    """Exact chunked gated delta rule with packed sequence boundary isolation."""
    from transformers.models.qwen4_exp.modeling_qwen4_exp import torch_chunk_gated_delta_rule

    if cu_seqlens is None or q.shape[0] != 1 or cu_seqlens.numel() <= 2:
        return torch_chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=None,
            output_final_state=output_final_state, use_qk_l2norm_in_kernel=True,
        )
    cu_list = cu_seqlens.tolist()
    parts = []
    for s0, s1 in zip(cu_list[:-1], cu_list[1:]):
        if s1 <= s0:
            continue
        seg_out, _ = torch_chunk_gated_delta_rule(
            q[:, s0:s1], k[:, s0:s1], v[:, s0:s1],
            g=g[:, s0:s1], beta=beta[:, s0:s1],
            initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True,
        )
        parts.append(seg_out)
    return torch.cat(parts, dim=1), None


def _qwen4_gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    """Packed + Ulysses SP ``Qwen4ExpTextGatedDeltaNet.forward``."""
    from arl.models import sequence_parallel
    from transformers.models.qwen4_exp.modeling_qwen4_exp import ACT2FN, apply_mask_to_padding_states

    if cache_params is not None:
        return self._q4_orig_forward(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

    cu_q = kwargs.get("cu_seq_lens_q")
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape

    mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # [B, conv_dim, S_loc]
    z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)

    sp_group = sequence_parallel.resolve_group(getattr(self, "_q4_sp_group", None))
    use_sp = sp_group is not None and dist.is_initialized() and dist.get_world_size(sp_group) > 1

    w_conv = self.conv1d.weight.squeeze(1)
    conv_halo = w_conv.shape[-1] - 1
    if use_sp:
        if batch_size == 1 and seq_len >= conv_halo:
            # Halo exchange: ~60 KB P2P instead of 2x full-tensor all_to_all_single.
            out_conv = _packed_depthwise_conv1d_halo(
                mixed_qkv.to(w_conv.dtype),
                w_conv.unsqueeze(1),
                self.conv1d.bias,
                halo=conv_halo,
                dilation=1,
                cu_seqlens=cu_q,
                sp_group=sp_group,
            )
            if self.activation is not None:
                out_conv = ACT2FN[self.activation](out_conv)
            mixed_qkv = out_conv.to(mixed_qkv.dtype)
        else:
            sp_rank, sp_world = dist.get_rank(sp_group), dist.get_world_size(sp_group)
            full_qkv = sequence_parallel._gather_positions(mixed_qkv.transpose(1, 2), sp_group).transpose(1, 2)
            w_loc = w_conv.chunk(sp_world)[sp_rank]
            b_loc = self.conv1d.bias.chunk(sp_world)[sp_rank] if self.conv1d.bias is not None else None
            full_qkv = _packed_causal_conv1d(full_qkv, w_loc, b_loc, self.activation, cu_q)
            mixed_qkv = sequence_parallel._scatter_positions(full_qkv.transpose(1, 2), sp_group).transpose(1, 2)
    else:
        mixed_qkv = _packed_causal_conv1d(mixed_qkv, w_conv, self.conv1d.bias, self.activation, cu_q)

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    kv_repeat = self.num_v_heads // self.num_k_heads

    if use_sp:
        sp_world = dist.get_world_size(sp_group)
        delay_repeat = kv_repeat > 1 and (self.num_k_heads % sp_world == 0)
        if kv_repeat > 1 and not delay_repeat:
            query = query.repeat_interleave(kv_repeat, dim=2)
            key = key.repeat_interleave(kv_repeat, dim=2)
        # Single fused all-to-all for (g[fp32], query, key, value, beta); delaying
        # repeat_interleave cuts Q/K traffic by kv_repeat (3x Qwen3.8, 2x Qwen4-35B).
        g, query, key, value, beta = sequence_parallel._gather_positions_packed(
            (g, query, key, value, beta), sp_group
        )
        if delay_repeat:
            query = query.repeat_interleave(kv_repeat, dim=2)
            key = key.repeat_interleave(kv_repeat, dim=2)
        core_attn_out, _ = _packed_chunk_gdn(query, key, value, g, beta, cu_q)
        core_attn_out = sequence_parallel._scatter_positions(core_attn_out, sp_group)
    else:
        if kv_repeat > 1:
            query = query.repeat_interleave(kv_repeat, dim=2)
            key = key.repeat_interleave(kv_repeat, dim=2)
        core_attn_out, _ = _packed_chunk_gdn(query, key, value, g, beta, cu_q)

    core_attn_out = self.norm(core_attn_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))


def _packed_dilated_short_conv(ple_mod, x: torch.Tensor, cu_seqlens) -> torch.Tensor:
    """Exact dilated depthwise conv1d for PLE with packed boundary isolation + optional SP."""
    from arl.models import sequence_parallel

    sp_group = sequence_parallel.resolve_group(getattr(ple_mod, "_q4_sp_group", None))
    use_sp = sp_group is not None and dist.is_initialized() and dist.get_world_size(sp_group) > 1
    state_len = ple_mod.short_conv_state_len
    dilation = ple_mod.conv1d.dilation[0]

    def _run_conv(t_cdt: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        channels = t_cdt.shape[1]
        if cu_seqlens is None or t_cdt.shape[0] != 1 or cu_seqlens.numel() <= 2:
            padded = F.pad(t_cdt, (state_len, 0))
            return F.silu(F.conv1d(padded, w, bias=None, dilation=dilation, groups=channels))
        cu_list = cu_seqlens.tolist()
        parts = []
        for s0, s1 in zip(cu_list[:-1], cu_list[1:]):
            if s1 <= s0:
                continue
            padded = F.pad(t_cdt[:, :, s0:s1], (state_len, 0))
            parts.append(F.silu(F.conv1d(padded, w, bias=None, dilation=dilation, groups=channels)))
        return torch.cat(parts, dim=-1)

    if use_sp:
        if x.shape[0] == 1 and x.shape[1] >= state_len:
            w = ple_mod.conv1d.weight
            out = F.silu(
                _packed_depthwise_conv1d_halo(
                    x.transpose(1, 2).to(w.dtype),
                    w,
                    None,
                    halo=state_len,
                    dilation=dilation,
                    cu_seqlens=cu_seqlens,
                    sp_group=sp_group,
                )
            ).to(x.dtype)
            return out.transpose(1, 2)
        sp_rank, sp_world = dist.get_rank(sp_group), dist.get_world_size(sp_group)
        full = sequence_parallel._gather_positions(x, sp_group).transpose(1, 2)  # [1, C_loc, S_full]
        w_loc = ple_mod.conv1d.weight.chunk(sp_world)[sp_rank]
        out = _run_conv(full, w_loc).transpose(1, 2)  # [1, S_full, C_loc]
        return sequence_parallel._scatter_positions(out, sp_group)
    return _run_conv(x.transpose(1, 2), ple_mod.conv1d.weight).transpose(1, 2)


def _qwen4_ple_forward(self, hidden_states, input_ids, past_key_values=None, conv_mask=None, cu_seq_lens=None):
    from transformers.models.qwen4_exp.modeling_qwen4_exp import apply_mask_to_padding_states

    if past_key_values is not None:
        return self._q4_orig_forward(hidden_states, input_ids, past_key_values, conv_mask=conv_mask)

    if getattr(self.ple_embedding, "_q4_cpu_sharded", False):
        embeddings = self.ple_embedding(input_ids, None, cu_seq_lens=cu_seq_lens)
    else:
        ngram_ids = _compute_packed_ngram_ids_sp(self.ple_embedding, input_ids, cu_seq_lens)
        w_dev = self.ple_embedding.ngram_embedding.weight.device
        embeddings = self.ple_embedding.ngram_embedding(ngram_ids.to(w_dev)).to(ngram_ids.device).flatten(-2)
    key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
    value = self.value_proj(embeddings)
    query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    gated_value_normed = self.norm_conv(gated_value.flatten(-2))
    gated_value = gated_value.flatten(-2)
    if conv_mask is not None:
        gated_value = apply_mask_to_padding_states(gated_value, conv_mask)
        gated_value_normed = apply_mask_to_padding_states(gated_value_normed, conv_mask)
    return gated_value + _packed_dilated_short_conv(self, gated_value_normed, cu_seq_lens)


def _qwen4_decoder_layer_forward_with_ple(
    self,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    conv_mask=None,
    past_key_values=None,
    ple_input_ids=None,
    **kwargs,
):
    """Forward ``cu_seq_lens_q`` into ``self.ple`` (preserved across gradient checkpointing)."""
    if self.ple is not None:
        hidden_states = hidden_states + self.ple(
            hidden_states, ple_input_ids, past_key_values,
            conv_mask=conv_mask, cu_seq_lens=kwargs.get("cu_seq_lens_q"),
        )
    hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
    if self.layer_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states, cache_params=past_key_values, attention_mask=conv_mask, **kwargs
        )
    else:
        hidden_states, _ = self.self_attn(
            hidden_states, position_embeddings, attention_mask=attention_mask,
            past_key_values=past_key_values, **kwargs,
        )
    injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    hidden_states = hyper_input + injection.flatten(-2)

    hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
    hidden_states = self.mlp(hidden_states)
    injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    hidden_states = hyper_input + injection.flatten(-2)
    return hidden_states


def _wrap_gc_func_with_cpu_offload(orig_gc_fn, *, _allow_cpu_for_test: bool = False):
    """Wrap a ``GradientCheckpointingLayer._gradient_checkpointing_func`` so that
    when the layer's input ``hidden_states`` exceeds ``activation_offload_tokens()``,
    only that checkpoint-saved layer input is moved to CPU RAM during forward and
    restored to its original device when backward reaches the layer.
    """
    if getattr(orig_gc_fn, "_q4_cpu_offload_wrapped", False):
        return orig_gc_fn

    def _offload_gc_func(func, *args, **kwargs):
        threshold = activation_offload_tokens()
        hs = args[0] if args and isinstance(args[0], torch.Tensor) else None
        device_ok = hs is not None and (hs.is_cuda or _allow_cpu_for_test)
        if (
            threshold <= 0
            or not device_ok
            or hs.ndim < 2
            or hs.shape[-2] <= threshold
        ):
            return orig_gc_fn(func, *args, **kwargs)

        target_device = hs.device
        target_ptr = hs.data_ptr()
        target_numel = hs.numel()

        def _pack(t: torch.Tensor):
            if (
                t.device == target_device
                and t.data_ptr() == target_ptr
                and t.numel() == target_numel
            ):
                # Pageable CPU copy is synchronous w.r.t. the current CUDA stream so
                # the GPU input buffer can be reclaimed immediately after the layer.
                cpu_copy = t.detach().clone() if _allow_cpu_for_test and not t.is_cuda else t.detach().to("cpu")
                return (True, target_device, cpu_copy)
            return (False, None, t)

        def _unpack(packed):
            offloaded, dev, t = packed
            if offloaded:
                return t.to(dev)
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            return orig_gc_fn(func, *args, **kwargs)

    _offload_gc_func._q4_cpu_offload_wrapped = True
    _offload_gc_func._q4_orig_gc_fn = orig_gc_fn
    return _offload_gc_func


def _ensure_layer_activation_offload(base_model) -> int:
    """Lazily wrap each checkpointed decoder layer's ``_gradient_checkpointing_func``.

    Invoked from ``_qwen4_text_model_forward`` so it works regardless of whether
    ``gradient_checkpointing_enable()`` is called before or after
    ``install_training_optimizations()``.
    """
    layers = getattr(base_model, "layers", None)
    if not layers:
        return 0
    wrapped = 0
    for layer in layers:
        if not getattr(layer, "gradient_checkpointing", False):
            continue
        gc_fn = getattr(layer, "_gradient_checkpointing_func", None)
        if gc_fn is not None and not getattr(gc_fn, "_q4_cpu_offload_wrapped", False):
            layer._gradient_checkpointing_func = _wrap_gc_func_with_cpu_offload(gc_fn)
            wrapped += 1
    return wrapped


def _qwen4_chunked_experts_forward(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Token-chunked ``Qwen4ExpTextExperts.forward`` with inner gradient checkpointing.

    Runs strictly inside the ``z3_leaf_module`` (``layer.mlp``), so ZeRO-3 gathers
    and releases ``gate_up_proj`` / ``down_proj`` once at the ``mlp`` boundary
    regardless of how many chunks each rank executes.
    """
    chunk_size = moe_chunk_tokens()
    num_tokens = hidden_states.shape[0]
    if chunk_size <= 0 or num_tokens <= chunk_size:
        return self._q4_orig_forward(hidden_states, top_k_index, top_k_weights)

    use_ckpt = self.training and torch.is_grad_enabled()
    # Match outer DecoderLayer's use_reentrant=True whenever an input requires grad
    # (avoids PyTorch 2.13's non-reentrant metadata check under ZeRO-3); fall back to
    # use_reentrant=False if only module weights require grad.
    use_reentrant = bool(hidden_states.requires_grad or top_k_weights.requires_grad)
    outs: list[torch.Tensor] = []
    for start in range(0, num_tokens, chunk_size):
        end = min(num_tokens, start + chunk_size)
        hs_c = hidden_states[start:end]
        idx_c = top_k_index[start:end]
        w_c = top_k_weights[start:end]
        if use_ckpt:
            outs.append(
                torch.utils.checkpoint.checkpoint(
                    self._q4_orig_forward,
                    hs_c,
                    idx_c,
                    w_c,
                    use_reentrant=use_reentrant,
                )
            )
        else:
            outs.append(self._q4_orig_forward(hs_c, idx_c, w_c))
    return torch.cat(outs, dim=0)


def _qwen4_text_model_forward(self, *args, **kwargs):
    """Skip HF's O(S^2) 4D causal mask builder on packed inputs and ensure layer offload."""
    if self.training:
        _ensure_layer_activation_offload(self)
    use_cache = kwargs.get("use_cache")
    if use_cache is None:
        use_cache = getattr(self.config, "use_cache", False)
    if (
        kwargs.get("cu_seq_lens_q") is not None
        and kwargs.get("attention_mask") is None
        and kwargs.get("past_key_values") is None
        and not use_cache
    ):
        kwargs["attention_mask"] = {"full_attention": None, "linear_attention": None}
    return self._q4_orig_forward(*args, **kwargs)


def install_training_optimizations(model, sp_group=None) -> None:
    """Install QSA/GDN/PLE packed training optimizations (and optional Ulysses SP) on ``model``."""
    base = model.model if hasattr(model, "model") else model
    if not hasattr(base, "_q4_orig_forward"):
        base._q4_orig_forward = base.forward
        base.forward = types.MethodType(_qwen4_text_model_forward, base)

    n_qsa = n_gdn = n_ple = n_moe = 0
    for layer in base.layers:
        if layer.ple is not None:
            layer.ple._q4_sp_group = sp_group
            layer.ple.ple_embedding._q4_sp_group = sp_group
            if not hasattr(layer.ple, "_q4_orig_forward"):
                layer.ple._q4_orig_forward = layer.ple.forward
                layer.ple.forward = types.MethodType(_qwen4_ple_forward, layer.ple)
                layer.forward = types.MethodType(_qwen4_decoder_layer_forward_with_ple, layer)
            n_ple += 1
        if layer.layer_type == "linear_attention":
            layer.linear_attn._q4_sp_group = sp_group
            if not hasattr(layer.linear_attn, "_q4_orig_forward"):
                layer.linear_attn._q4_orig_forward = layer.linear_attn.forward
                layer.linear_attn.forward = types.MethodType(_qwen4_gdn_forward, layer.linear_attn)
            n_gdn += 1
        else:
            layer.self_attn._q4_sp_group = sp_group
            if not hasattr(layer.self_attn, "_q4_orig_forward"):
                layer.self_attn._q4_orig_forward = layer.self_attn.forward
                layer.self_attn.forward = types.MethodType(_qwen4_attention_forward, layer.self_attn)
            n_qsa += 1
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        if experts is not None:
            if not hasattr(experts, "_q4_orig_forward"):
                experts._q4_orig_forward = experts.forward
                experts.forward = types.MethodType(_qwen4_chunked_experts_forward, experts)
            n_moe += 1

    _ensure_layer_activation_offload(base)
    sp_sz = dist.get_world_size(sp_group) if (sp_group is not None and dist.is_initialized()) else 1
    logger.info(
        "[qwen4_exp] installed packed training kernels: %d QSA, %d GDN, %d PLE, %d MoE layer(s), "
        "SP=%d, experts=grouped_mm (chunk=%d), act_offload_tokens=%d",
        n_qsa, n_gdn, n_ple, n_moe, sp_sz, moe_chunk_tokens(), activation_offload_tokens(),
    )


# --------------------------------------------------------------------------- #
# Memory-efficient GPU-chunked 8-bit CPU AdamW + lazy ZeRO-3 CPU grad buffers
# --------------------------------------------------------------------------- #

@triton.jit
def _triton_8bit_adamw_chunk_kernel(
    p_ptr,
    g_ptr,
    mq_ptr,
    ms_ptr,
    vq_ptr,
    vs_ptr,
    bf16_out_ptr,
    n_elements,
    lr,
    beta1,
    beta2,
    eps,
    wd_scale,
    inv_bc1,
    inv_sqrt_bc2,
    grad_scale,
    WRITE_BF16_OUT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused blockwise 8-bit AdamW chunk update (1 program = 1 quantization block)."""
    bid = tl.program_id(0)
    offs = bid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32) * grad_scale
    mq = tl.load(mq_ptr + offs, mask=mask, other=0).to(tl.float32)
    vq = tl.load(vq_ptr + offs, mask=mask, other=0).to(tl.float32)
    ms = tl.load(ms_ptr + bid).to(tl.float32)
    vs = tl.load(vs_ptr + bid).to(tl.float32)

    # Dequantize m (signed int8) and v (unsigned uint8 of sqrt(v))
    m = mq * (ms * (1.0 / 127.0))
    sqrt_v = vq * (vs * (1.0 / 255.0))
    v = sqrt_v * sqrt_v

    # Exact FP32 decoupled AdamW update
    p = p * wd_scale
    m = m * beta1 + g * (1.0 - beta1)
    v = v * beta2 + g * g * (1.0 - beta2)
    denom = tl.sqrt_rn(tl.maximum(v, 0.0)) * inv_sqrt_bc2 + eps
    p = p - (lr * inv_bc1) * tl.div_rn(m, denom)

    # Re-quantize m (blockwise int8) and sqrt(v) (blockwise uint8) in registers
    m_masked = tl.where(mask, m, 0.0)
    new_ms = tl.max(tl.abs(m_masked), axis=0)
    inv_ms = tl.where(new_ms > 0.0, tl.div_rn(127.0, tl.maximum(new_ms, 1e-30)), 0.0)
    m_q = tl.extra.cuda.libdevice.rint(m_masked * inv_ms)
    m_q = tl.minimum(tl.maximum(m_q, -127.0), 127.0).to(tl.int8)

    sv_masked = tl.where(mask, tl.sqrt_rn(tl.maximum(v, 0.0)), 0.0)
    new_vs = tl.max(sv_masked, axis=0)
    inv_vs = tl.where(new_vs > 0.0, tl.div_rn(255.0, tl.maximum(new_vs, 1e-30)), 0.0)
    v_q = tl.extra.cuda.libdevice.rint(sv_masked * inv_vs)
    v_q = tl.minimum(tl.maximum(v_q, 0.0), 255.0).to(tl.uint8)

    tl.store(p_ptr + offs, p, mask=mask)
    tl.store(mq_ptr + offs, m_q, mask=mask)
    tl.store(vq_ptr + offs, v_q, mask=mask)
    tl.store(ms_ptr + bid, new_ms)
    tl.store(vs_ptr + bid, new_vs)
    if WRITE_BF16_OUT:
        tl.store(bf16_out_ptr + offs, p.to(tl.bfloat16), mask=mask)


class Chunked8BitCPUAdamW(torch.optim.Optimizer):
    """Blockwise 8-bit state CPU AdamW with GPU-chunked fused FP32 update math.

    Designed for DeepSpeed ZeRO-3 CPU optimizer offload on 100B+ parameter models
    (e.g. Qwen3.8-Flash-Next 125.5B trainable params on 2x 2.0 TiB nodes):
      - Master weights remain exact FP32 (managed by DeepSpeed).
      - ``exp_avg`` is stored as blockwise signed ``int8`` + per-block FP32 scale.
      - ``exp_avg_sq`` (>= 0) is stored as blockwise unsigned ``uint8`` of
        ``sqrt(v)`` + per-block FP32 scale (gives linear precision in the AdamW
        denominator ``sqrt(v)`` across >4.5 orders of magnitude).
      - Total optimizer state memory is ~2.03 bytes/param (vs 8 bytes/param for
        FP32 AdamW — saves ~700 GiB across 16 ranks on 125.5B params).
      - On CUDA/PPU devices, ``step()`` uses a single fused Triton kernel, accepts
        native BF16 gradients (skipping CPU FP32 cast/clip), writes updated BF16
        partitions directly on GPU when attached, and overlaps H2D/compute/D2H
        across 2 reusable pinned staging buffers.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        block_size: int = 256,
        chunk_elems: int = 16_777_216,
    ):
        if block_size <= 0 or (chunk_elems % block_size) != 0:
            raise ValueError(f"chunk_elems ({chunk_elems}) must be a multiple of block_size ({block_size})")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            block_size=block_size,
            chunk_elems=chunk_elems,
        )
        super().__init__(params, defaults)
        self._pinned_buffers: dict[tuple[int, int, torch.dtype], list[dict[str, torch.Tensor]]] = {}
        self._gpu_buffers: dict[tuple[int, int, torch.dtype, int], list[dict[str, torch.Tensor]]] = {}
        self._streams: dict[int, tuple[torch.cuda.Stream, torch.cuda.Stream]] = {}

    def _get_cuda_workspace(
        self, dev: torch.device, chunk_elems: int, block_size: int, grad_dtype: torch.dtype
    ):
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        n_blocks = (chunk_elems + block_size - 1) // block_size
        pin_key = (chunk_elems, block_size, grad_dtype)
        gpu_key = (chunk_elems, block_size, grad_dtype, dev_idx)
        if dev_idx not in self._streams:
            self._streams[dev_idx] = (torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev))
        if pin_key not in self._pinned_buffers:
            use_pin = os.environ.get("KERNEL_RL_8BIT_ADAM_PINNED", "1").strip().lower() not in (
                "0",
                "false",
                "no",
            )
            bufs = []
            for _ in range(2):
                bufs.append(
                    {
                        "p": torch.empty(chunk_elems, dtype=torch.float32, pin_memory=use_pin),
                        "g": torch.empty(chunk_elems, dtype=grad_dtype, pin_memory=use_pin),
                        "mq": torch.empty(chunk_elems, dtype=torch.int8, pin_memory=use_pin),
                        "ms": torch.empty(n_blocks, dtype=torch.float32, pin_memory=use_pin),
                        "vq": torch.empty(chunk_elems, dtype=torch.uint8, pin_memory=use_pin),
                        "vs": torch.empty(n_blocks, dtype=torch.float32, pin_memory=use_pin),
                    }
                )
            self._pinned_buffers[pin_key] = bufs
        if gpu_key not in self._gpu_buffers:
            gbufs = []
            for _ in range(2):
                gbufs.append(
                    {
                        "p": torch.empty(chunk_elems, dtype=torch.float32, device=dev),
                        "g": torch.empty(chunk_elems, dtype=grad_dtype, device=dev),
                        "mq": torch.empty(chunk_elems, dtype=torch.int8, device=dev),
                        "ms": torch.empty(n_blocks, dtype=torch.float32, device=dev),
                        "vq": torch.empty(chunk_elems, dtype=torch.uint8, device=dev),
                        "vs": torch.empty(n_blocks, dtype=torch.float32, device=dev),
                    }
                )
            self._gpu_buffers[gpu_key] = gbufs
        return self._streams[dev_idx], self._pinned_buffers[pin_key], self._gpu_buffers[gpu_key]

    @staticmethod
    def _is_power_of_two(x: int) -> bool:
        return x > 0 and (x & (x - 1)) == 0

    def _step_param_cuda_triton(
        self,
        p: torch.Tensor,
        p_flat: torch.Tensor,
        g_flat: torch.Tensor,
        g_valid_len: int,
        grad_scale: float,
        fp16_target: torch.Tensor | None,
        state: dict,
        compute_dev: torch.device,
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
        bs: int,
        chunk_elems: int,
        inv_bc1: float,
        inv_sqrt_bc2: float,
    ) -> bool:
        """Fast GPU-pipelined Triton path. Returns True if GPU fp16_target was updated in place."""
        n = p_flat.numel()
        m_q_all = state["m_q"]
        m_s_all = state["m_s"]
        v_q_all = state["v_q"]
        v_s_all = state["v_s"]
        wd_scale = 1.0 - lr * wd
        write_bf16 = (
            fp16_target is not None
            and fp16_target.is_cuda
            and fp16_target.dtype == torch.bfloat16
            and fp16_target.numel() >= n
        )
        bf16_flat = fp16_target.data.view(-1) if write_bf16 else None

        if p_flat.is_cuda:
            # Already resident on GPU (e.g. unit tests or non-offloaded tensors): run directly.
            g_dev = g_flat if g_flat.is_cuda else g_flat.to(compute_dev)
            if g_valid_len < n:
                g_pad = torch.zeros(n, dtype=g_dev.dtype, device=compute_dev)
                if g_valid_len > 0:
                    g_pad[:g_valid_len].copy_(g_dev[:g_valid_len])
                g_dev = g_pad
            for start in range(0, n, chunk_elems):
                end = min(start + chunk_elems, n)
                cn = end - start
                b_start = start // bs
                b_end = (end + bs - 1) // bs
                cb = b_end - b_start
                out_slice = bf16_flat[start:end] if write_bf16 else p_flat[start:end]
                _triton_8bit_adamw_chunk_kernel[(cb,)](
                    p_flat[start:end],
                    g_dev[start:end],
                    m_q_all[start:end],
                    m_s_all[b_start:b_end],
                    v_q_all[start:end],
                    v_s_all[b_start:b_end],
                    out_slice,
                    cn,
                    lr,
                    beta1,
                    beta2,
                    eps,
                    wd_scale,
                    inv_bc1,
                    inv_sqrt_bc2,
                    grad_scale,
                    WRITE_BF16_OUT=write_bf16,
                    BLOCK_SIZE=bs,
                )
            return write_bf16

        # CPU-offloaded tensors: double-buffered pinned staging + overlapped H2D/compute/D2H.
        eff_chunk = min(chunk_elems, max(bs, ((n + bs - 1) // bs) * bs))
        (copy_stream, compute_stream), pin_bufs, gpu_bufs = self._get_cuda_workspace(
            compute_dev, eff_chunk, bs, g_flat.dtype
        )
        chunks = []
        for start in range(0, n, eff_chunk):
            end = min(start + eff_chunk, n)
            b_start = start // bs
            b_end = (end + bs - 1) // bs
            chunks.append((start, end, b_start, b_end))

        h2d_events: list[torch.cuda.Event | None] = [None, None]
        comp_events: list[torch.cuda.Event | None] = [None, None]
        d2h_events: list[torch.cuda.Event | None] = [None, None]
        pending_d2h: list[tuple[int, int, int, int] | None] = [None, None]

        def _flush_slot_to_host(slot: int) -> None:
            meta = pending_d2h[slot]
            if meta is None:
                return
            ev = d2h_events[slot]
            if ev is not None:
                ev.synchronize()
            s, e, bs0, be0 = meta
            cn0 = e - s
            cb0 = be0 - bs0
            pb = pin_bufs[slot]
            p_flat[s:e].copy_(pb["p"][:cn0])
            m_q_all[s:e].copy_(pb["mq"][:cn0])
            m_s_all[bs0:be0].copy_(pb["ms"][:cb0])
            v_q_all[s:e].copy_(pb["vq"][:cn0])
            v_s_all[bs0:be0].copy_(pb["vs"][:cb0])
            pending_d2h[slot] = None

        cur_stream = torch.cuda.current_stream(compute_dev)
        copy_stream.wait_stream(cur_stream)
        compute_stream.wait_stream(cur_stream)

        for idx, (start, end, b_start, b_end) in enumerate(chunks):
            slot = idx & 1
            _flush_slot_to_host(slot)
            cn = end - start
            cb = b_end - b_start
            pb = pin_bufs[slot]
            gb = gpu_bufs[slot]

            # Stage pageable CPU slices into pinned staging buffer
            pb["p"][:cn].copy_(p_flat[start:end])
            if start < g_valid_len:
                g_end = min(end, g_valid_len)
                g_cn = g_end - start
                pb["g"][:g_cn].copy_(g_flat[start:g_end])
                if g_cn < cn:
                    pb["g"][g_cn:cn].zero_()
            else:
                pb["g"][:cn].zero_()
            pb["mq"][:cn].copy_(m_q_all[start:end])
            pb["ms"][:cb].copy_(m_s_all[b_start:b_end])
            pb["vq"][:cn].copy_(v_q_all[start:end])
            pb["vs"][:cb].copy_(v_s_all[b_start:b_end])

            # Async H2D on copy_stream
            with torch.cuda.stream(copy_stream):
                gb["p"][:cn].copy_(pb["p"][:cn], non_blocking=True)
                gb["g"][:cn].copy_(pb["g"][:cn], non_blocking=True)
                gb["mq"][:cn].copy_(pb["mq"][:cn], non_blocking=True)
                gb["ms"][:cb].copy_(pb["ms"][:cb], non_blocking=True)
                gb["vq"][:cn].copy_(pb["vq"][:cn], non_blocking=True)
                gb["vs"][:cb].copy_(pb["vs"][:cb], non_blocking=True)
                ev_h2d = torch.cuda.Event()
                ev_h2d.record(copy_stream)
                h2d_events[slot] = ev_h2d

            # Fused Triton kernel on compute_stream
            with torch.cuda.stream(compute_stream):
                compute_stream.wait_event(h2d_events[slot])
                out_slice = bf16_flat[start:end] if write_bf16 else gb["p"][:cn]
                _triton_8bit_adamw_chunk_kernel[(cb,)](
                    gb["p"],
                    gb["g"],
                    gb["mq"],
                    gb["ms"],
                    gb["vq"],
                    gb["vs"],
                    out_slice,
                    cn,
                    lr,
                    beta1,
                    beta2,
                    eps,
                    wd_scale,
                    inv_bc1,
                    inv_sqrt_bc2,
                    grad_scale,
                    WRITE_BF16_OUT=write_bf16,
                    BLOCK_SIZE=bs,
                )
                ev_comp = torch.cuda.Event()
                ev_comp.record(compute_stream)
                comp_events[slot] = ev_comp

            # Async D2H on copy_stream
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(comp_events[slot])
                pb["p"][:cn].copy_(gb["p"][:cn], non_blocking=True)
                pb["mq"][:cn].copy_(gb["mq"][:cn], non_blocking=True)
                pb["ms"][:cb].copy_(gb["ms"][:cb], non_blocking=True)
                pb["vq"][:cn].copy_(gb["vq"][:cn], non_blocking=True)
                pb["vs"][:cb].copy_(gb["vs"][:cb], non_blocking=True)
                ev_d2h = torch.cuda.Event()
                ev_d2h.record(copy_stream)
                d2h_events[slot] = ev_d2h
                pending_d2h[slot] = (start, end, b_start, b_end)

        _flush_slot_to_host(0)
        _flush_slot_to_host(1)
        cur_stream.wait_stream(compute_stream)
        cur_stream.wait_stream(copy_stream)
        return write_bf16

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_cuda = torch.cuda.is_available()
        compute_dev = torch.device(f"cuda:{torch.cuda.current_device()}") if use_cuda else torch.device("cpu")
        use_triton_opt = (
            use_cuda
            and os.environ.get("KERNEL_RL_8BIT_ADAM_TRITON", "1").strip().lower()
            not in ("0", "false", "no")
        )

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            bs = int(group["block_size"])
            chunk_elems = int(group["chunk_elems"])

            for p in group["params"]:
                raw_grad = getattr(p, "_q4_raw_grad", None)
                grad = raw_grad if raw_grad is not None else p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Chunked8BitCPUAdamW does not support sparse gradients")

                p_flat = p.data.view(-1)
                g_flat = grad.data.view(-1)
                n = p_flat.numel()
                if n == 0:
                    continue
                g_valid_len = min(n, int(getattr(p, "_q4_grad_numel", g_flat.numel())))
                grad_scale = float(getattr(p, "_q4_grad_scale", 1.0))
                fp16_target = getattr(p, "_q4_fp16_target", None)

                n_blocks = (n + bs - 1) // bs
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m_q"] = torch.zeros(n, dtype=torch.int8, device=p.device)
                    state["m_s"] = torch.zeros(n_blocks, dtype=torch.float32, device=p.device)
                    state["v_q"] = torch.zeros(n, dtype=torch.uint8, device=p.device)
                    state["v_s"] = torch.zeros(n_blocks, dtype=torch.float32, device=p.device)

                state["step"] += 1
                step_num = state["step"]
                bc1 = 1.0 - (beta1 ** step_num)
                bc2 = 1.0 - (beta2 ** step_num)
                inv_bc1 = 1.0 / bc1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                if use_triton_opt and p_flat.dtype == torch.float32 and self._is_power_of_two(bs):
                    updated_fp16 = self._step_param_cuda_triton(
                        p,
                        p_flat,
                        g_flat,
                        g_valid_len,
                        grad_scale,
                        fp16_target,
                        state,
                        compute_dev,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        wd=wd,
                        bs=bs,
                        chunk_elems=chunk_elems,
                        inv_bc1=inv_bc1,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                    )
                    if updated_fp16:
                        p._q4_fp16_updated = True
                    continue

                m_q_all = state["m_q"]
                m_s_all = state["m_s"]
                v_q_all = state["v_q"]
                v_s_all = state["v_s"]

                for start in range(0, n, chunk_elems):
                    end = min(start + chunk_elems, n)
                    cn = end - start
                    b_start = start // bs
                    b_end = (end + bs - 1) // bs
                    cb = b_end - b_start
                    pad = cb * bs - cn

                    p_c = p_flat[start:end].to(compute_dev, dtype=torch.float32, non_blocking=False)
                    if start < g_valid_len:
                        g_end = min(end, g_valid_len)
                        g_cn = g_end - start
                        g_c = g_flat[start:g_end].to(compute_dev, dtype=torch.float32, non_blocking=False)
                        if g_cn < cn:
                            g_c = F.pad(g_c, (0, cn - g_cn))
                    else:
                        g_c = torch.zeros(cn, dtype=torch.float32, device=compute_dev)
                    if grad_scale != 1.0:
                        g_c.mul_(grad_scale)
                    mq_c = m_q_all[start:end].to(compute_dev, non_blocking=False)
                    ms_c = m_s_all[b_start:b_end].to(compute_dev, non_blocking=False)
                    vq_c = v_q_all[start:end].to(compute_dev, non_blocking=False)
                    vs_c = v_s_all[b_start:b_end].to(compute_dev, non_blocking=False)

                    if pad > 0:
                        mq_pad = F.pad(mq_c, (0, pad))
                        vq_pad = F.pad(vq_c, (0, pad))
                    else:
                        mq_pad = mq_c
                        vq_pad = vq_c

                    # Dequantize m (int8) and v (uint8 of sqrt(v))
                    m_c = (mq_pad.view(cb, bs).float() * (ms_c.unsqueeze(1) * (1.0 / 127.0))).view(-1)[:cn]
                    sqrt_v = (vq_pad.view(cb, bs).float() * (vs_c.unsqueeze(1) * (1.0 / 255.0))).view(-1)[:cn]
                    v_c = sqrt_v * sqrt_v
                    del mq_pad, vq_pad, sqrt_v

                    # Exact FP32 decoupled AdamW update
                    if wd != 0.0:
                        p_c.mul_(1.0 - lr * wd)
                    m_c.mul_(beta1).add_(g_c, alpha=1.0 - beta1)
                    v_c.mul_(beta2).addcmul_(g_c, g_c, value=1.0 - beta2)

                    denom = v_c.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                    p_c.addcdiv_(m_c, denom, value=-lr * inv_bc1)
                    del g_c, denom

                    # Re-quantize m (blockwise int8) and sqrt(v) (blockwise uint8)
                    m_pad = F.pad(m_c, (0, pad)) if pad > 0 else m_c
                    m_2d = m_pad.view(cb, bs)
                    new_ms = m_2d.abs().amax(dim=1)
                    inv_ms = torch.where(new_ms > 0.0, 127.0 / new_ms.clamp_min(1e-30), torch.zeros_like(new_ms))
                    new_mq = (m_2d * inv_ms.unsqueeze(1)).round().clamp_(-127.0, 127.0).to(torch.int8).view(-1)[:cn]
                    del m_pad, m_2d, m_c, inv_ms

                    sv_c = v_c.clamp_min_(0.0).sqrt_()
                    sv_pad = F.pad(sv_c, (0, pad)) if pad > 0 else sv_c
                    sv_2d = sv_pad.view(cb, bs)
                    new_vs = sv_2d.amax(dim=1)
                    inv_vs = torch.where(new_vs > 0.0, 255.0 / new_vs.clamp_min(1e-30), torch.zeros_like(new_vs))
                    new_vq = (sv_2d * inv_vs.unsqueeze(1)).round().clamp_(0.0, 255.0).to(torch.uint8).view(-1)[:cn]
                    del sv_pad, sv_2d, sv_c, v_c, inv_vs

                    p_flat[start:end].copy_(p_c.to(p.device, dtype=p_flat.dtype))
                    m_q_all[start:end].copy_(new_mq.to(p.device))
                    m_s_all[b_start:b_end].copy_(new_ms.to(p.device))
                    v_q_all[start:end].copy_(new_vq.to(p.device))
                    v_s_all[b_start:b_end].copy_(new_vs.to(p.device))
                    del p_c, mq_c, ms_c, vq_c, vs_c, new_mq, new_ms, new_vq, new_vs

        return loss


@contextlib.contextmanager
def lazy_zero3_cpu_grad_buffers(enabled: bool):
    """Skip DeepSpeed ZeRO-3's eager 467 GiB FP32 CPU ``subgroup_gradient_buffer`` init.

    DeepSpeed ``DeepSpeedZeroOptimizer_Stage3.initialize_optimizer_states()``
    allocates a permanent FP32 CPU gradient buffer for every subgroup (~467 GiB
    across 16 ranks on 125.5B params) in addition to ``grad_partitions_flat_buffer``
    (~234 GiB in bf16). Paired with :func:`install_lazy_zero3_cpu_grad_hooks`,
    only one subgroup's FP32 grad (~3.6 GiB/rank) is materialized at a time
    during ``step()``, saving ~467 GiB of host RAM and ~7 min of init time.
    """
    if not enabled:
        yield
        return

    from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3

    orig_init_opt = DeepSpeedZeroOptimizer_Stage3.initialize_optimizer_states

    def _lazy_init_optimizer_states(self):
        if self.offload_optimizer and not self.swap_optimizer:
            for i in range(len(self.fp16_groups)):
                self.fp32_partitioned_groups_flat[i].grad = None
            return
        return orig_init_opt(self)

    DeepSpeedZeroOptimizer_Stage3.initialize_optimizer_states = _lazy_init_optimizer_states
    try:
        yield
    finally:
        DeepSpeedZeroOptimizer_Stage3.initialize_optimizer_states = orig_init_opt


def install_lazy_zero3_cpu_grad_hooks(z3_optimizer) -> None:
    """Install lazy per-subgroup FP32 grad materialization on ``DeepSpeedZeroOptimizer_Stage3``."""
    from deepspeed.accelerator import get_accelerator

    if not getattr(z3_optimizer, "offload_optimizer", False) or getattr(z3_optimizer, "swap_optimizer", False):
        return

    sub_offsets: list[tuple[int, int]] = []
    cur = 0
    for grp in z3_optimizer.fp16_groups:
        n = sum(p.partition_numel() for p in grp)
        sub_offsets.append((cur, n))
        cur += n
    z3_optimizer._q4_sub_offsets = sub_offsets

    param_id_to_grad_attr = "_DeepSpeedZeroOptimizer_Stage3__param_id_to_grad_partition"

    def _lazy_partition_grads(self, params_to_release, grad_partitions):
        id_to_buf = getattr(self, param_id_to_grad_attr)
        buffers = []
        dp_rank = dist.get_rank(self.dp_process_group)
        for param, grad_partition in zip(params_to_release, grad_partitions):
            contains_real_data = param.partition_numel() * dp_rank < param.ds_numel
            if not contains_real_data:
                param.grad = None
                continue

            grad_buffer = id_to_buf[param.ds_id].narrow(0, 0, grad_partition.numel())
            buffers.append(grad_buffer)
            if self.micro_step_id == 0:
                grad_buffer.copy_(grad_partition, non_blocking=True)
                norm_src = grad_partition
            elif get_accelerator().on_accelerator(grad_buffer):
                grad_buffer.add_(grad_partition.to(self.gradient_accumulation_dtype).view(grad_buffer.shape))
                norm_src = grad_buffer
            else:
                cuda_grad_buffer = grad_buffer.to(grad_partition.device, non_blocking=True)
                cuda_grad_buffer.add_(grad_partition.to(self.gradient_accumulation_dtype).view(cuda_grad_buffer.shape))
                grad_buffer.copy_(cuda_grad_buffer, non_blocking=True)
                norm_src = cuda_grad_buffer

            if self.offload_optimizer and self.is_gradient_accumulation_boundary:
                self.norm_for_param_grads[self.get_param_id(param)] = self._constant_buffered_norm2(norm_src)

            if not get_accelerator().is_synchronized_device():
                param.grad.record_stream(get_accelerator().current_stream())
            param.grad = None

        return buffers

    orig_prepare = z3_optimizer._prepare_sub_group
    orig_release = z3_optimizer._release_sub_group
    orig_unscale = z3_optimizer.unscale_and_clip_grads
    orig_reassign = z3_optimizer._reassign_or_swap_out_partitioned_parameters
    use_zero_copy_bf16 = isinstance(getattr(z3_optimizer, "optimizer", None), Chunked8BitCPUAdamW)

    def _lazy_prepare_sub_group(self, sub_group_id, timer_names):
        if self.offload_optimizer and not self._swappable_optimizer_subgroup(sub_group_id):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sub_offset, sub_numel = self._q4_sub_offsets[sub_group_id]
            g_slice = self.grad_partitions_flat_buffer.narrow(0, sub_offset, sub_numel)
            fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
            if use_zero_copy_bf16:
                # Avoid allocating/converting a full FP32 CPU grad buffer (~256 GiB/node);
                # Chunked8BitCPUAdamW streams native BF16 grads to GPU, applies grad_scale in
                # the fused Triton kernel, and writes updated BF16 weights directly on GPU.
                fp32_param._q4_raw_grad = g_slice
                fp32_param._q4_grad_numel = sub_numel
                fp32_param._q4_grad_scale = 1.0
                fp32_param._q4_fp16_target = self.fp16_partitioned_groups_flat[sub_group_id]
                fp32_param._q4_fp16_updated = False
                fp32_param.grad = None
                return
            target_numel = fp32_param.numel()
            if target_numel == sub_numel:
                g_fp32 = g_slice.to(dtype=torch.float32)
            else:
                g_fp32 = torch.zeros(target_numel, dtype=torch.float32, device=g_slice.device)
                g_fp32[:sub_numel].copy_(g_slice)
            fp32_param.grad = g_fp32
            return
        return orig_prepare(sub_group_id, timer_names)

    def _lazy_unscale_and_clip_grads(self, sub_group_id, total_norm):
        fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
        if getattr(fp32_param, "_q4_raw_grad", None) is not None:
            combined_scale = float(self.loss_scale)
            if self.clip_grad > 0.0:
                clip = ((float(total_norm) / combined_scale) + 1e-6) / float(self.clip_grad)
                if clip > 1.0:
                    combined_scale = clip * combined_scale
            fp32_param._q4_grad_scale = 1.0 / combined_scale
            return
        return orig_unscale(sub_group_id, total_norm)

    def _lazy_reassign_or_swap_out(self, sub_group_id):
        fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
        if (
            getattr(fp32_param, "_q4_fp16_updated", False)
            and self.fp16_partitioned_groups_flat[sub_group_id] is not None
        ):
            self._unflatten_partitioned_parameters(sub_group_id)
            return
        return orig_reassign(sub_group_id)

    def _lazy_release_sub_group(self, sub_group_id, timer_names):
        if self.offload_optimizer and not self._swappable_optimizer_subgroup(sub_group_id):
            fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
            fp32_param.grad = None
            for attr in ("_q4_raw_grad", "_q4_grad_numel", "_q4_grad_scale", "_q4_fp16_target", "_q4_fp16_updated"):
                if hasattr(fp32_param, attr):
                    delattr(fp32_param, attr)
            sub_offset, sub_numel = self._q4_sub_offsets[sub_group_id]
            self.grad_partitions_flat_buffer.narrow(0, sub_offset, sub_numel).zero_()
            return
        return orig_release(sub_group_id, timer_names)

    z3_optimizer.partition_grads = types.MethodType(_lazy_partition_grads, z3_optimizer)
    z3_optimizer._prepare_sub_group = types.MethodType(_lazy_prepare_sub_group, z3_optimizer)
    z3_optimizer.unscale_and_clip_grads = types.MethodType(_lazy_unscale_and_clip_grads, z3_optimizer)
    z3_optimizer._reassign_or_swap_out_partitioned_parameters = types.MethodType(
        _lazy_reassign_or_swap_out, z3_optimizer
    )
    z3_optimizer._release_sub_group = types.MethodType(_lazy_release_sub_group, z3_optimizer)
    logger.info(
        "[qwen4_exp] installed lazy ZeRO-3 CPU grad buffers (%d subgroups, grad_accum_dtype=%s, zero_copy_bf16=%s)",
        len(sub_offsets),
        z3_optimizer.gradient_accumulation_dtype,
        use_zero_copy_bf16,
    )
