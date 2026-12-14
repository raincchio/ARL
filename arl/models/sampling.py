"""vLLM-backed sampling, replacing ``tinker.SamplingClient``.

``SamplingEngine`` wraps a single vLLM ``AsyncLLMEngine`` (base model loaded once).
``SamplingClient`` samples from it and implements
``sample_async(prompt, num_samples, sampling_params)`` returning sequences with
per-token logprobs and a stop reason -- exactly what ``LocalTokenCompleter``
consumes.

Concurrent ``generate`` coroutines are batched by the engine, so many rollouts
sample in parallel with no external lock. For on-policy full-parameter training,
the policy weights are hot-reloaded **in place** each step via ``reload_weights``
(vLLM's official RLHF weight-update path) -- the engine, its KV cache and CUDA
graphs stay alive; only the model tensors are overwritten. The one thing that does
NOT survive a weight update is the prefix cache: it must be dropped explicitly
afterwards, see ``SamplingEngine.reset_prefix_cache``.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os

import numpy as np
import torch

from arl.models import router_replay
from arl.models import types as tinker

logger = logging.getLogger(__name__)

_FINISH_TO_STOP_REASON = {"stop": "stop", "length": "length", "abort": "stop"}
_routing_warned = [0]


def _routing_of(comp, n_input: int):
    """vLLM 回传的路由 -> 训练要的 [n_input, layers, top_k] (uint8; 专家数 > 256 时 int16)。

    ``n_input`` = prompt + output - 1 = 训练 datum 的 input 长度 (最后一个 token 只当
    target, 不进前向; vLLM 也正好少它一个)。多出来的截掉, 不够 (或没开回传) 给 None ——
    训练端对 None 退回自己的路由, 不会错位。
    """
    re_ = getattr(comp, "routed_experts", None)
    if re_ is None:
        return None
    re_ = np.asarray(re_)
    if re_.ndim != 3 or re_.shape[0] < n_input:
        if _routing_warned[0] < 8:
            _routing_warned[0] += 1
            logger.warning(f"[sampler] routed_experts shape {re_.shape} does not cover {n_input} input tokens; "
                           "this sample falls back to the trainer's own routing")
        return None
    re_ = re_[:n_input]
    if re_.dtype == np.uint8:
        return np.ascontiguousarray(re_)
    target_dtype = np.uint8 if re_.max(initial=0) < 256 else np.int16
    return np.ascontiguousarray(re_, dtype=target_dtype)


async def _routing_of_async(comp, n_input: int):
    """Run large routed_experts conversion off the asyncio event loop."""
    if getattr(comp, "routed_experts", None) is None:
        return None
    return await asyncio.to_thread(_routing_of, comp, n_input)


def _init_weight_update_group_worker(worker, host: str, port: int, world_size: int) -> bool:
    """Run INSIDE the vLLM EngineCore worker (via collective_rpc).

    Joins a ``StatelessProcessGroup`` of ``world_size = 1 + tp_size`` members:
    the trainer process is rank 0, TP worker ``i`` is rank ``1 + i`` (each
    worker computes its own group rank from its TP rank -- collective_rpc runs
    this on EVERY worker). Used for the DISAGGREGATED weight sync: the trainer
    and workers live on DIFFERENT GPUs, so CUDA IPC can't alias memory across
    them -- instead the trainer NCCL-broadcasts each full param into this group;
    every worker receives it and ``load_weights`` TP-slices it locally.
    The communicator is stashed on the worker so per-step updates reuse it.
    """
    import torch
    from vllm.distributed.utils import StatelessProcessGroup
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    rank = worker.rank + 1  # trainer holds group rank 0
    pg = StatelessProcessGroup.create(host=host, port=port, rank=rank, world_size=world_size)
    worker._kr_weight_comm = PyNcclCommunicator(pg, device=torch.cuda.current_device())
    return True


def _nccl_update_weights_worker(worker, metadata: list) -> int:
    """Run INSIDE the vLLM EngineCore worker (via collective_rpc).

    ``metadata`` is a list of ``(name, dtype_str, shape)`` describing the params
    the trainer is about to broadcast, in order. For each, allocate a receive
    buffer on the worker's GPU, receive it over the weight-update NCCL group
    (trainer is src=0), then copy into the live model via ``load_weights`` (which
    applies the HF->vLLM name/qkv-fusion mapping). Streaming in trainer-sized
    groups keeps peak GPU bounded.
    """
    import torch

    comm = worker._kr_weight_comm
    model = worker.model_runner.model
    # 多模态包装模型 (语言塔挂在 self.language_model 下, 如 Qwen3.6 的
    # *ForConditionalGeneration): 训练侧发来的是 HF 文本类的名字 (model.layers... /
    # lm_head.*), 而包装类的 hf_to_vllm_mapper 只认 **checkpoint 格式**
    # (model.language_model.* / lm_head.* / model.visual.*) —— model.layers... 谁也
    # 不认, AutoWeightsLoader 直接报 unexpected。这里把文本名折回 checkpoint 格式
    # (lm_head.* 两边同名, 不动); 纯文本模型 (QwQ 等, 无 language_model 属性) 不改名。
    remap_mm = hasattr(model, "language_model")
    stream = torch.cuda.current_stream()
    weights = []
    for name, dtype_str, shape in metadata:
        buf = torch.empty(tuple(shape), dtype=getattr(torch, dtype_str), device=torch.cuda.current_device())
        comm.broadcast(buf, src=0, stream=stream)
        if remap_mm and name.startswith("model."):
            name = "model.language_model." + name[len("model."):]
        weights.append((name, buf))
    stream.synchronize()
    model.load_weights(weights)
    torch.cuda.synchronize()
    return len(weights)


def _read_model_config(model_name: str) -> dict:
    """读 HF 目录里的 config.json (读不到就返回 {}, 让 vLLM 自己去处理)。"""
    import json

    path = os.path.join(model_name.split(":")[0], "config.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            cfg = json.load(f)
        return cfg if isinstance(cfg, dict) else {}
    except Exception as e:  # noqa: BLE001 -- 读配置失败不该拦住起引擎
        logger.warning(f"[sampler] cannot read {path} ({e}), skipping the model-specific engine argument tuning")
        return {}


def _checkpoint_has_mtp_weights(model_name: str) -> bool:
    """Return True if a local safetensors index contains ``mtp.*`` keys (or cannot be inspected)."""
    import json

    idx_path = os.path.join(model_name.split(":")[0], "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        return True
    try:
        with open(idx_path) as f:
            wm = json.load(f).get("weight_map", {})
        return any(k.startswith("mtp.") or ".mtp." in k for k in wm)
    except Exception:  # noqa: BLE001
        return True


def _needs_trust_remote_code(model_name: str, cfg: dict) -> bool:
    """Return True if a local checkpoint declares custom ``auto_map`` code (e.g. Qwen4Tokenizer)."""
    import json

    if os.environ.get("HF_TRUST_REMOTE_CODE", "").strip().lower() in ("1", "true", "yes"):
        return True
    if isinstance(cfg.get("auto_map"), dict) and cfg["auto_map"]:
        return True
    tok_cfg_path = os.path.join(model_name.split(":")[0], "tokenizer_config.json")
    if os.path.isfile(tok_cfg_path):
        try:
            with open(tok_cfg_path) as f:
                tcfg = json.load(f)
            if isinstance(tcfg, dict) and isinstance(tcfg.get("auto_map"), dict) and tcfg["auto_map"]:
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _extra_engine_args(model_name: str, tensor_parallel_size: int = 1) -> dict:
    """按模型 config.json 决定额外的 vLLM 引擎参数，可用环境变量覆盖。

    5120 维 Qwen 默认启用固定归约内核，KERNEL_RL_FIXED_RMSNORM=0 可关闭；
    通过 worker_cls 在每个 TP worker 加载模型前安装，配置进入编译缓存哈希。

    ── ① 多模态模型: 屏蔽视觉/音频塔 (``language_model_only=True``) ──────────────
    Qwen3.6-27B 这类 ``*ForConditionalGeneration`` 的权重里带一个 vision tower, 而
    KernelBench 的输入全是纯文本, 一张图都不会喂进去。不关它的代价:
      * vision tower 的权重照样加载, 白占显存;
      * vLLM 起引擎时按**最大尺寸的假图**做多模态 profiling —— 这个模型的
        preprocessor_config 写着 longest_edge=16777216 (16M 像素), profiling 出来的
        activation 峰值会把 KV cache 挤掉一大块。
    vLLM 0.19 的 ``language_model_only`` = 把所有模态的 limit 设成 0, 视觉塔的子模块
    直接被换成 StageMissingLayer (根本不 init、不加载权重), 日志里会打
    "running in text-only mode"。老版本 vLLM 没这个字段, 退回等价的
    ``limit_mm_per_prompt={"image": 0, "video": 0}``。
    这一项只在**纯文本**任务下才对: 哪天真要喂图, 设 KERNEL_RL_LANGUAGE_MODEL_ONLY=0。

    ── ② 混合线性注意力模型: CUDA graph 退到 PIECEWISE ─────────────────────────
    Qwen3.6 是 linear_attention (GDN) + full_attention 4:1 的混合结构。vLLM 默认
    ``cudagraph_mode=FULL_AND_PIECEWISE``, 而这台机器 (PPU-ZW810E) 上 **FULL 图会静默
    产出垃圾**: 2026-08-13 实测 TP=8, 同一条 prompt 采 256 token, 输出全是 token 0
    ("!!!!!..."), 不报任何错。同一份权重换成 PIECEWISE 或 eager 就正常, 且三者里
    PIECEWISE 最快 (256 token: PIECEWISE 11.5s / eager 24.3s, 2.1x):
        FULL_AND_PIECEWISE (默认)  -> 全 "!"      ← 假成绩, 而且不会报错
        PIECEWISE                  -> 正常, 11.5s
        eager                      -> 正常, 24.3s
    所以对带 linear_attention 的模型自动降到 PIECEWISE。KERNEL_RL_CUDAGRAPH_MODE 可
    强制指定 (FULL_AND_PIECEWISE / PIECEWISE / NONE), 换 vLLM/驱动后想复测就用它。
    非混合模型 (QwQ-32B 等) 一律不动, 保持原来的 FULL_AND_PIECEWISE。
    """
    import dataclasses

    from vllm import AsyncEngineArgs

    cfg = _read_model_config(model_name)
    text_cfg = cfg.get("text_config") or {}
    fields = {f.name for f in dataclasses.fields(AsyncEngineArgs)}
    extra: dict = {}

    # ── ① 多模态 -> 纯文本 ──────────────────────────────────────────────────
    is_mm = any(k in cfg for k in ("vision_config", "audio_config", "image_token_id"))
    raw = os.environ.get("KERNEL_RL_LANGUAGE_MODEL_ONLY", "").strip().lower()
    if raw in ("1", "true", "yes"):
        lang_only = True
    elif raw in ("0", "false", "no"):
        lang_only = False
    else:
        if raw:
            logger.warning(
                f"[sampler] KERNEL_RL_LANGUAGE_MODEL_ONLY={raw!r} could not be parsed (expected 1/0), falling back to auto-detection"
            )
        lang_only = is_mm
    if lang_only:
        if "language_model_only" in fields:
            extra["language_model_only"] = True
        else:  # 老 vLLM: 等价写法
            extra["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        logger.info(f"[sampler] {model_name} is multimodal; loading the language tower only (text-only mode)")

    # ── ② 混合线性注意力 -> PIECEWISE (vLLM 0.35+ Qwen4Exp 除外) ─────────────
    from arl.models import qwen4_exp_train
    layer_types = cfg.get("layer_types") or text_cfg.get("layer_types") or []
    is_hybrid = any("linear_attention" in str(t) or "mamba" in str(t) for t in layer_types)
    is_vllm_035 = "engram_config" in fields
    is_qwen4_exp = qwen4_exp_train.is_qwen4_exp_config(cfg)
    breakable_disabled = (
        os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH", "").strip().lower() in ("0", "false", "no")
    )
    mode = os.environ.get("KERNEL_RL_CUDAGRAPH_MODE", "").strip().upper()
    if not mode and is_hybrid:
        if is_vllm_035 and is_qwen4_exp and not breakable_disabled:
            # vLLM 0.35+ auto-enables breakable CUDA graphs for Qwen4Exp/Qwen4Moe;
            # verified on full 40L /models/Qwen4-35B-A3B (TP=4): 32/32 greedy match at
            # 16K/32K, coherent real text, and 4.3x faster decode vs PIECEWISE.
            mode = "FULL_AND_PIECEWISE"
            logger.info(
                f"[sampler] {model_name} is Qwen4Exp/Qwen4Moe on vLLM 0.35+; using "
                f"cudagraph_mode=FULL_AND_PIECEWISE (breakable CUDA graph)"
            )
        else:
            mode = "PIECEWISE"
            logger.info(
                f"[sampler] {model_name} is a hybrid linear-attention model; lowering cudagraph_mode to PIECEWISE "
                f"(a FULL graph silently emits all-zero tokens on older vLLM; see the notes in _extra_engine_args)"
            )
    if mode:
        extra["compilation_config"] = {"cudagraph_mode": mode}

    # ── ②b HyperConnection + PLE Sequence Parallel (vLLM 0.35+ Qwen4Exp TP>1) ──
    # PPU-ZW810E 40L Qwen4-35B-A3B TP=4: +24.8% prefill throughput, +0.21 GiB KV,
    # and slightly faster CONC>=48 decode; set KERNEL_RL_ENABLE_HC_SP=0 to disable.
    if "enable_hc_sp" in fields and is_vllm_035 and is_qwen4_exp and tensor_parallel_size > 1:
        raw_hc_sp = os.environ.get("KERNEL_RL_ENABLE_HC_SP", "1").strip().lower()
        if raw_hc_sp not in ("0", "false", "no"):
            extra["enable_hc_sp"] = True
            logger.info(
                f"[sampler] {model_name} (TP={tensor_parallel_size}) on vLLM 0.35+: "
                "enabling enable_hc_sp=True (HyperConnection + PLE sequence parallel)"
            )

    # ── ②c PPU-ZW810E BF16 MoE backend default -> acext ──────────────────────
    # Avoids 21s PPUDeepGemm warmup and guarantees hitting acext BF16 LUTs.
    # Note: legacy scripts may export VLLM_PPU_MOE_BACKEND=acext while vllm-sail
    # reads VLLM_SAIL_MOE_BACKEND; inherit the legacy value instead of skipping.
    if is_qwen4_exp and "ppu" in os.environ.get("VLLM_PLUGINS", "").lower():
        if not os.environ.get("VLLM_SAIL_MOE_BACKEND"):
            fallback = os.environ.get("VLLM_PPU_MOE_BACKEND", "").strip() or "acext"
            os.environ["VLLM_SAIL_MOE_BACKEND"] = fallback
            logger.info(
                f"[sampler] defaulting VLLM_SAIL_MOE_BACKEND={fallback} on PPU for BF16 MoE LUTs"
            )
        if not os.environ.get("VLLM_SAIL_DENSE_BF16_DEEPGEMM"):
            os.environ["VLLM_SAIL_DENSE_BF16_DEEPGEMM"] = "0"

    hf_overrides = qwen4_exp_train.vllm_hf_overrides(cfg)
    if hf_overrides:
        extra["hf_overrides"] = hf_overrides
        logger.info(
            f"[sampler] {model_name} uses qwen4_moe; passing hf_overrides to map onto Qwen4Exp in vLLM"
        )
    if _needs_trust_remote_code(model_name, cfg):
        extra["trust_remote_code"] = True
        logger.info(f"[sampler] {model_name} declares custom auto_map; enabling trust_remote_code=True")

    # ── ③ PLE/Engram CPU offload (vLLM 0.35+: engram_config replaces VLLM_PLE_CPU_OFFLOAD) ──
    if "engram_config" in fields:
        import json

        raw_engram = os.environ.get("KERNEL_RL_ENGRAM_CONFIG", "").strip()
        if raw_engram:
            parsed_engram = json.loads(raw_engram)
            if not isinstance(parsed_engram, dict):
                raise ValueError("KERNEL_RL_ENGRAM_CONFIG must decode to a JSON object")
            extra["engram_config"] = parsed_engram
            logger.info(f"[sampler] engram_config={parsed_engram} (from KERNEL_RL_ENGRAM_CONFIG)")
        else:
            has_engram_layers = bool(
                text_cfg.get("ple_layer_ids")
                or cfg.get("ple_layer_ids")
                or text_cfg.get("engram_layer_ids")
                or cfg.get("engram_layer_ids")
            )
            if has_engram_layers:
                raw_ple = os.environ.get("VLLM_PLE_CPU_OFFLOAD", "1").strip().lower()
                cpu_offload = raw_ple not in ("0", "false", "no")
                extra["engram_config"] = {"cpu_offload": cpu_offload}
                logger.info(f"[sampler] engram_config={{'cpu_offload': {cpu_offload}}} (PLE/Engram model)")

    # ── ④ 可选原生 MTP / Speculative decoding ────────────────────────────────
    if "speculative_config" in fields:
        import json

        raw_spec = os.environ.get("KERNEL_RL_SPECULATIVE_CONFIG", "").strip()
        raw_mtp = os.environ.get("KERNEL_RL_MTP_TOKENS", "").strip()
        if raw_spec:
            parsed_spec = json.loads(raw_spec)
            if not isinstance(parsed_spec, dict):
                raise ValueError("KERNEL_RL_SPECULATIVE_CONFIG must decode to a JSON object")
            extra["speculative_config"] = parsed_spec
            logger.info(f"[sampler] speculative_config={parsed_spec} (from KERNEL_RL_SPECULATIVE_CONFIG)")
        elif raw_mtp:
            mtp_tokens = int(raw_mtp)
            if mtp_tokens < 0:
                raise ValueError(f"KERNEL_RL_MTP_TOKENS must be >= 0, got {mtp_tokens}")
            if mtp_tokens > 0 and qwen4_exp_train.is_qwen4_exp_config(cfg):
                mtp_layers = int(
                    text_cfg.get("mtp_num_hidden_layers")
                    or cfg.get("mtp_num_hidden_layers")
                    or text_cfg.get("num_nextn_predict_layers")
                    or cfg.get("num_nextn_predict_layers")
                    or 0
                )
                if mtp_layers > 0 and _checkpoint_has_mtp_weights(model_name):
                    extra["speculative_config"] = {
                        "method": "qwen4_exp_mtp",
                        "num_speculative_tokens": mtp_tokens,
                    }
                    logger.info(
                        f"[sampler] enabling native Qwen4 MTP: speculative_config={extra['speculative_config']}"
                    )
                elif mtp_layers > 0:
                    logger.warning(
                        f"[sampler] KERNEL_RL_MTP_TOKENS={mtp_tokens} ignored: {model_name} checkpoint has no mtp.* weights "
                        "(save with KERNEL_RL_PRESERVE_MTP=1 to keep frozen MTP weights)"
                    )
                else:
                    logger.warning(
                        f"[sampler] KERNEL_RL_MTP_TOKENS={mtp_tokens} ignored: {model_name} config has no mtp_num_hidden_layers"
                    )

    from arl.models.fixed_rmsnorm import engine_args as fixed_rmsnorm_engine_args
    extra.update(fixed_rmsnorm_engine_args(cfg))
    return extra


class SamplingEngine:
    """Owns the vLLM AsyncLLMEngine. Created once; weights reloaded in place per sync."""

    def __init__(
        self,
        model_name: str,
        dtype: torch.dtype = torch.bfloat16,
        gpu_memory_utilization: float = 0.3,
        max_model_len: int | None = None,
        # False = 开 CUDA graph (默认, 与 training_client._sampler_enforce_eager 一致;
        # 热更新的原地性已实测验证, 见那边的 docstring)。
        enforce_eager: bool = False,
        tensor_parallel_size: int = 1,
        # 训练/采样共卡 (arl/colocate): 用 vLLM 的 cumem 分配器, KV 才能单独 unmap。
        enable_sleep_mode: bool = False,
        prefill_tokens: int = 0,
        prefill_batch_tokens: int = 0,
        enable_prefix_caching: bool | None = None,
        mamba_cache_mode: str = 'none',
    ):
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        # Allow pickle fallback in collective_rpc so we can ship the NCCL
        # group-init callable to the worker. Trusted local RLHF payload -- no
        # untrusted input crosses this boundary.
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

        dtype_str = {torch.bfloat16: "bfloat16", torch.float16: "float16"}.get(dtype, "auto")
        logger.info(f"[sampler] loading vLLM AsyncLLMEngine for {model_name}")
        # 采样端回传的 logprob 口径。默认 raw_logprobs = 全词表、不除温度 (老行为);
        # processed_logprobs = 除温度、top_k/top_p 截断并重新归一之后的 log p —— 采样分布
        # 回放 (ppo_loop 的 sampling_replay) 要的 old logprobs, 由 ppo_loop 经这个环境变量
        # 打开。只改回传的数, 不改怎么采样。
        lp_mode = os.environ.get("KERNEL_RL_SAMPLER_LOGPROBS_MODE", "").strip()
        extra_lp = {"logprobs_mode": lp_mode} if lp_mode else {}
        if lp_mode:
            logger.info(f"[sampler] logprobs_mode={lp_mode}")
        # 路由回放 (ppo_loop 的 router_replay, 见 arl/models/router_replay.py): 让 vLLM 回传
        # 每个 token 在每层选的专家。只改回传的东西, 不改怎么采样。
        if router_replay.enabled():
            # vLLM 0.19 需要 [ARM patch] 修补 hybrid 模型路由 buffer 大小;
            # vLLM 0.27 内置 RoutedExpertsManager (num_blocks * block_size) + Model Runner V2;
            # vLLM 0.35+ 重构为 AuxOutputConfig + AuxOutputWorkerConnector。
            import inspect

            has_legacy_arm_patch = False
            try:
                from vllm.v1.core.sched import scheduler as _vsched
                from vllm.v1.worker import gpu_model_runner as _vgmr

                has_legacy_arm_patch = (
                    "[ARM patch]" in inspect.getsource(_vsched.Scheduler.__init__)
                    and "[ARM patch]" in inspect.getsource(
                        _vgmr.GPUModelRunner.init_routed_experts_capturer)
                )
            except Exception:
                has_legacy_arm_patch = False

            has_builtin_manager = False
            try:
                from vllm.model_executor.layers.fused_moe import routed_experts_capturer as _vrec
                from vllm.v1.worker.gpu import model_runner as _vgmr_v2

                mgr_src = inspect.getsource(_vrec.RoutedExpertsManager.__init__)
                has_builtin_manager = (
                    "kv_cache_config.num_blocks * self.block_size" in mgr_src
                    and hasattr(_vgmr_v2.GPUModelRunner, "init_routed_experts_capturer")
                )
            except Exception:
                has_builtin_manager = False

            has_aux_output_connector = False
            try:
                from vllm.config.aux_output import AuxOutputConfig as _AuxOutputConfig
                from vllm.distributed.aux_output_connector import worker as _aux_worker

                has_aux_output_connector = (
                    hasattr(_AuxOutputConfig, "enable_return_routed_experts")
                    and hasattr(_aux_worker, "get_aux_output_connector")
                )
            except Exception:
                has_aux_output_connector = False

            if not (has_legacy_arm_patch or has_builtin_manager or has_aux_output_connector):
                raise RuntimeError(
                    "router_replay needs either the legacy [ARM patch] (vLLM 0.19), "
                    "vLLM 0.27 RoutedExpertsManager + Model Runner V2, or "
                    "vLLM 0.35+ AuxOutputConfig + AuxOutputWorkerConnector; "
                    "unpatched vLLM crashes on hybrid models")
            extra_lp["enable_return_routed_experts"] = True
            logger.info("[sampler] enable_return_routed_experts=True (router replay)")
        extra_args = _extra_engine_args(model_name, tensor_parallel_size=tensor_parallel_size)
        model_cfg = _read_model_config(model_name)
        from arl.models import qwen4_exp_train
        if "engram_config" in {f.name for f in __import__("dataclasses").fields(AsyncEngineArgs)} and qwen4_exp_train.is_qwen4_exp_config(model_cfg):
            from arl.models import qwen4_qsa_prefill
            if qwen4_qsa_prefill.ensure_worker_hook():
                logger.info("[sampler] enabled Qwen4Exp QSA prefill fast-path hook for vLLM 0.35+ workers")
        from arl.models.prefill import engine_args as prefill_engine_args
        extra_args.update(prefill_engine_args(prefill_tokens,prefill_batch_tokens,extra_args.get("additional_config")))
        from arl.models.prefix_cache import engine_args as prefix_cache_engine_args
        extra_args.update(prefix_cache_engine_args(enable_prefix_caching,mamba_cache_mode,model_cfg))
        args = AsyncEngineArgs(
            model=model_name,
            dtype=dtype_str,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            enable_sleep_mode=enable_sleep_mode,
            disable_log_stats=False,
            # 按模型 config.json 追加的参数 (多模态 -> 只留语言塔; 混合线性注意力 ->
            # cudagraph_mode=PIECEWISE)。非这两类模型时是空 dict, 行为不变。
            **extra_args,
            **extra_lp,
        )
        self._require_prefix_cache_reset = enable_prefix_caching is True
        self.engine = AsyncLLMEngine.from_engine_args(args)
        self._req_counter = 0
        # 在飞请求数 (generate 进/出各记一次), MultiSamplingEngine 按它挑最闲的引擎。
        self.n_inflight = 0

    @property
    def engines(self) -> list["SamplingEngine"]:
        """按副本枚举 (单引擎 = 它自己)。权重同步按副本各建一组 NCCL, 见
        ``training_client._ensure_weight_comm``。"""
        return [self]

    def _next_request_id(self) -> str:
        # asyncio is single-threaded, so a plain counter is race-free and gives a
        # unique, deterministic request id per sample.
        self._req_counter += 1
        return f"kr-{self._req_counter}"

    async def reload_weights(self, weights_path: str) -> None:
        """Overwrite the engine's model weights in place from an HF checkpoint dir.

        vLLM's worker loads the checkpoint at ``weights_path`` through its normal
        model loader (handling the HF->vLLM name/qkv-fusion mapping) and copies the
        tensors into the running model. The KV cache and CUDA graphs are preserved.

        Note: vLLM's layerwise reload prints benign per-layer "Failed to load
        weights" warnings (its ``load_numel`` counter under-reports). The weights
        ARE applied -- verified empirically by reloading a zeroed checkpoint and
        observing the sampler output change accordingly.
        """
        result = self.engine.collective_rpc(
            "reload_weights",
            kwargs={"weights_path": weights_path, "is_checkpoint_format": True},
        )
        if inspect.isawaitable(result):
            await result
        logger.info(f"[sampler] reloaded policy weights from {weights_path}")

    async def reset_prefix_cache(self) -> None:
        """丢掉所有已缓存的前缀 block。**每次权重更新之后都必须调一次**。

        默认是否开启取决于模型/vLLM；当前Qwen混合模型默认关闭，显式开启需使用
        enable_prefix_caching=True与mamba_cache_mode=align。只要开启，更新权重后
        就必须丢弃旧KV/GDN前缀状态。

        而这个缓存住在 EngineCore 进程的 scheduler 里, key 只有 token hash —— 它不知道
        底下的权重换过了。``reload_weights`` / ``update_weights_nccl`` 都是 collective_rpc
        打到 worker 的 model_runner, 只覆盖模型张量, 碰不到 scheduler。不清的话, 每一次
        命中吐出来的都是**旧策略**算的 KV。

        最脏的是 system prompt 那几十个 block: 每条请求都命中, LRU 于是永远淘汰不掉它们,
        整个 run 都在复用第 0 步算出来的 KV。后果是采样分布和顺带记下来的 logprobs 都不是
        当前策略的, PPO/GRPO 的 behavior policy 被静默污染。

        vLLM 只回收没有请求占用的 block: 引擎里还有在跑的请求时这个调用是 no-op 并返回
        False (见 ``scheduler.reset_prefix_cache``)。本项目的 sync 点都卡在两个采样阶段
        之间，正常不应有在飞请求。显式开启缓存时清理失败必须停止，不能继续使用旧策略KV；
        未显式指定时保留原告警行为。此方法不会自动抢占请求，调用方应先完成或中止它们。
        """
        ok = await self.engine.reset_prefix_cache()
        if not ok:
            if getattr(self, '_require_prefix_cache_reset', False):
                raise RuntimeError(
                    '[sampler] prefix cache reset failed; refusing to continue with stale policy KV. '
                    'Drain or abort in-flight requests before synchronizing weights.'
                )
            logger.warning(
                "[sampler] reset_prefix_cache had no effect: requests still running in the engine are holding KV blocks."
                "After this weight update, prefix KV computed with the old weights may still be hit."
            )

    def shutdown(self) -> None:
        """Stop the vLLM engine and its background EngineCore subprocess(es).

        Needed so the process can exit: EngineCore procs otherwise linger and
        (under SPMD) the NCCL finalizer path deadlocks. Idempotent / best-effort.
        """
        try:
            self.engine.shutdown()
        except Exception as e:  # noqa: BLE001 -- teardown must never raise
            logger.warning(f"[sampler] engine shutdown failed (ignored): {e}")

    async def init_weight_update_group(self, host: str, port: int, world_size: int) -> None:
        """Have every TP worker join the trainer's weight-update NCCL group.

        Dispatched by the trainer, which itself joins the same group as rank 0
        (worker i joins as rank 1+i, computed worker-side). The workers'
        ``collective_rpc`` call blocks in the rendezvous until the trainer
        creates its own side, so the trainer must run this concurrently with its
        own ``StatelessProcessGroup.create`` (see ``training_client._ensure_weight_comm``).
        """
        result = self.engine.collective_rpc(
            _init_weight_update_group_worker,
            kwargs={"host": host, "port": port, "world_size": world_size},
        )
        if inspect.isawaitable(result):
            await result

    async def update_weights_nccl(self, metadata: list) -> None:
        """Receive a group of broadcast params into the live model (disaggregated).

        The worker blocks on the NCCL recvs until the trainer posts the matching
        broadcasts, so the trainer must NOT await this before it broadcasts -- it
        dispatches this as a task, broadcasts, then awaits (see
        ``training_client._sync_to_sampler_nccl``).
        """
        result = self.engine.collective_rpc(
            _nccl_update_weights_worker, kwargs={"metadata": metadata}
        )
        if inspect.isawaitable(result):
            await result

    async def generate(self, prompt_ids, vllm_params):
        """Stream one request to completion and return the final RequestOutput.

        Concurrent calls are safe and are batched together by the engine.
        """
        from vllm import TokensPrompt

        request_id = self._next_request_id()
        final = None
        self.n_inflight += 1
        try:
            async for out in self.engine.generate(
                TokensPrompt(prompt_token_ids=prompt_ids),
                vllm_params,
                request_id,
            ):
                final = out
        finally:
            self.n_inflight -= 1
        return final


class MultiSamplingEngine:
    """DP 份 :class:`SamplingEngine` 副本 (各自 TP, 卡不重叠), 对外同一个接口。

    为什么 (2026-09-06): 采样卡 8 张全给一台 TP=8 引擎时, 解码每层的 all-reduce 要
    8 张卡同步, 而 35B-A3B 激活 3B 的 MoE 每张卡算得很少 —— 通信/launch 开销占大头。
    拆成 2 x TP=4 (每卡权重 17.5GB, KV 还有 60GB+), 两台引擎各吃一半在飞请求, 同步
    伙伴减半、聚合 batch 容量翻倍。qwen36_grpo_0905_v1 实测采样窗口占批墙钟 55%,
    是最大的一块。

    调度: 新轨迹按在飞请求数分配，平局按绑定轨迹数分配；有affinity_key的后续轮
    始终回到同一副本。SamplingClient也把思考/回答两段固定在同一引擎。副本间没有状态共享，
    prefix cache各自一份
    (同一道题的 8 条轨迹可能分在两边, system prompt 的 KV 各算一次, 代价可忽略)。

    权重同步: 副本各自一组 {trainer, 该副本的 TP worker} 的 NCCL 通信器 (端口顺延),
    trainer 对每组各广播一遍 (见 ``training_client._sync_to_sampler_nccl``); 训练侧
    的 ZeRO-3 gather 只做一次。磁盘路径 (``reload_weights``) 各副本各 reload 一次。

    不用 vLLM 自带的 ``data_parallel_size``: 那条路在 PPU + 混合线性注意力 + MoE 上
    没验证过, 而且它的 collective_rpc / DP 协调器改变了权重同步的拓扑; 这里每台副本
    都是已经跑了几十个 run 的那条单引擎路径, 只是起了两份。
    """

    def __init__(self, engines: list[SamplingEngine]):
        if not engines:
            raise ValueError("MultiSamplingEngine needs at least one engine")
        self._engines = list(engines)
        self._affinity_replicas: dict[str, int] = {}
        self._affinity_load = [0] * len(engines)
        self._group_replicas: dict[str, int] = {}
        self._group_refs: dict[str, int] = {}
        self._key_to_group: dict[str, str] = {}

    @property
    def engines(self) -> list[SamplingEngine]:
        return list(self._engines)

    @property
    def n_inflight(self) -> int:
        return sum(e.n_inflight for e in self._engines)

    def _pick(self) -> SamplingEngine:
        index = min(range(len(self._engines)),
                    key=lambda i: (self._engines[i].n_inflight, self._affinity_load[i]))
        return self._engines[index]

    def select_replica(
        self,
        affinity_key: str | None = None,
        *,
        group_key: str | None = None,
    ) -> SamplingEngine:
        if affinity_key is None:
            return self._pick()
        if affinity_key not in self._affinity_replicas:
            index: int | None = None
            if group_key is not None and group_key in self._group_replicas:
                cand = self._group_replicas[group_key]
                max_imb = max(0, int(os.environ.get("KERNEL_RL_GROUP_AFFINITY_MAX_IMBALANCE", "16")))
                min_inflight = min(e.n_inflight for e in self._engines)
                if self._engines[cand].n_inflight - min_inflight <= max_imb:
                    index = cand
            if index is None:
                index = min(
                    range(len(self._engines)),
                    key=lambda i: (self._engines[i].n_inflight, self._affinity_load[i]),
                )
            self._affinity_replicas[affinity_key] = index
            self._affinity_load[index] += 1
            if group_key is not None:
                self._group_replicas.setdefault(group_key, index)
                self._group_refs[group_key] = self._group_refs.get(group_key, 0) + 1
                self._key_to_group[affinity_key] = group_key
        return self._engines[self._affinity_replicas[affinity_key]]

    def release_affinity(self, affinity_key: str) -> None:
        index = self._affinity_replicas.pop(affinity_key, None)
        if index is not None:
            self._affinity_load[index] -= 1
        gkey = self._key_to_group.pop(affinity_key, None)
        if gkey is not None:
            left = self._group_refs.get(gkey, 1) - 1
            if left <= 0:
                self._group_refs.pop(gkey, None)
                self._group_replicas.pop(gkey, None)
            else:
                self._group_refs[gkey] = left

    async def generate(self, prompt_ids, vllm_params, *, affinity_key=None, group_key=None):
        return await self.select_replica(affinity_key, group_key=group_key).generate(prompt_ids, vllm_params)

    async def reload_weights(self, weights_path: str) -> None:
        import asyncio

        await asyncio.gather(*[e.reload_weights(weights_path) for e in self._engines])

    async def reset_prefix_cache(self) -> None:
        import asyncio

        await asyncio.gather(*[e.reset_prefix_cache() for e in self._engines])

    async def init_weight_update_group(self, host: str, port: int, world_size: int) -> None:
        raise RuntimeError(
            "MultiSamplingEngine sets up one weight-sync group per replica: call "
            "init_weight_update_group(host, port + i, ...) on each .engines[i]; see training_client._ensure_weight_comm"
        )

    async def update_weights_nccl(self, metadata: list) -> None:
        raise RuntimeError(
            "MultiSamplingEngine broadcasts weights once per replica: call "
            "update_weights_nccl on each .engines[i]; see training_client._sync_to_sampler_nccl"
        )

    def shutdown(self) -> None:
        for e in self._engines:
            e.shutdown()


class SamplingClient:
    """Samples from a :class:`SamplingEngine` (weights already synced in place)."""

    def __init__(self, engine: SamplingEngine):
        self.engine = engine

    async def sample_async(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> tinker.SampleResponse:
        if isinstance(self.engine, MultiSamplingEngine):
            # Resolve once for the entire request, including both thinking/answer stages.
            replica = self.engine.select_replica(
                getattr(sampling_params, 'affinity_key', None),
                group_key=getattr(sampling_params, 'affinity_group', None),
            )
            return await SamplingClient(replica).sample_async(prompt, num_samples, sampling_params)
        from vllm import SamplingParams as VLLMSamplingParams

        prompt_ids = prompt.to_ints()

        stop = sampling_params.stop
        stop_strs: list[str] | None = None
        stop_ids: list[int] | None = None
        if stop:
            if all(isinstance(s, int) for s in stop):
                stop_ids = list(stop)  # type: ignore[arg-type]
            else:
                stop_strs = [s for s in stop if isinstance(s, str)]

        def _vparams(max_tokens: int) -> "VLLMSamplingParams":
            return VLLMSamplingParams(
                n=num_samples,
                temperature=sampling_params.temperature,
                max_tokens=max_tokens,
                top_p=sampling_params.top_p,
                top_k=sampling_params.top_k if sampling_params.top_k and sampling_params.top_k > 0 else -1,
                stop=stop_strs,
                stop_token_ids=stop_ids,
                logprobs=0,  # return the sampled token's own logprob
                seed=sampling_params.seed,
            )

        budget = int(sampling_params.think_budget or 0)
        if 0 < budget < sampling_params.max_tokens:
            if num_samples != 1:
                raise ValueError("think_budget needs num_samples=1 (each sample is two-stage on its own)")
            seq = await self._sample_with_think_budget(prompt_ids, sampling_params, _vparams)
            return tinker.SampleResponse(sequences=[seq])

        out = await self.engine.generate(prompt_ids, _vparams(sampling_params.max_tokens))

        sequences: list[tinker.SampledSequence] = []
        for comp in out.outputs:
            toks = list(comp.token_ids)
            if comp.logprobs is not None:
                lps = [comp.logprobs[i][tid].logprob for i, tid in enumerate(toks)]
            else:
                lps = None
            stop_reason: tinker.StopReason = _FINISH_TO_STOP_REASON.get(
                comp.finish_reason or "stop", "stop"
            )  # type: ignore[assignment]
            routing = await _routing_of_async(comp, len(prompt_ids) + len(toks) - 1)
            sequences.append(
                tinker.SampledSequence(tokens=toks, logprobs=lps, stop_reason=stop_reason,
                                       routed_experts=routing)
            )
        return tinker.SampleResponse(sequences=sequences)

    async def _sample_with_think_budget(self, prompt_ids, sp, make_vparams) -> tinker.SampledSequence:
        """思考预算: 两段式生成, 不靠 vLLM 的 thinking_token_budget。

        第一段只给 ``think_budget`` 个 token。没写满就结束了 = 普通样本, 原样返回。写满了:

          * 里面已经有 ``</think>`` (思考在预算内收了, 卡在写答案) -> 原样接着采, 不插任何东西;
          * 没有 -> 接上 ``think_force_ids`` (过渡语 + ``</think>``), 再采答案。

        第二段的上限 = ``max_tokens`` 减去前面已经用掉的, 所以整条仍 <= max_tokens, 撞上它
        照样是 ``stop_reason="length"``。第二段的 prompt 是第一段的严格延长, 走 prefix cache,
        几乎不重算。

        强塞的 token 不是策略采出来的: logprob 填 0 占位, ``loss_mask`` 记 0 (训练侧按它把
        advantage 置 0, 这几个位置不进 loss / KL / ratio 统计)。前后两段都是策略自己采的,
        照常进 loss。不用 vLLM 自带的 thinking_token_budget, 是因为它要引擎带 reasoning_config,
        且强制的 token 会以 logprob≈0 混进 processed_logprobs, 回放时分不出来。
        """
        budget = int(sp.think_budget)
        force = list(sp.think_force_ids or [])
        end = list(sp.think_end_ids or [])
        if not force or not end:
            raise ValueError("think_budget needs think_force_ids and think_end_ids")

        def _unpack_tokens(out):
            comp = out.outputs[0]
            toks = list(comp.token_ids)
            lps = ([comp.logprobs[i][tid].logprob for i, tid in enumerate(toks)]
                   if comp.logprobs is not None else None)
            return comp, toks, lps, comp.finish_reason or "stop"

        out1 = await self.engine.generate(prompt_ids, make_vparams(budget))
        comp1, toks1, lps1, fin1 = _unpack_tokens(out1)
        if fin1 != "length":
            rt1 = await _routing_of_async(comp1, len(prompt_ids) + len(toks1) - 1)
            return tinker.SampledSequence(
                tokens=toks1, logprobs=lps1,
                stop_reason=_FINISH_TO_STOP_REASON.get(fin1, "stop"),  # type: ignore[arg-type]
                routed_experts=rt1)

        has_end = any(toks1[i:i + len(end)] == end for i in range(len(toks1) - len(end) + 1))
        inject = [] if has_end else force
        rest = sp.max_tokens - len(toks1) - len(inject)
        if rest <= 0:
            rt1 = await _routing_of_async(comp1, len(prompt_ids) + len(toks1) - 1)
            return tinker.SampledSequence(tokens=toks1, logprobs=lps1, stop_reason="length",
                                          routed_experts=rt1)
        prompt2 = list(prompt_ids) + toks1 + inject
        # 第二段的 prompt 是整条的前缀, 它回传的路由已经覆盖 prompt + 第一段 + 强塞的 token。
        # Skip converting comp1.routed_experts since stage 2 supersedes it completely.
        out2 = await self.engine.generate(prompt2, make_vparams(rest))
        comp2, toks2, lps2, fin2 = _unpack_tokens(out2)
        rt2 = await _routing_of_async(comp2, len(prompt2) + len(toks2) - 1)
        lps = None if lps1 is None or lps2 is None else lps1 + [0.0] * len(inject) + lps2
        return tinker.SampledSequence(
            tokens=toks1 + inject + toks2, logprobs=lps,
            stop_reason=_FINISH_TO_STOP_REASON.get(fin2, "stop"),  # type: ignore[arg-type]
            loss_mask=[1.0] * len(toks1) + [0.0] * len(inject) + [1.0] * len(toks2),
            think_forced=bool(inject),
            routed_experts=rt2,
        )
