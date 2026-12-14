"""Unit tests for vLLM 0.35+ / vllm_sail compatibility adaptations."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch


@dataclasses.dataclass
class _FakeEngineArgs035:
    model: str = ""
    dtype: str = "auto"
    gpu_memory_utilization: float = 0.9
    enforce_eager: bool = False
    tensor_parallel_size: int = 1
    max_model_len: int | None = None
    enable_sleep_mode: bool = False
    disable_log_stats: bool = False
    language_model_only: bool = False
    compilation_config: dict | None = None
    hf_overrides: dict | None = None
    trust_remote_code: bool = False
    engram_config: dict | None = None
    speculative_config: dict | None = None
    enable_return_routed_experts: bool = False
    enable_prefix_caching: bool | None = None
    enable_chunked_prefill: bool | None = None
    max_num_batched_tokens: int | None = None
    scheduler_cls: str | None = None
    async_scheduling: bool = False
    additional_config: dict | None = None


@dataclasses.dataclass
class _FakeEngineArgs027:
    model: str = ""
    language_model_only: bool = False
    speculative_config: dict | None = None
    mamba_cache_mode: str = "none"


def _write_qwen4_dir(root: Path, *, with_mtp_weights: bool = True, with_ple: bool = True) -> Path:
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "vision_config": {"model_type": "qwen4_moe_vision"},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "layer_types": ["linear_attention", "full_attention"],
            "mtp_num_hidden_layers": 1,
            **({"ple_layer_ids": [2]} if with_ple else {}),
        },
    }
    (root / "config.json").write_text(json.dumps(cfg))
    wm = {"model.language_model.embed_tokens.weight": "model-00001.safetensors"}
    if with_mtp_weights:
        wm["mtp.fc_embedding.weight"] = "model-00001.safetensors"
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    return root


class Vllm035CompatTests(unittest.TestCase):
    def test_engram_config_and_mtp_args_on_vllm_035(self):
        from arl.models import sampling

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _write_qwen4_dir(Path(tmp), with_mtp_weights=True, with_ple=True)
            fake_vllm = types.SimpleNamespace(AsyncEngineArgs=_FakeEngineArgs035)
            with patch.dict(sys.modules, {"vllm": fake_vllm}), \
                 patch("arl.models.qwen4_exp_train.vllm_hf_overrides", return_value={}):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("VLLM_PLE_CPU_OFFLOAD", None)
                    os.environ.pop("KERNEL_RL_ENGRAM_CONFIG", None)
                    os.environ.pop("KERNEL_RL_SPECULATIVE_CONFIG", None)
                    os.environ.pop("KERNEL_RL_MTP_TOKENS", None)
                    extra = sampling._extra_engine_args(str(model_dir))
                    self.assertEqual(extra["engram_config"], {"cpu_offload": True})
                    self.assertNotIn("speculative_config", extra)

                with patch.dict(os.environ, {"VLLM_PLE_CPU_OFFLOAD": "0"}):
                    extra = sampling._extra_engine_args(str(model_dir))
                    self.assertEqual(extra["engram_config"], {"cpu_offload": False})

                with patch.dict(
                    os.environ,
                    {
                        "KERNEL_RL_ENGRAM_CONFIG": '{"cpu_offload": true, "disk_offload": false}',
                        "KERNEL_RL_MTP_TOKENS": "3",
                    },
                ):
                    extra = sampling._extra_engine_args(str(model_dir))
                    self.assertEqual(extra["engram_config"], {"cpu_offload": True, "disk_offload": False})
                    self.assertEqual(
                        extra["speculative_config"],
                        {"method": "qwen4_exp_mtp", "num_speculative_tokens": 3},
                    )

                with patch.dict(
                    os.environ,
                    {"KERNEL_RL_SPECULATIVE_CONFIG": '{"method": "qwen4_exp_mtp", "num_speculative_tokens": 2}'},
                ):
                    extra = sampling._extra_engine_args(str(model_dir))
                    self.assertEqual(
                        extra["speculative_config"],
                        {"method": "qwen4_exp_mtp", "num_speculative_tokens": 2},
                    )

    def test_engram_config_omitted_on_027_and_non_ple_models(self):
        from arl.models import sampling

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "ple").mkdir()
            (p / "nople").mkdir()
            ple_dir = _write_qwen4_dir(p / "ple", with_mtp_weights=False, with_ple=True)
            no_ple_dir = _write_qwen4_dir(p / "nople", with_mtp_weights=False, with_ple=False)

            with patch.dict(sys.modules, {"vllm": types.SimpleNamespace(AsyncEngineArgs=_FakeEngineArgs027)}), \
                 patch("arl.models.qwen4_exp_train.vllm_hf_overrides", return_value={}):
                extra = sampling._extra_engine_args(str(ple_dir))
                self.assertNotIn("engram_config", extra)

            with patch.dict(sys.modules, {"vllm": types.SimpleNamespace(AsyncEngineArgs=_FakeEngineArgs035)}), \
                 patch("arl.models.qwen4_exp_train.vllm_hf_overrides", return_value={}), \
                 patch.dict(os.environ, {"KERNEL_RL_MTP_TOKENS": "3"}):
                # No mtp.* weights in index -> MTP auto-enable is skipped cleanly.
                extra = sampling._extra_engine_args(str(no_ple_dir))
                self.assertNotIn("engram_config", extra)
                self.assertNotIn("speculative_config", extra)

    def test_prefix_cache_drops_mamba_cache_mode_on_vllm_035(self):
        from arl.models import prefix_cache

        with patch.object(prefix_cache, "_supports_mamba_cache_mode", return_value=False):
            opts = prefix_cache.engine_args(True, "align", {"text_config": {"model_type": "qwen4_moe_text"}})
            self.assertEqual(opts, {"enable_prefix_caching": True, "enable_chunked_prefill": True})
            self.assertNotIn("mamba_cache_mode", opts)

        with patch.object(prefix_cache, "_supports_mamba_cache_mode", return_value=True):
            opts = prefix_cache.engine_args(True, "align", {"text_config": {"model_type": "qwen4_moe_text"}})
            self.assertEqual(opts["mamba_cache_mode"], "align")

    def test_budget_scheduler_handles_vllm_035_without_mamba_cache_mode(self):
        from arl.models.prefill import CONFIG_KEY
        from arl.models.prefill_scheduler import BudgetAsyncScheduler
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler

        def init_035(instance, *args, **kwargs):
            instance.scheduler_config = SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=128)
            instance.cache_config = SimpleNamespace(enable_prefix_caching=True)  # no mamba_cache_mode
            instance.need_mamba_block_aligned_split = True
            instance.block_size = 512
            instance.max_num_scheduled_tokens = 2048

        with patch.object(AsyncScheduler, "__init__", init_035):
            # Non-multiples with sufficient decode headroom stay untouched (vLLM itself clips chunks).
            cfg = SimpleNamespace(additional_config={CONFIG_KEY: {"version": 1, "tokens": 1056}})
            sched = BudgetAsyncScheduler(cfg)
            self.assertEqual(sched.max_num_scheduled_tokens, 1056)
            self.assertIsNone(sched.arl_prefill_status["mamba_cache_mode"])

            too_small = SimpleNamespace(additional_config={CONFIG_KEY: {"version": 1, "tokens": 256}})
            with self.assertRaisesRegex(ValueError, "block_size=512"):
                BudgetAsyncScheduler(too_small)

        def init_035_bs576(instance, *args, **kwargs):
            instance.scheduler_config = SimpleNamespace(max_num_batched_tokens=2048, max_num_seqs=128)
            instance.cache_config = SimpleNamespace(enable_prefix_caching=True)
            instance.need_mamba_block_aligned_split = True
            instance.block_size = 576
            instance.max_num_scheduled_tokens = 2048

        with patch.object(AsyncScheduler, "__init__", init_035_bs576):
            # Legacy spec.json with prefill_tokens=1056 already has 480 >= 128 decode headroom -> untouched.
            cfg_legacy = SimpleNamespace(additional_config={CONFIG_KEY: {"version": 1, "tokens": 1056}})
            sched_legacy = BudgetAsyncScheduler(cfg_legacy)
            self.assertEqual(sched_legacy.max_num_scheduled_tokens, 1056)

            # 1x block_size (576) or too-small headroom (600) is bumped to block_size + max_num_seqs (704).
            for val in (576, 600):
                cfg_low = SimpleNamespace(additional_config={CONFIG_KEY: {"version": 1, "tokens": val}})
                sched_low = BudgetAsyncScheduler(cfg_low)
                self.assertEqual(sched_low.max_num_scheduled_tokens, 704)

            # Sufficient budgets stay unchanged.
            for val in (704, 1152, 1728):
                cfg_ok = SimpleNamespace(additional_config={CONFIG_KEY: {"version": 1, "tokens": val}})
                sched_ok = BudgetAsyncScheduler(cfg_ok)
                self.assertEqual(sched_ok.max_num_scheduled_tokens, val)

        def init_035_no_max_seqs(instance, *args, **kwargs):
            instance.scheduler_config = SimpleNamespace(max_num_batched_tokens=2048)
            instance.cache_config = SimpleNamespace(enable_prefix_caching=True)
            instance.need_mamba_block_aligned_split = True
            instance.block_size = 576
            instance.max_num_scheduled_tokens = 2048

        with patch.object(AsyncScheduler, "__init__", init_035_no_max_seqs):
            # Without max_num_seqs, fallback headroom is block_size -> 2 * block_size (1152).
            cfg_one = SimpleNamespace(additional_config={CONFIG_KEY: {"version": 1, "tokens": 576}})
            sched_one = BudgetAsyncScheduler(cfg_one)
            self.assertEqual(sched_one.max_num_scheduled_tokens, 1152)

        def init_035_tight_cap(instance, *args, **kwargs):
            instance.scheduler_config = SimpleNamespace(max_num_batched_tokens=640, max_num_seqs=128)
            instance.cache_config = SimpleNamespace(enable_prefix_caching=True)
            instance.need_mamba_block_aligned_split = True
            instance.block_size = 576
            instance.max_num_scheduled_tokens = 640

        with patch.object(AsyncScheduler, "__init__", init_035_tight_cap):
            # Never bump above cap=640 even though block_size + max_num_seqs = 704.
            cfg_tight = SimpleNamespace(additional_config={CONFIG_KEY: {"version": 1, "tokens": 576}})
            sched_tight = BudgetAsyncScheduler(cfg_tight)
            self.assertEqual(sched_tight.max_num_scheduled_tokens, 640)

    def test_vllm_overlay_returns_none_on_vllm_035_without_legacy_gpu_model_runner(self):
        from arl.models import vllm_overlay

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "vllm"
            (root / "config").mkdir(parents=True)
            (root / "distributed/aux_output_connector").mkdir(parents=True)
            (root / "__init__.py").write_text("")
            (root / "config/aux_output.py").write_text("enable_return_routed_experts: bool = False\n")
            (root / "distributed/aux_output_connector/worker.py").write_text("def get_aux_output_connector(): pass\n")
            fake_spec = SimpleNamespace(origin=str(root / "__init__.py"))
            with patch("importlib.util.find_spec", return_value=fake_spec), \
                 patch("importlib.metadata.version", return_value="0.35.0rc1"):
                self.assertIsNone(vllm_overlay.prepare_overlay(Path(tmp) / "cache"))

    def test_router_replay_accepts_vllm_035_aux_output_connector(self):
        from arl.models.sampling import SamplingEngine

        class _FakeAuxOutputConfig:
            enable_return_routed_experts: bool = False

        fake_aux_cfg_mod = types.ModuleType("vllm.config.aux_output")
        fake_aux_cfg_mod.AuxOutputConfig = _FakeAuxOutputConfig
        fake_aux_worker_mod = types.ModuleType("vllm.distributed.aux_output_connector.worker")
        fake_aux_worker_mod.get_aux_output_connector = lambda *a, **kw: None
        fake_aux_pkg = types.ModuleType("vllm.distributed.aux_output_connector")
        fake_aux_pkg.worker = fake_aux_worker_mod

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.AsyncEngineArgs = _FakeEngineArgs035
        fake_vllm.AsyncLLMEngine = SimpleNamespace(from_engine_args=Mock(return_value=Mock()))

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _write_qwen4_dir(Path(tmp))
            with patch.dict(
                sys.modules,
                {
                    "vllm": fake_vllm,
                    "vllm.v1.worker.gpu_model_runner": None,
                    "vllm.model_executor.layers.fused_moe.routed_experts_capturer": None,
                    "vllm.config.aux_output": fake_aux_cfg_mod,
                    "vllm.distributed.aux_output_connector": fake_aux_pkg,
                    "vllm.distributed.aux_output_connector.worker": fake_aux_worker_mod,
                },
            ), patch("arl.models.sampling.router_replay.enabled", return_value=True), \
               patch("arl.models.qwen4_exp_train.vllm_hf_overrides", return_value={}):
                SamplingEngine(str(model_dir), enable_prefix_caching=True, mamba_cache_mode="align")
                built_args = fake_vllm.AsyncLLMEngine.from_engine_args.call_args.args[0]
                self.assertTrue(built_args.enable_return_routed_experts)
                self.assertEqual(built_args.engram_config, {"cpu_offload": True})

    def test_colocate_kv_sleep_supports_both_discard_035_and_unmap_027(self):
        from arl.colocate import worker_ops

        # vLLM 0.35 path: CuMemAllocator.discard("kv_cache")
        discarded_tags = []

        class _FakeAlloc035:
            pointer_to_data = {
                1: SimpleNamespace(tag="weights", handle=(0, 100), is_asleep=False),
                2: SimpleNamespace(tag="kv_cache", handle=(0, 256), is_asleep=False),
                3: SimpleNamespace(tag="kv_cache", handle=(0, 128), is_asleep=True),
            }

            @classmethod
            def get_instance(cls):
                return cls()

            def discard(self, tags):
                discarded_tags.append(tags)

        fake_cumem_035 = types.ModuleType("vllm.device_allocator.cumem")
        fake_cumem_035.CuMemAllocator = _FakeAlloc035
        fake_da_035 = types.ModuleType("vllm.device_allocator")
        fake_da_035.cumem = fake_cumem_035
        with patch.dict(
            sys.modules,
            {"vllm.device_allocator": fake_da_035, "vllm.device_allocator.cumem": fake_cumem_035},
        ), patch("arl.colocate.worker_ops.device_uuid", return_value="gpu-0"), \
           patch("torch.cuda.empty_cache"):
            uuid, freed = worker_ops.kv_sleep(None)
            self.assertEqual(uuid, "gpu-0")
            self.assertEqual(freed, 256)
            self.assertEqual(discarded_tags, ["kv_cache"])

        # vLLM 0.27 path: unmap_and_release fallback
        unmapped = []

        class _FakeAlloc027:
            pointer_to_data = {
                1: SimpleNamespace(tag="weights", handle=(0, 100)),
                2: SimpleNamespace(tag="kv_cache", handle=(0, 512)),
            }

            @classmethod
            def get_instance(cls):
                return cls()

        fake_cumem_027 = types.ModuleType("vllm.device_allocator.cumem")
        fake_cumem_027.CuMemAllocator = _FakeAlloc027
        fake_cumem_027.unmap_and_release = lambda h: unmapped.append(h)
        fake_da_027 = types.ModuleType("vllm.device_allocator")
        fake_da_027.cumem = fake_cumem_027
        with patch.dict(
            sys.modules,
            {"vllm.device_allocator": fake_da_027, "vllm.device_allocator.cumem": fake_cumem_027},
        ), patch("arl.colocate.worker_ops.device_uuid", return_value="gpu-1"), \
           patch("torch.cuda.empty_cache"):
            uuid, freed = worker_ops.kv_sleep(None)
            self.assertEqual(uuid, "gpu-1")
            self.assertEqual(freed, 512)
            self.assertEqual(unmapped, [(0, 512)])

    def test_preserve_ple_shards_on_save_extracts_only_mtp_tensors_when_enabled(self):
        from safetensors import safe_open
        from safetensors.torch import save_file

        from arl.models import qwen4_exp_train

        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp) / "base"
            dst_dir = Path(tmp) / "dst"
            base_dir.mkdir()
            dst_dir.mkdir()

            # Base shard mixes a main-model tensor and an mtp tensor (matching real Qwen4 checkpoints).
            save_file(
                {
                    "lm_head.weight": torch.zeros(4, 4),
                    "mtp.fc_embedding.weight": torch.ones(2, 4) * 7.0,
                },
                str(base_dir / "model-00001.safetensors"),
            )
            (base_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "lm_head.weight": "model-00001.safetensors",
                            "mtp.fc_embedding.weight": "model-00001.safetensors",
                        }
                    }
                )
            )
            save_file({"lm_head.weight": torch.ones(4, 4) * 3.0}, str(dst_dir / "model.safetensors"))

            # Default (disabled): no mtp_frozen.safetensors written.
            with patch.dict(os.environ, {"KERNEL_RL_FREEZE_PLE": "0"}, clear=False):
                os.environ.pop("KERNEL_RL_PRESERVE_MTP", None)
                os.environ.pop("KERNEL_RL_MTP_TOKENS", None)
                os.environ.pop("KERNEL_RL_SPECULATIVE_CONFIG", None)
                qwen4_exp_train.preserve_ple_shards_on_save(str(base_dir), str(dst_dir))
                self.assertFalse((dst_dir / "mtp_frozen.safetensors").exists())

            # Enabled via KERNEL_RL_PRESERVE_MTP=1: extracts ONLY mtp.* into mtp_frozen.safetensors.
            with patch.dict(os.environ, {"KERNEL_RL_FREEZE_PLE": "0", "KERNEL_RL_PRESERVE_MTP": "1"}):
                qwen4_exp_train.preserve_ple_shards_on_save(str(base_dir), str(dst_dir))
                mtp_file = dst_dir / "mtp_frozen.safetensors"
                self.assertTrue(mtp_file.is_file())
                with safe_open(str(mtp_file), framework="pt", device="cpu") as sf:
                    self.assertEqual(list(sf.keys()), ["mtp.fc_embedding.weight"])
                    self.assertTrue(torch.equal(sf.get_tensor("mtp.fc_embedding.weight"), torch.ones(2, 4) * 7.0))
                idx = json.loads((dst_dir / "model.safetensors.index.json").read_text())
                self.assertEqual(idx["weight_map"]["lm_head.weight"], "model.safetensors")
                self.assertEqual(idx["weight_map"]["mtp.fc_embedding.weight"], "mtp_frozen.safetensors")

    def test_qwen4_cudagraph_mode_full_and_piecewise_on_vllm_035(self):
        from arl.models import sampling

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _write_qwen4_dir(Path(tmp), with_mtp_weights=False, with_ple=True)
            fake_035 = types.SimpleNamespace(AsyncEngineArgs=_FakeEngineArgs035)
            fake_027 = types.SimpleNamespace(AsyncEngineArgs=_FakeEngineArgs027)

            with patch.dict(sys.modules, {"vllm": fake_035}), \
                 patch("arl.models.qwen4_exp_train.vllm_hf_overrides", return_value={}):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("KERNEL_RL_CUDAGRAPH_MODE", None)
                    os.environ.pop("VLLM_USE_BREAKABLE_CUDAGRAPH", None)
                    extra = sampling._extra_engine_args(str(model_dir))
                    self.assertEqual(extra["compilation_config"], {"cudagraph_mode": "FULL_AND_PIECEWISE"})

                with patch.dict(os.environ, {"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}, clear=False):
                    os.environ.pop("KERNEL_RL_CUDAGRAPH_MODE", None)
                    extra = sampling._extra_engine_args(str(model_dir))
                    self.assertEqual(extra["compilation_config"], {"cudagraph_mode": "PIECEWISE"})

                with patch.dict(os.environ, {"KERNEL_RL_CUDAGRAPH_MODE": "PIECEWISE"}, clear=False):
                    extra = sampling._extra_engine_args(str(model_dir))
                    self.assertEqual(extra["compilation_config"], {"cudagraph_mode": "PIECEWISE"})

            with patch.dict(sys.modules, {"vllm": fake_027}), \
                 patch("arl.models.qwen4_exp_train.vllm_hf_overrides", return_value={}), \
                 patch.dict(os.environ, {}, clear=False):
                os.environ.pop("KERNEL_RL_CUDAGRAPH_MODE", None)
                extra = sampling._extra_engine_args(str(model_dir))
                self.assertEqual(extra["compilation_config"], {"cudagraph_mode": "PIECEWISE"})

    def test_qwen4_qsa_prefill_hook_sets_pythonpath(self):
        from arl.models import qwen4_qsa_prefill

        with patch.dict(os.environ, {"PYTHONPATH": "/existing/path"}, clear=False):
            os.environ.pop("KERNEL_RL_QSA_PREFILL_OPT", None)
            self.assertTrue(qwen4_qsa_prefill.ensure_worker_hook())
            parts = os.environ["PYTHONPATH"].split(os.pathsep)
            self.assertEqual(parts[0], str(qwen4_qsa_prefill._HOOK_DIR))
            self.assertIn("/existing/path", parts)

        with patch.dict(os.environ, {"KERNEL_RL_QSA_PREFILL_OPT": "0", "PYTHONPATH": "/existing/path"}, clear=False):
            self.assertFalse(qwen4_qsa_prefill.ensure_worker_hook())
            self.assertEqual(os.environ["PYTHONPATH"], "/existing/path")

    def test_ppu_moe_backend_does_not_mask_vllm_sail_moe_backend(self):
        from arl.models import sampling

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _write_qwen4_dir(Path(tmp), with_mtp_weights=False, with_ple=True)
            fake_035 = types.SimpleNamespace(AsyncEngineArgs=_FakeEngineArgs035)
            with patch.dict(sys.modules, {"vllm": fake_035}), \
                 patch("arl.models.qwen4_exp_train.vllm_hf_overrides", return_value={}), \
                 patch.dict(os.environ, {"VLLM_PLUGINS": "ppu", "VLLM_PPU_MOE_BACKEND": "acext"}, clear=False):
                os.environ.pop("VLLM_SAIL_MOE_BACKEND", None)
                os.environ.pop("VLLM_SAIL_DENSE_BF16_DEEPGEMM", None)
                sampling._extra_engine_args(str(model_dir))
                self.assertEqual(os.environ.get("VLLM_SAIL_MOE_BACKEND"), "acext")
                self.assertEqual(os.environ.get("VLLM_SAIL_DENSE_BF16_DEEPGEMM"), "0")

    def test_chunked_8bit_cpu_adamw_bf16_raw_grad_and_scale(self):
        from arl.models.qwen4_exp_train import Chunked8BitCPUAdamW

        torch.manual_seed(7)
        n = 512 + 19
        g_valid = n - 7
        p_init = torch.randn(n, dtype=torch.float32)
        g_bf16 = torch.randn(g_valid, dtype=torch.bfloat16) * 0.1
        scale = 0.25

        with patch.dict(os.environ, {"KERNEL_RL_8BIT_ADAM_TRITON": "0"}):
            p_ref = torch.nn.Parameter(p_init.clone())
            opt_ref = Chunked8BitCPUAdamW([p_ref], lr=1e-3, block_size=256, chunk_elems=512)
            g_fp32 = torch.zeros(n, dtype=torch.float32)
            g_fp32[:g_valid].copy_(g_bf16)
            g_fp32.mul_(scale)
            p_ref.grad = g_fp32
            opt_ref.step()

        with patch.dict(os.environ, {"KERNEL_RL_8BIT_ADAM_TRITON": "1"}):
            p_fast = torch.nn.Parameter(p_init.clone())
            opt_fast = Chunked8BitCPUAdamW([p_fast], lr=1e-3, block_size=256, chunk_elems=512)
            p_fast._q4_raw_grad = g_bf16
            p_fast._q4_grad_numel = g_valid
            p_fast._q4_grad_scale = scale
            if torch.cuda.is_available():
                fp16_target = torch.empty(n, dtype=torch.bfloat16, device="cuda")
                p_fast._q4_fp16_target = fp16_target
            opt_fast.step()

        self.assertLess((p_ref.data - p_fast.data).abs().max().item(), 1e-4)
        if torch.cuda.is_available():
            self.assertTrue(getattr(p_fast, "_q4_fp16_updated", False))
            self.assertLess((p_fast.data.to(torch.bfloat16) - fp16_target.cpu()).abs().max().item(), 1e-3)


if __name__ == "__main__":
    unittest.main()
