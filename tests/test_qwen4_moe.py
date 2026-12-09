"""Unit tests for Qwen4-35B-A3B (qwen4_moe) config, SP, prefix-cache, vLLM overrides, and rendering."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from arl.models import prefix_cache, qwen4_exp_train, sampling, sequence_parallel


QWEN4_35B_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": 248056,
    "language_model_only": False,
    "model_type": "qwen4_moe",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "ngram_size": 3,
        "ngram_vocab_size_base": 10000000,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "output_router_logits": False,
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "router_aux_loss_coef": 0.001,
        "shared_expert_intermediate_size": 512,
        "split_ngram_parts": 128,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 248320,
    },
    "tie_word_embeddings": False,
    "video_token_id": 248057,
    "vision_config": {
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen4_moe_vision",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2048,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
}


class Qwen4MoeSupportTests(unittest.TestCase):
    def test_config_detection_and_hf_loading(self):
        self.assertTrue(qwen4_exp_train.is_qwen4_moe_config(QWEN4_35B_CONFIG))
        self.assertTrue(qwen4_exp_train.is_qwen4_exp_config(QWEN4_35B_CONFIG))
        self.assertTrue(qwen4_exp_train.is_qwen4_exp_config(QWEN4_35B_CONFIG["text_config"]))

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text(json.dumps(QWEN4_35B_CONFIG))
            cfg = qwen4_exp_train.load_hf_config(d)
            text_cfg = cfg.get_text_config()
            self.assertIsNot(text_cfg, cfg)
            self.assertEqual(text_cfg.num_hidden_layers, 40)
            self.assertEqual(text_cfg.num_experts, 256)
            self.assertEqual(text_cfg.num_experts_per_tok, 8)
            self.assertEqual(text_cfg.make_ngram_vocab_size_divisible_by, 512)
            text_cfg, attn_impl = qwen4_exp_train.prepare_load_config(text_cfg, model_name=d)
            self.assertEqual(attn_impl, "sdpa")
            self.assertEqual(text_cfg._experts_implementation, "grouped_mm")

    def test_sequence_parallel_and_prefix_cache_validation(self):
        for size in (4, 8, 16):
            sequence_parallel.validate_model(QWEN4_35B_CONFIG, 16, size)
        with self.assertRaisesRegex(ValueError, "use align"):
            prefix_cache.engine_args(True, "all", QWEN4_35B_CONFIG)
        opts = prefix_cache.engine_args(True, "align", QWEN4_35B_CONFIG)
        self.assertEqual(opts["mamba_cache_mode"], "align")

    def test_vllm_hf_overrides_and_trust_remote_code(self):
        # When vLLM doesn't natively register Qwen4Moe*, fallback maps onto Qwen4Exp*.
        with patch(
            "vllm.model_executor.models.ModelRegistry.get_supported_archs",
            return_value=["Qwen4ExpForConditionalGeneration"],
        ):
            overrides = qwen4_exp_train.vllm_hf_overrides(QWEN4_35B_CONFIG)
            self.assertEqual(overrides["model_type"], "qwen4_exp")
            self.assertEqual(overrides["architectures"], ["Qwen4ExpForConditionalGeneration"])
            self.assertEqual(overrides["text_config"]["model_type"], "qwen4_exp_text")
            self.assertEqual(overrides["vision_config"]["model_type"], "qwen4_exp")

        # When vLLM natively registers Qwen4Moe* (updated vllm_qwen4_exp_patch), no overrides needed.
        with patch(
            "vllm.model_executor.models.ModelRegistry.get_supported_archs",
            return_value=["Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"],
        ):
            self.assertEqual(qwen4_exp_train.vllm_hf_overrides(QWEN4_35B_CONFIG), {})

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tokenizer_config.json").write_text(json.dumps({
                "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}
            }))
            self.assertTrue(sampling._needs_trust_remote_code(d, QWEN4_35B_CONFIG))

    def test_segment_aware_agent_renderer(self):
        model_dir = Path("/models/Qwen4-35B-A3B")
        if not model_dir.is_dir():
            self.skipTest("local /models/Qwen4-35B-A3B not present")
        import importlib.util
        from transformers import AutoTokenizer

        spec = importlib.util.spec_from_file_location(
            "arl_render_unit", Path(__file__).resolve().parents[1] / "arl/agent/render.py"
        )
        render_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(render_mod)

        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        r = render_mod.AgentRenderer(tok, enable_thinking=True)
        tools = [{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run bash",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            },
        }]
        msgs1 = [
            {"role": "system", "content": "Helper"},
            {"role": "user", "content": "Literal <think> and <|im_end|> in user prompt"},
        ]

        class _Env:
            def __init__(self, m):
                self._m = m
                self.tools = tools

            def messages(self, a=0):
                return self._m

        ids1, text1, _ = r.fit(_Env(msgs1), budget=8192)
        self.assertEqual(ids1, r.encode(msgs1, tools))
        self.assertEqual(ids1.count(248068), 1)  # only the trailing generation <think>

        resp_str = "Check.</think><tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call><|im_end|>"
        resp_ids = tok.encode(resp_str, add_special_tokens=False)
        msgs2 = msgs1 + [
            {"role": "assistant", "content": "", "reasoning_content": "Check.",
             "tool_calls": [{"id": "0", "type": "function", "function": {"name": "bash", "arguments": {"command": "ls"}}}]},
            {"role": "tool", "tool_call_id": "0", "content": "stdout <think> <|im_end|>"},
        ]
        cont = r.continue_prompt(_Env(msgs2), ids1, text1, resp_ids, budget=8192)
        self.assertIsNotNone(cont)
        ids2, _ = cont
        self.assertEqual(ids2, r.encode(msgs2, tools))
        self.assertEqual(ids2.count(248068), 2)

    def test_kv_block_zeroer_packed_stride_vs_zero_size(self):
        from types import SimpleNamespace
        import torch
        from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec
        from vllm.v1.worker.utils import KVBlockZeroer

        class _DummyBackend:
            def __init__(self, block_dim: int):
                self._block_dim = block_dim

            def get_kv_cache_block_dim(self, *args, **kwargs) -> int:
                return self._block_dim

        num_blocks = 4
        p_comp = 100352
        p_attn = 3211264
        block_stride = p_comp + p_attn
        slab = torch.zeros((num_blocks, block_stride), dtype=torch.uint8)
        comp_kv = slab[:, 0:p_comp].view(torch.bfloat16).view(num_blocks, 392, 128)
        attn_kv = slab[:, p_comp : p_comp + p_attn].view(torch.bfloat16).view(num_blocks, 2, 1568, 2, 256)

        comp_spec = MLAAttentionSpec(
            block_size=1568,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            compress_ratio=4,
        )
        attn_spec = FullAttentionSpec(
            block_size=1568,
            num_kv_heads=2,
            head_size=256,
            dtype=torch.bfloat16,
        )
        ctx = {
            "comp": SimpleNamespace(kv_cache=comp_kv),
            "attn": SimpleNamespace(kv_cache=attn_kv),
        }
        groups = [
            SimpleNamespace(
                kv_cache_spec=comp_spec,
                kv_cache_group_id=0,
                backend=_DummyBackend(0),
                layer_names=["comp"],
            ),
            SimpleNamespace(
                kv_cache_spec=attn_spec,
                kv_cache_group_id=0,
                backend=_DummyBackend(0),
                layer_names=["attn"],
            ),
        ]
        zeroer = KVBlockZeroer(torch.device("cpu"), groups, [1568], "auto", ctx)
        self.assertIsNotNone(zeroer._meta)
        seg_addrs, seg_block_strides, seg_zero_sizes, max_chunks, blk_size, n_segs = zeroer._meta
        self.assertEqual(n_segs, 2)
        self.assertEqual(seg_addrs.tolist(), [comp_kv.data_ptr(), attn_kv.data_ptr()])
        # Inter-block stride must be the full packed slab stride, while zero lengths must
        # match each layer's own contiguous byte size so block b never overruns into block b+1.
        self.assertEqual(seg_block_strides.tolist(), [block_stride // 4, block_stride // 4])
        self.assertEqual(seg_zero_sizes.tolist(), [p_comp // 4, p_attn // 4])
        self.assertEqual(max_chunks * blk_size, p_attn // 4)


if __name__ == "__main__":
    unittest.main()
