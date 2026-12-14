"""Checkpoint retention and publication tests without GPUs or DeepSpeed."""

import asyncio
import errno
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from arl.models.training_client import (
    LocalTrainingClient,
    _save_max_shard_size,
    _suppress_moe_unfusion_on_save,
)
from arl.utils.ml_log import MLLogger
from arl.models.service import LocalServiceClient
from arl.utils import checkpoint_utils as checkpoints


class FakeTrainer:
    def __init__(self):
        self.pending = None
        self.fail_policy = False

    def wait_pending_save(self):
        if self.pending:
            callback, self.pending = self.pending, None
            callback()

    def save_optimizer_state(self, out_dir):
        path = Path(out_dir)
        (path / "ds_state").mkdir(exist_ok=True)
        (path / "ds_state" / "optimizer.pt").write_text("optimizer")
        (path / "ds_state" / "value_head.pt").write_text("critic + Adam")
        (path / "latest").write_text("ds_state")

    def save_policy_weights(self, out_dir, background=False, on_done=None):
        if self.fail_policy:
            raise OSError("disk write failed")
        path = Path(out_dir)
        path.mkdir(exist_ok=True)
        (path / "config.json").write_text("{}")
        (path.parent / "value_head.pt").write_text("critic weights")
        if background:
            self.pending = on_done


class CheckpointRetentionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rank = patch.dict(os.environ, {"RANK": "0"})
        self.rank.start()
        self.addCleanup(self.rank.stop)
        self.trainer = FakeTrainer()

    def save(self, name, batch, **kwargs):
        return asyncio.run(checkpoints.save_checkpoint_async(
            self.trainer, name, self.tmp.name, {"batch": batch}, **kwargs))

    def test_only_latest_optimizer_survives_including_final(self):
        first = self.save("000005", 5)
        second = self.save("000010", 10)
        final = self.save("final", 10)
        for saved in (first, second):
            root = Path(saved["state_path"])
            self.assertFalse((root / "ds_state").exists())
            self.assertFalse((root / "latest").exists())
            self.assertTrue((root / "value_head.pt").exists())
            self.assertTrue((Path(saved["sampler_path"]) / "config.json").exists())
        self.assertTrue((Path(final["state_path"]) / "ds_state" / "value_head.pt").is_file())
        records = checkpoints.load_checkpoints_file(self.tmp.name)
        self.assertEqual([r["state_path"] for r in records], ["", "", final["state_path"]])
        self.assertEqual(checkpoints.get_last_checkpoint(self.tmp.name)["name"], "final")

    def test_background_save_keeps_previous_until_published(self):
        first = self.save("000005", 5)
        self.save("000010", 10, background=True)
        self.assertTrue((Path(first["state_path"]) / "ds_state").is_dir())
        self.assertEqual(checkpoints.get_last_checkpoint(self.tmp.name)["batch"], 5)
        self.trainer.wait_pending_save()
        self.assertFalse((Path(first["state_path"]) / "ds_state").exists())
        self.assertEqual(checkpoints.get_last_checkpoint(self.tmp.name)["batch"], 10)

    def test_failed_save_preserves_previous_resume_point(self):
        first = self.save("000005", 5)
        self.trainer.fail_policy = True
        with self.assertLogs(checkpoints.logger, level="WARNING"):
            self.assertIsNone(self.save("000010", 10))
        self.assertTrue((Path(first["state_path"]) / "ds_state").is_dir())
        self.assertEqual(checkpoints.get_last_checkpoint(self.tmp.name)["batch"], 5)

    def test_metadata_and_background_enospc_allow_next_save(self):
        client = object.__new__(LocalTrainingClient)
        client._inference_only = False
        client.engine = Mock()
        client.engine._zero3_consolidated_16bit_state_dict.return_value = {}
        client._tokenizer = Mock()
        client._has_value_head = False
        client._save_thread = client._save_error = None
        client._policy_optimizer_steps = 3
        client.model_name = "policy"
        self.trainer = client
        full = OSError(errno.ENOSPC, "No space left on device")
        with patch.object(client, "_write_meta", side_effect=full):
            with self.assertLogs(level="WARNING"):
                self.assertIsNone(self.save("meta", 1, kind="sampler", background=True))
        with patch.object(client.engine.module, "save_pretrained", side_effect=full):
            with self.assertLogs(level="WARNING"):
                self.save("weights", 2, kind="sampler", background=True)
                client.wait_pending_save()
        self.assertEqual(checkpoints.load_checkpoints_file(self.tmp.name), [])
        self.save("final", 3, kind="sampler")
        self.assertEqual(checkpoints.load_checkpoints_file(self.tmp.name)[0]["name"], "final")

    def test_index_write_failure_preserves_published_checkpoint_of_same_name(self):
        first = self.save("final", 5)
        with patch.object(os, "replace", side_effect=OSError(errno.ENOSPC, "disk full")):
            with self.assertLogs(level="WARNING"):
                self.assertIsNone(self.save("final", 10))
        self.assertTrue((Path(first["state_path"]) / "ds_state").is_dir())
        self.assertEqual(checkpoints.get_last_checkpoint(self.tmp.name)["batch"], 5)
        self.save("final", 15)
        self.assertEqual(checkpoints.get_last_checkpoint(self.tmp.name)["batch"], 15)

    def test_failed_disk_sync_pushes_live_weights_to_sampler(self):
        client = object.__new__(LocalTrainingClient)
        client._inference_only = client._nccl_sync = False
        client._colocate = None
        client._sync_counter = 0
        client._save_full_model = Mock(side_effect=OSError(errno.ENOSPC, "disk full"))
        client._sync_to_sampler = AsyncMock()
        client._sync_to_sampler_nccl = AsyncMock()
        client._ensure_sampling_engine = Mock()
        with self.assertLogs(level="WARNING"):
            asyncio.run(client.save_weights_and_get_sampling_client_async(self.tmp.name))
        client._sync_to_sampler.assert_not_awaited()
        client._sync_to_sampler_nccl.assert_awaited_once()

    def test_metrics_disk_full_still_reports_and_recovers(self):
        remote = Mock()
        metrics = MLLogger(self.tmp.name, remote)
        path = Path(self.tmp.name) / "metrics.jsonl"
        path.symlink_to("/dev/full")
        with self.assertLogs(level="WARNING"):
            metrics.log_metrics({"loss": 2}, step=1)
        remote.log.assert_called_once_with({"loss": 2}, step=1)
        path.unlink()
        metrics.log_metrics({"loss": 1}, step=2)
        metrics.close()
        self.assertIn('"step": 2', path.read_text())

    def test_next_save_joins_background_before_saving_optimizer(self):
        self.save("000005", 5, background=True)
        save_optimizer = self.trainer.save_optimizer_state

        def checked_save(path):
            self.assertIsNone(self.trainer.pending)
            self.assertEqual(checkpoints.get_last_checkpoint(self.tmp.name)["batch"], 5)
            save_optimizer(path)

        with patch.object(self.trainer, "save_optimizer_state", side_effect=checked_save):
            self.save("000010", 10)

    def test_sampler_only_save_preserves_optimizer(self):
        self.save("000005", 5)
        self.save("000010", 10, kind="sampler")
        self.assertEqual(checkpoints.get_last_checkpoint(self.tmp.name)["batch"], 5)

    def test_best_retention_keeps_latest_resume_point(self):
        first = self.save("000005", 5, score=10, keep_best_n=1)
        second = self.save("000010", 10, score=5, keep_best_n=1)
        self.save("000015", 15, score=1, keep_best_n=1)
        self.assertTrue(Path(first["sampler_path"]).is_dir())
        self.assertFalse(Path(second["sampler_path"]).exists())
        self.assertEqual(checkpoints.get_last_checkpoint(self.tmp.name)["batch"], 15)

    def test_nonzero_rank_does_not_publish_or_prune(self):
        first = self.save("000005", 5)
        with patch.dict(os.environ, {"RANK": "1"}):
            self.save("000010", 10)
        self.assertTrue((Path(first["state_path"]) / "ds_state").is_dir())
        self.assertEqual(len(checkpoints.load_checkpoints_file(self.tmp.name)), 1)

    def test_resume_loads_optimizer_when_present(self):
        saved = self.save("000005", 5)
        service = LocalServiceClient()
        client = Mock()
        with patch.object(service, "create_training_client_from_state_async",
                          new=AsyncMock(return_value=client)):
            restored = asyncio.run(service.create_training_client_from_state_with_optimizer_async(
                saved["state_path"]))
        self.assertIs(restored, client)
        client.load_state.assert_called_once_with(saved["state_path"])

    def test_weights_only_resume_does_not_load_optimizer(self):
        saved = self.save("000005", 5, kind="sampler")
        service = LocalServiceClient()
        client = Mock()
        with patch.object(service, "create_training_client_from_state_async",
                          new=AsyncMock(return_value=client)):
            asyncio.run(service.create_training_client_from_state_with_optimizer_async(
                str(Path(saved["sampler_path"]).parent)))
        client.load_state.assert_not_called()

    def test_policy_metadata_restores_model_and_warmup_without_model_override(self):
        saved = self.save("000005", 5, kind="sampler")
        policy = Path(saved["sampler_path"])
        (policy / "meta.json").write_text(json.dumps({
            "model_name": "original-model", "policy_optimizer_steps": 4}))
        client = Mock()
        client._has_value_head = False
        client.colocate_bootstrap = AsyncMock()
        with patch("arl.models.training_client.LocalTrainingClient", return_value=client) as factory:
            asyncio.run(LocalServiceClient().create_training_client_from_state_async(str(policy.parent)))
        factory.assert_called_once_with(model_name="original-model")
        client.colocate_bootstrap.assert_awaited_once()
        client.load_policy_weights.assert_called_once_with(str(policy))
        self.assertEqual(client._policy_optimizer_steps, 4)

    def test_save_keeps_fused_moe_and_4gb_shards_while_preserving_mm_prefix(self):
        import torch
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import revert_weight_conversion

        convs = get_checkpoint_conversion_mapping("qwen4_exp_text")
        dummy = Mock()
        dummy._weight_conversions = list(convs)
        dummy.config = Mock()

        sd = {
            "lm_head.weight": torch.zeros(4, 8),
            "model.embed_tokens.weight": torch.zeros(4, 8),
            "model.layers.0.mlp.experts.gate_up_proj": torch.zeros(2, 16, 8),
            "model.layers.0.mlp.experts.down_proj": torch.zeros(2, 8, 8),
        }
        with _suppress_moe_unfusion_on_save(dummy):
            reverted = revert_weight_conversion(dummy, sd)

        # Original conversions must be restored after context exit.
        self.assertEqual(len(dummy._weight_conversions), len(convs))
        # PrefixChange preserved (model. -> model.language_model.), MoE kept fused.
        self.assertEqual(
            set(reverted.keys()),
            {
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                "model.language_model.layers.0.mlp.experts.down_proj",
            },
        )
        self.assertEqual(
            tuple(reverted["model.language_model.layers.0.mlp.experts.gate_up_proj"].shape),
            (2, 16, 8),
        )
        self.assertEqual(
            tuple(reverted["model.language_model.layers.0.mlp.experts.down_proj"].shape),
            (2, 8, 8),
        )

    def test_save_full_model_passes_4gb_max_shard_size_and_restores_on_error(self):
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping

        convs = get_checkpoint_conversion_mapping("qwen4_exp_text")
        client = object.__new__(LocalTrainingClient)
        client._inference_only = False
        client.engine = Mock()
        client.engine._zero3_consolidated_16bit_state_dict.return_value = {}
        client.engine.module._weight_conversions = list(convs)
        client._tokenizer = Mock()
        client._has_value_head = False
        client._mm_wrapped = False
        client._save_thread = client._save_error = None
        client._policy_optimizer_steps = 1
        client.model_name = "policy"

        seen_kwargs = {}
        seen_conv_len = []

        def fake_save(out_dir, **kwargs):
            seen_kwargs.update(kwargs)
            seen_conv_len.append(len(client.engine.module._weight_conversions))

        client.engine.module.save_pretrained.side_effect = fake_save
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KERNEL_RL_SAVE_MAX_SHARD_SIZE", None)
            self.assertEqual(_save_max_shard_size(), "4GB")
            client._save_full_model(self.tmp.name)

        self.assertEqual(seen_kwargs["max_shard_size"], "4GB")
        self.assertTrue(seen_kwargs["safe_serialization"])
        # 2 MoE converters stripped during save, then restored.
        self.assertEqual(seen_conv_len, [len(convs) - 2])
        self.assertEqual(len(client.engine.module._weight_conversions), len(convs))

    def test_heldout_pruning_keeps_only_best_and_latest_without_racing_async_eval(self):
        from arl.experiments import async_swe_eval

        run = Path(self.tmp.name)
        train_dir = run / "train"
        train_dir.mkdir(exist_ok=True)
        async_dir = run / "async_eval"
        (async_dir / "done").mkdir(parents=True, exist_ok=True)
        (async_dir / "running").mkdir(parents=True, exist_ok=True)
        (async_dir / "spec.json").write_text(json.dumps({
            "schema": "arl.swe10.async_eval.v1",
            "baseline_requested": False,
            "eval_every": 5,
            "expected_batches": 50,
            "keep_best_checkpoints": 1,
            "launch_args": {},
        }))

        def save_step(name: str, batch: int):
            return asyncio.run(checkpoints.save_checkpoint_async(
                self.trainer, name, str(train_dir), {"batch": batch},
                kind="sampler", keep_best_n=1,
            ))

        def finish_eval(name: str, batch: int, pass1: float):
            row = {
                "checkpoint": name,
                "batch": batch,
                "step": max(0, batch - 1),
                "eval/mean_pass_at_1": pass1,
                "eval/resolved_rate": pass1,
                "eval/reward_mean": pass1,
            }
            async_swe_eval._publish_done(run, name, row)

        # 1. Step 5 & Step 10 saved; neither evaluated yet -> BOTH must survive for async eval.
        s5 = save_step("000005", 5)
        s10 = save_step("000010", 10)
        self.assertTrue(Path(s5["sampler_path"]).is_dir())
        self.assertTrue(Path(s10["sampler_path"]).is_dir())

        # 2. Step 5 finishes eval (0.30); Step 10 is still unevaluated (latest) -> BOTH survive.
        finish_eval("000005", 5, 0.30)
        self.assertTrue(Path(s5["sampler_path"]).is_dir())
        self.assertTrue(Path(s10["sampler_path"]).is_dir())

        # 3. Step 10 finishes eval (0.40 > 0.30) -> Step 10 is BOTH best & latest; Step 5 pruned!
        finish_eval("000010", 10, 0.40)
        self.assertFalse(Path(s5["sampler_path"]).exists())
        self.assertTrue(Path(s10["sampler_path"]).is_dir())
        best_meta = json.loads((async_dir / "best_checkpoint.json").read_text())
        self.assertEqual(best_meta["checkpoint"], "000010")
        self.assertAlmostEqual(best_meta["score"], 0.40)

        # 4. Step 15 saved and finishes eval with LOWER score (0.35 < 0.40) ->
        #    BOTH Step 10 (best heldout) and Step 15 (latest step) MUST survive!
        s15 = save_step("000015", 15)
        finish_eval("000015", 15, 0.35)
        self.assertTrue(Path(s10["sampler_path"]).is_dir())
        self.assertTrue(Path(s15["sampler_path"]).is_dir())

        # 5. Step 20 saved -> Step 15 is no longer latest and not best -> Step 15 pruned immediately!
        s20 = save_step("000020", 20)
        self.assertTrue(Path(s10["sampler_path"]).is_dir())
        self.assertFalse(Path(s15["sampler_path"]).exists())
        self.assertTrue(Path(s20["sampler_path"]).is_dir())

        # 6. Step 20 finishes eval with NEW BEST (0.50 > 0.40) -> Step 10 pruned immediately!
        finish_eval("000020", 20, 0.50)
        self.assertFalse(Path(s10["sampler_path"]).exists())
        self.assertTrue(Path(s20["sampler_path"]).is_dir())
        best_meta = json.loads((async_dir / "best_checkpoint.json").read_text())
        self.assertEqual(best_meta["checkpoint"], "000020")
        self.assertAlmostEqual(best_meta["score"], 0.50)

        # 7. Running lock protects a checkpoint even if done file somehow exists.
        s25 = save_step("000025", 25)
        (async_dir / "running" / "000025").write_text("locked")
        finish_eval("000025", 25, 0.20)
        s30 = save_step("000030", 30)
        self.assertTrue(Path(s25["sampler_path"]).is_dir())
        (async_dir / "running" / "000025").unlink()
        checkpoints.prune_heldout_keep_best_and_latest(run, keep_best_n=1)
        self.assertFalse(Path(s25["sampler_path"]).exists())
        self.assertTrue(Path(s20["sampler_path"]).is_dir())
        self.assertTrue(Path(s30["sampler_path"]).is_dir())

        # 8. train/checkpoints.jsonl stays intact (eval never rewrites it).
        names = [r["name"] for r in checkpoints.load_checkpoints_file(str(train_dir))]
        self.assertEqual(names, ["000005", "000010", "000015", "000020", "000025", "000030"])


if __name__ == "__main__":
    unittest.main()
