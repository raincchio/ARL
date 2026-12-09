"""Compare packed GRPO loss, gradients, and projection work against the dense path."""
import asyncio
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from arl.models import sequence_parallel as sp
from arl.models.training_client import LocalTrainingClient
from arl.models.types import Datum, ModelInput, TensorData


class TinyEngine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(13, 6)
        self.model = torch.nn.Module()
        self.model.norm = torch.nn.Identity()
        self.lm_head = torch.nn.Linear(6, 13, bias=False)
        self.backbone_rows = []
        self.head_rows = []
        self.lm_head.register_forward_pre_hook(
            lambda module, args: self.head_rows.append(args[0].shape[-2]))

    @property
    def module(self):
        return self

    def forward(self, input_ids, logits_to_keep, **kwargs):
        self.backbone_rows.append(input_ids.numel())
        # Context positions contribute to the active prediction. Each retained
        # datum in this test occupies a separate pack.
        hidden = self.model.norm(self.embed(input_ids).cumsum(1))
        return SimpleNamespace(logits=self.lm_head(hidden[:, -logits_to_keep:]))

    def set_gradient_accumulation_boundary(self, last):
        pass

    def backward(self, loss):
        loss.backward()


def example(active):
    ids = list(range(1, len(active) + 1))
    fields = dict(target_tokens=torch.tensor(ids).roll(-1),
                  advantages=torch.tensor(active, dtype=torch.float32),
                  logprobs=torch.full((len(ids),), -2.5))
    return Datum(ModelInput.from_ints(ids), {k: TensorData.from_torch(v) for k, v in fields.items()})


def run(data, sparse, group=None, replay=True):
    torch.manual_seed(82)
    engine = TinyEngine()
    client = object.__new__(LocalTrainingClient)
    client._inference_only = client._has_value_head = client._const_len_pinned = False
    client._dr_grpo_const_len = 16
    client._tokenizer = SimpleNamespace(pad_token_id=0)
    client._sp_size = dist.get_world_size(group) if group is not None else 1
    client._sp_group = client._sp_cpu_group = group
    client.engine, client.device = engine, torch.device("cpu")
    cfg = dict(active_tokens_only=sparse, clip_low_threshold=1., clip_high_threshold=100.)
    if replay:
        cfg.update(replay_temperature=1., replay_top_k=5, replay_top_p=.99)
    with patch.dict(os.environ, {"KERNEL_RL_PACK_TOKENS": "10", "KERNEL_RL_HEAD_CHUNKS": "2",
                                 "KERNEL_RL_ROUTER_REPLAY": "0"}):
        output = asyncio.run(client.forward_backward_async(data, loss_fn_config=cfg)).result()
    gradients = [p.grad.clone() for p in engine.parameters()]
    if group is not None:
        for grad in gradients:
            dist.all_reduce(grad, group=group)
    return output, gradients, engine


def compare(data, group=None, replay=True):
    dense, dense_grad, original = run(data, False, group, replay)
    sparse, sparse_grad, optimized = run(data, True, group, replay)
    assert len(dense.loss_fn_outputs) == len(data)
    assert sparse.loss_fn_outputs == []
    torch.testing.assert_close(sparse.metrics, dense.metrics, atol=1e-6, rtol=1e-5)
    for a, b in zip(sparse_grad, dense_grad):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    return original, optimized, sparse_grad


def check_distributed(rank, address):
    torch.set_num_threads(1)
    os.environ.update(GLOO_SOCKET_IFNAME="lo", WORLD_SIZE="2", RANK=str(rank))
    dist.init_process_group("gloo", init_method=address, rank=rank, world_size=2)
    try:
        group, _ = sp.create_groups(2)
        inactive = example([0] * 10)
        # The owner has no active head positions on its own SP shard.
        data = [example([0] * 8 + [-1]), inactive] if rank == 0 else [inactive]
        compare(data, group)
        _, engine, grads = compare([inactive], group)
        assert len(engine.backbone_rows) == 1
        assert all(g.count_nonzero() == 0 for g in grads)
    finally:
        dist.destroy_process_group()


class ActiveTokenTrainingTests(unittest.TestCase):
    def test_loss_gradient_and_work(self):
        active = example([0] * 7 + [-1, 0])
        for replay in (False, True):
            with self.subTest(replay=replay):
                before, after, grads = compare([active, example([0] * 10)], replay=replay)
                self.assertEqual(after.backbone_rows, [9])
                self.assertLess(sum(after.head_rows), sum(before.head_rows))
                # Earlier context still has gradients through the causal backbone.
                self.assertGreater(grads[0][1].abs().sum().item(), 0)

    def test_multiple_positions_and_responses(self):
        first = example([1, 0, -1, 0, 1, 0, 0, 1])
        second = example([0, -1, 0, 1, 0, -1, 0])
        compare([first, second])

    def test_sp_owner_and_fully_inactive_substep(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.start_processes(check_distributed, args=(Path(directory, "store").as_uri(),),
                               nprocs=2, start_method="fork")
