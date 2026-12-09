"""Multi-node colocated RL tests: distributed node helpers, per-node samplers, IPC sync, and launcher."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from arl.colocate.controller import Colocator
from arl.models.dist_sampling import DistributedSamplingClient, SampleRequest
from arl.models.sampling import MultiSamplingEngine
from arl.models.sampling_rpc import rollout_sampler
from arl.models.types import SampledSequence
from arl.utils import distributed as dist_utils


class _FakeEngine:
    def __init__(self, tag: str):
        self.tag = tag
        self.n_inflight = 0
        self.calls: list[tuple[int, list[int]]] = []

    async def generate(self, prompt_ids, vllm_params):
        self.calls.append((len(prompt_ids), list(prompt_ids)))
        tok = 100 + int(self.tag.split(":")[-1])
        return NS(
            outputs=[
                NS(
                    token_ids=[tok],
                    finish_reason="stop",
                    logprobs=[{tok: NS(logprob=-0.25)}],
                    routed_experts=None,
                )
            ]
        )


def _two_node_rpc_worker(rank: int, init_file: str, out_dir: str) -> None:
    """Simulate 2 nodes x 2 ranks/node (=4 ranks) over Gloo with per-node engines."""
    node_id = rank // 2
    local_rank = rank % 2
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE="4",
        LOCAL_RANK=str(local_rank),
        LOCAL_WORLD_SIZE="2",
        GROUP_RANK=str(node_id),
        GROUP_WORLD_SIZE="2",
        MASTER_ADDR="127.0.0.1",
        GLOO_SOCKET_IFNAME="lo",
        CUDA_VISIBLE_DEVICES="",
    )
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=4,
        init_method=f"file://{init_file}",
        timeout=timedelta(seconds=30),
    )
    try:
        # 1) Verify node_gloo_group and gather_object_to_node_leader stay node-local.
        ng, leader = dist_utils.node_gloo_group()
        assert ng is not None
        assert leader == node_id * 2, f"rank {rank}: expected leader {node_id * 2}, got {leader}"
        gathered = dist_utils.gather_object_to_node_leader((node_id, rank))
        if local_rank == 0:
            assert gathered == [(node_id, node_id * 2), (node_id, node_id * 2 + 1)], gathered
        else:
            assert gathered is None

        # 2) Verify per-node rollout_sampler routes sampling locally while selection stays global on rank 0.
        engine = MultiSamplingEngine([_FakeEngine(f"node:{node_id}")]) if local_rank == 0 else None
        client = DistributedSamplingClient(engine)

        async def run():
            async with rollout_sampler(client, selection_options=(2, 4, True)) as (sample, select):
                req = SampleRequest(prompt_ids=[1, 2, rank], num_samples=1, max_tokens=4, temperature=1.0)
                seq = await sample(req)
                assert isinstance(seq, SampledSequence)
                # Node 0 ranks get token 100 from node 0's engine; node 1 ranks get token 101 from node 1's engine!
                assert seq.tokens == [100 + node_id], f"rank {rank}: got {seq.tokens}"
                # Global selection on rank 0 across all 4 ranks (both nodes):
                await select("complete", 0, rank, True)
                decision = await select("wait", 0)
                assert len(decision["keep"]) == 2, decision

            # 3) Verify collective sample_batch also uses per-node engines in parallel.
            res = await client.sample_batch(
                [SampleRequest(prompt_ids=[7, rank], num_samples=1, max_tokens=4, temperature=1.0)]
            )
            assert len(res) == 1 and res[0][0].tokens == [100 + node_id], f"rank {rank}: {res}"

        asyncio.run(run())
        if local_rank == 0:
            # Each node leader's engine must have served exactly 4 calls (2 from rollout_sampler + 2 from sample_batch).
            n_calls = len(engine.engines[0].calls)
            assert n_calls == 4, f"node {node_id}: expected 4 calls, got {n_calls}"
            (Path(out_dir) / f"node{node_id}.ok").write_text(str(n_calls))
    finally:
        dist_utils.destroy()


class MultiNodeTests(unittest.IsolatedAsyncioTestCase):
    def test_dist_env_helpers(self):
        with patch.dict(
            os.environ,
            {
                "RANK": "17",
                "WORLD_SIZE": "32",
                "LOCAL_RANK": "1",
                "LOCAL_WORLD_SIZE": "16",
                "GROUP_RANK": "1",
                "GROUP_WORLD_SIZE": "2",
            },
            clear=False,
        ):
            self.assertEqual(dist_utils.dist_info(), (17, 32, 1))
            self.assertEqual(dist_utils.local_world_size(), 16)
            self.assertEqual(dist_utils.node_rank(), 1)
            self.assertEqual(dist_utils.num_nodes(), 2)
            self.assertFalse(dist_utils.is_local_main())

        with patch.dict(
            os.environ,
            {"RANK": "16", "WORLD_SIZE": "32", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "16"},
            clear=True,
        ):
            self.assertEqual(dist_utils.node_rank(), 1)
            self.assertEqual(dist_utils.num_nodes(), 2)
            self.assertTrue(dist_utils.is_local_main())

    async def test_colocator_per_node_leader_phase_switch(self):
        # Node 1 leader (rank 16, local_rank 0) should sleep/wake its local engines.
        colo = object.__new__(Colocator)
        colo.rank = 16
        colo.local_rank = 0
        colo.phase = "sample"
        colo._sampler_sleep = AsyncMock()
        with patch.object(Colocator, "_gloo_barrier"):
            await colo.enter_train()
        colo._sampler_sleep.assert_awaited_once()
        self.assertEqual(colo.phase, "train")

        # Non-leader (rank 17, local_rank 1) should not call _sampler_sleep.
        colo2 = object.__new__(Colocator)
        colo2.rank = 17
        colo2.local_rank = 1
        colo2.phase = "sample"
        colo2._sampler_sleep = AsyncMock()
        with patch.object(Colocator, "_gloo_barrier"):
            await colo2.enter_train()
        colo2._sampler_sleep.assert_not_awaited()
        self.assertEqual(colo2.phase, "train")

    def test_simulated_two_node_per_node_sampling_and_global_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            init_file = str(Path(tmp) / "rdzv")
            ctx = mp.spawn(_two_node_rpc_worker, args=(init_file, tmp), nprocs=4, join=False)
            while not ctx.join(timeout=1):
                pass
            self.assertEqual((Path(tmp) / "node0.ok").read_text(), "4")
            self.assertEqual((Path(tmp) / "node1.ok").read_text(), "4")

    def test_swe10_multinode_parsing_and_commands(self):
        from script import swe10

        self.assertEqual(
            swe10.parse_nodes("10.0.134.70,10.0.134.82:9016", default_ssh_port=22),
            [("10.0.134.70", 22), ("10.0.134.82", 9016)],
        )
        args = swe10.parser().parse_args(
            swe10.normalize_key_values(
                [
                    "NODES=10.0.134.70,10.0.134.82:9016",
                    "TRAIN_GPUS=0,1,2,3,4,5,6,7",
                    "SAMPLER_GPUS=0,1,2,3,4,5,6,7",
                    "SAMPLER_DP=2",
                    "SOCKET_IFNAME=bond0",
                    "PORT=29650",
                ]
            )
        )
        mn = swe10.multinode_spec(args)
        self.assertEqual(mn["nnodes"], 2)
        self.assertEqual(mn["node_rank"], 0)
        self.assertEqual(mn["master_addr"], "10.0.134.70")
        self.assertEqual(mn["socket_ifname"], "bond0")

        run = Path("/tmp/test_mn_run")
        cmd0 = swe10.command(args, run, "train", node_rank=0)
        cmd1 = swe10.command(args, run, "train", node_rank=1)
        self.assertIn("arl.distributed_run", cmd0)
        self.assertIn("--nnodes=2", cmd0)
        self.assertIn("--node_rank=0", cmd0)
        self.assertIn("--node_rank=1", cmd1)
        self.assertIn("--master_addr=10.0.134.70", cmd1)
        self.assertIn("--master_port=29650", cmd1)

        env = swe10.runtime_env(args, train=True)
        self.assertEqual(env["GLOO_SOCKET_IFNAME"], "bond0")
        self.assertEqual(env["NCCL_SOCKET_IFNAME"], "bond0")
        self.assertEqual(env["TP_SOCKET_IFNAME"], "bond0")

    def test_swe10_nodesched_env_defaults(self):
        from script import swe10

        with patch.dict(
            os.environ,
            {
                "NODES": "",
                "NNODES": "2",
                "NODE_RANK": "1",
                "MASTER_ADDR": "10.0.134.87",
                "MASTER_PORT": "21612",
                "NCCL_SOCKET_IFNAME": "bond0",
                "GLOO_SOCKET_IFNAME": "bond0",
            },
            clear=False,
        ):
            args = swe10.parser().parse_args(
                swe10.normalize_key_values(
                    [
                        "TRAIN_GPUS=0,1,2,3,4,5,6,7",
                        "SAMPLER_GPUS=0,1,2,3,4,5,6,7",
                        "SAMPLER_DP=2",
                    ]
                )
            )
            mn = swe10.multinode_spec(args)
            self.assertEqual(mn["nnodes"], 2)
            self.assertEqual(mn["node_rank"], 1)
            self.assertEqual(mn["master_addr"], "10.0.134.87")
            self.assertEqual(mn["nodes"], [])
            self.assertEqual(args.port, 21612)
            cmd = swe10.command(args, Path("/tmp/test_ns_run"), "train")
            self.assertIn("--nnodes=2", cmd)
            self.assertIn("--node_rank=1", cmd)
            self.assertIn("--master_addr=10.0.134.87", cmd)
            self.assertIn("--master_port=21612", cmd)


if __name__ == "__main__":
    unittest.main()
