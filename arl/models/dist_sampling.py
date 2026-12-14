"""Distributed sampling client: all ranks funnel prompts to rank 0's shared engine.

Under the shared-sampler architecture (GPU_IMPROVEMENTS.md 改进②) only rank 0
holds the vLLM engine (TP over SAMPLER_GPUS). Sampling becomes an explicit
collective phase:

    every rank:  results = await client.sample_batch(requests)   # COLLECTIVE
                 - gloo gather(requests) -> rank 0
                 - rank 0: fan out k concurrent n=1 generates per request
                 - gloo scatter(results) -> every rank gets its own back

``sample_batch`` MUST be called by every rank each batch -- with an empty list
if the rank has no prompts -- exactly like ``compute_values``: the gather and
scatter are collectives, and a rank that skips them deadlocks the job.

Failed samples come back as ``None`` entries (callers already tolerate missing
group members, see ``ppo_loop``'s former ``_sample_k`` semantics).

``submit_and_poll`` is the non-blocking variant (ARMv2's async rollout)::

    every rank:  done = await client.submit_and_poll(new_requests, timeout)
                 - gloo gather(new requests) -> rank 0
                 - rank 0: ensure_future each one into a PERSISTENT in-flight table
                 - rank 0: wait up to `timeout`, then harvest whatever finished
                 - gloo scatter(finished) -> every rank gets its own back

The difference that matters is ``_run_requests``'s ``asyncio.gather``: it waits
for the SLOWEST sequence in the batch, so a batch costs max(), not mean(), and
every sequence in it is released at the same instant. vLLM underneath is already
continuous-batching -- that gather is a pure software barrier on top of it, and
it is what makes downstream (eval / RM) load arrive in bursts. ``submit_and_poll``
drops the barrier: a sequence is handed back on the first poll after it finishes,
and requests submitted in different waves coexist in the engine.

Both entry points share one engine and one gloo group, so each is its own
collective phase: every rank must agree on which one it is calling. They compose
across phases -- ARMv2 drives rollout with ``submit_and_poll`` and still runs its
held-out eval through ``sample_batch``; generations already in flight keep
decoding in the background while ``sample_batch`` awaits its own batch, and get
harvested by the next poll. ARM's synchronous PPO uses ``sample_batch`` only.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field, replace

from arl.models import types as tinker
from arl.utils import distributed as dist_utils

logger = logging.getLogger(__name__)


@dataclass
class SampleRequest:
    """One prompt's sampling job; picklable so it survives gather_object."""

    prompt_ids: list[int]
    num_samples: int  # = group_size; expanded rank-0-side into k concurrent n=1 calls
    max_tokens: int
    temperature: float
    stop: list | None = None
    top_p: float = 1.0
    top_k: int = -1
    seed: int | None = None
    extras: dict = field(default_factory=dict)
    # 思考预算 (见 tinker.SamplingParams / SamplingClient._sample_with_think_budget)。0 = 关。
    think_budget: int = 0
    think_force_ids: list[int] | None = None
    think_end_ids: list[int] | None = None


class DistributedSamplingClient:
    """rank 0 owns the real engine; every rank shares the collective interface.

    Also keeps ``sample_async`` (single-prompt, rank-0-only) so non-SPMD callers
    (single-process debugging) keep working unchanged.
    """

    def __init__(self, engine):
        self.engine = engine  # SamplingEngine on rank 0, None elsewhere
        rank, world_size, _ = dist_utils.dist_info()
        self._rank, self._world_size = rank, world_size
        if rank == 0 and engine is None and world_size > 1:
            raise ValueError("rank 0 must hold the sampling engine")
        # rank-0-side persistent in-flight table for submit_and_poll:
        #   (origin_rank, req_id) -> Task. Survives across calls -- that IS the
        #   feature: requests submitted in wave N may come back in wave N+3.
        self._inflight: dict[tuple[int, str], asyncio.Task] = {}
        self._affinity_namespace = uuid.uuid4().hex
        self._affinity_scope_seq = 0
        self._scope_affinities: dict[str, set[str]] = {}
        self._request_scopes: dict[tuple[int, str], str] = {}
        self._per_node_engines: bool | None = None

    def _sampling_collective_group(self):
        """Return ``(gloo_pg, leader_global_rank)`` for collective sampling calls.

        When every node's leader holds a local sampling engine (multi-node
        colocate), gather/scatter on the node-local Gloo subgroup so all nodes
        sample in parallel with zero cross-node payload transfer.
        """
        gloo = dist_utils.gloo_group()
        if self._per_node_engines is None:
            if dist_utils.num_nodes() <= 1:
                self._per_node_engines = False
            else:
                has_eng = dist_utils.all_gather_object(self.engine is not None, group=gloo)
                _, node_leader = dist_utils.node_gloo_group()
                leaders = dist_utils.all_gather_object(node_leader, group=gloo)
                self._per_node_engines = all(has_eng[l] for l in set(leaders))
        if self._per_node_engines:
            return dist_utils.node_gloo_group()
        return gloo, 0

    def begin_affinity_scope(self) -> str:
        # SPMD ranks call rollouts in the same order; each shares this sequence number.
        # The rank-0 client namespace + source rank also isolate multiple clients/ranks.
        self._affinity_scope_seq += 1
        return str(self._affinity_scope_seq)

    def _with_affinity(self, request: SampleRequest, origin: int) -> SampleRequest:
        key = request.extras.get('affinity_key')
        if key is None:
            return request
        key = f'{self._affinity_namespace}:{origin}:{key}'
        extras = {**request.extras, 'affinity_key': key}
        gkey = request.extras.get('affinity_group')
        if gkey is not None:
            # Intentionally omit ``origin`` so sibling trajectories of the same task
            # hosted on different ranks of the same node share one prefix-cache group.
            extras['affinity_group'] = f'{self._affinity_namespace}:grp:{gkey}'
        scope = request.extras.get('affinity_scope')
        if scope is not None:
            self._scope_affinities.setdefault(str(scope), set()).add(key)
        return replace(request, extras=extras)

    async def end_affinity_scope(self, scope: str) -> None:
        # No new collective: only rank 0 owns the shared pool. At normal completion
        # rollout already globally drained; on errors cancel only this scope's work.
        tasks = []
        for key, request_scope in list(self._request_scopes.items()):
            if request_scope == scope:
                self._request_scopes.pop(key)
                task = self._inflight.pop(key, None)
                if task is not None:
                    if not task.done():
                        task.cancel()
                    tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        from arl.models.sampling import MultiSamplingEngine
        keys = self._scope_affinities.pop(scope, set())
        if isinstance(self.engine, MultiSamplingEngine):
            for key in keys:
                self.engine.release_affinity(key)

    # ---- collective batch interface --------------------------------------- #
    async def sample_batch(
        self, requests: list[SampleRequest]
    ) -> list[list[tinker.SampledSequence | None]]:
        """COLLECTIVE. Returns, per request, ``num_samples`` sequences (None = failed).

        Every rank must call this in the same phase, empty list included.
        """
        if self._world_size <= 1:
            return await self._run_requests([self._with_affinity(r, 0) for r in requests])

        import torch.distributed as dist

        group, leader = self._sampling_collective_group()
        n_group = dist.get_world_size(group)
        gathered = [None] * n_group if self._rank == leader else None
        dist.gather_object(requests, gathered, dst=leader, group=group)
        if self._rank == leader:
            flat: list[SampleRequest] = [self._with_affinity(r, origin)
                for origin, per_rank in enumerate(gathered) for r in per_rank]
            flat_results = await self._run_requests(flat)
            # regroup by originating rank
            out: list[list] = []
            i = 0
            for per_rank in gathered:
                out.append(flat_results[i : i + len(per_rank)])
                i += len(per_rank)
        else:
            out = None
        recv = [None]
        dist.scatter_object_list(recv, out, src=leader, group=group)
        return recv[0]

    # ---- non-blocking batch interface (ARMv2 async rollout) ---------------- #
    async def submit_and_poll(
        self, requests: list[SampleRequest], timeout: float = 5.0,
        abort: list[str] | None = None,
    ) -> list[tuple[str, tinker.SampledSequence | None]]:
        """COLLECTIVE. Submit ``requests``, return whatever has FINISHED by now.

        ``abort``: req_ids (this rank's) whose in-flight generation should be
        cancelled -- the rank-0 task is cancelled, which vLLM's ``generate``
        turns into an engine-side abort (V1 catches CancelledError). Aborted ids
        never come back from a poll. Used by ppo_loop's over-provisioned groups
        (extra_samples) to stop the trajectories it decided not to keep.

        Returned pairs are ``(req_id, sequence)`` for this rank only; ``sequence``
        is None when that generation failed. The ids come back in completion
        order and generally belong to EARLIER calls -- callers must key on the id
        rather than on submission order.

        Every rank must call this in the same phase, empty list included: the
        gather and scatter are collectives.

        ``req_id`` must be set in ``SampleRequest.extras['req_id']`` and be unique
        per origin rank while in flight. ``num_samples`` must be 1 -- the k>1 fan
        out of ``sample_batch`` has no meaning once results are polled
        individually; callers that want k samples submit k requests.
        """
        for req in requests:
            if req.num_samples != 1:
                raise ValueError(
                    "submit_and_poll requires num_samples=1 (submit k requests "
                    f"for k samples); got {req.num_samples}"
                )
            if not req.extras.get("req_id"):
                raise ValueError("submit_and_poll requires extras['req_id']")

        aborts = [str(r) for r in (abort or [])]
        if self._world_size <= 1:
            self._abort(aborts, origin=0)
            self._start(requests, origin=0)
            return [(rid, seq) for _origin, rid, seq in await self._poll(timeout)]

        import torch.distributed as dist

        group, leader = self._sampling_collective_group()
        n_group = dist.get_world_size(group)
        gathered = [None] * n_group if self._rank == leader else None
        dist.gather_object((requests, aborts), gathered, dst=leader, group=group)
        if self._rank == leader:
            for origin, (per_rank, per_abort) in enumerate(gathered):
                self._abort(per_abort, origin=origin)
                self._start(per_rank, origin=origin)
            out: list[list] = [[] for _ in range(n_group)]
            for origin, rid, seq in await self._poll(timeout):
                out[origin].append((rid, seq))
        else:
            out = None
        recv = [None]
        dist.scatter_object_list(recv, out, src=leader, group=group)
        return recv[0]

    @property
    def n_inflight(self) -> int:
        """rank-0-side count of generations still running (0 on other ranks)."""
        return len(self._inflight)

    def _abort(self, rids: list[str], origin: int) -> None:
        """rank-0-side: cancel in-flight generations; popped first so ``_poll``
        never hands their (cancelled) tasks back."""
        for rid in rids:
            self._request_scopes.pop((origin, rid), None)
            task = self._inflight.pop((origin, rid), None)
            if task is not None and not task.done():
                task.cancel()

    def _start(self, requests: list[SampleRequest], origin: int) -> None:
        """rank-0-side: fire each request into the engine WITHOUT awaiting it."""
        for req in requests:
            key = (origin, str(req.extras["req_id"]))
            if key in self._inflight:
                logger.warning(f"duplicate req_id in flight, dropping: {key}")
                continue
            scope = req.extras.get('affinity_scope')
            if scope is not None:
                self._request_scopes[key] = str(scope)
            self._inflight[key] = asyncio.ensure_future(self._one(self._with_affinity(req, origin)))

    async def _poll(
        self, timeout: float
    ) -> list[tuple[int, str, tinker.SampledSequence | None]]:
        """rank-0-side: wait up to ``timeout``, then harvest everything done.

        Waiting for ALL_COMPLETED-or-timeout (rather than FIRST_COMPLETED) makes
        the caller's wave cadence a predictable ``timeout``: FIRST_COMPLETED would
        return after a few milliseconds at steady state and spin the outer loop --
        two gloo collectives, a metrics row and a wandb point per spin.
        """
        if self._inflight:
            await asyncio.wait(
                list(self._inflight.values()),
                timeout=timeout,
                return_when=asyncio.ALL_COMPLETED,
            )
        done = []
        for key, task in list(self._inflight.items()):
            if not task.done():
                continue
            del self._inflight[key]
            self._request_scopes.pop(key, None)
            origin, rid = key
            try:
                seq = task.result()
            except Exception as e:  # noqa: BLE001 -- lost samples are tolerated
                logger.warning(f"sample failed: {type(e).__name__}: {e}")
                seq = None
            done.append((origin, rid, seq))
        return done

    async def _one(self, req: SampleRequest) -> tinker.SampledSequence | None:
        try:
            sr = await self._sample_one(req)
            return sr.sequences[0]
        except Exception as e:  # noqa: BLE001 -- lost samples are tolerated
            logger.warning(f"sample failed: {type(e).__name__}: {e}")
            return None

    async def _run_requests(
        self, requests: list[SampleRequest]
    ) -> list[list[tinker.SampledSequence | None]]:
        """rank-0-side: k concurrent n=1 generates per request (engine batches them)."""
        tasks = [self._one(req) for req in requests for _ in range(req.num_samples)]
        flat = await asyncio.gather(*tasks)
        out, i = [], 0
        for req in requests:
            out.append(list(flat[i : i + req.num_samples]))
            i += req.num_samples
        return out

    async def _sample_one(self, req: SampleRequest) -> tinker.SampleResponse:
        from arl.models.sampling import SamplingClient

        return await SamplingClient(self.engine).sample_async(
            prompt=tinker.ModelInput.from_ints(req.prompt_ids),
            num_samples=1,
            sampling_params=tinker.SamplingParams(
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                stop=req.stop,
                top_p=req.top_p,
                top_k=req.top_k,
                seed=req.seed,
                affinity_key=req.extras.get('affinity_key'),
                affinity_group=req.extras.get('affinity_group'),
                think_budget=req.think_budget,
                think_force_ids=req.think_force_ids,
                think_end_ids=req.think_end_ids,
            ),
        )

    # ---- single-prompt passthrough (rank 0 / single-process only) ---------- #
    async def sample_async(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
    ) -> tinker.SampleResponse:
        if self.engine is None:
            raise RuntimeError(
                "sample_async needs the engine (rank 0); non-rank-0 callers must "
                "use the collective sample_batch()"
            )
        from arl.models.sampling import SamplingClient

        if sampling_params.affinity_key is not None:
            sampling_params = replace(sampling_params,
                affinity_key=f'{self._affinity_namespace}:0:{sampling_params.affinity_key}')
        return await SamplingClient(self.engine).sample_async(
            prompt=prompt, num_samples=num_samples, sampling_params=sampling_params
        )
