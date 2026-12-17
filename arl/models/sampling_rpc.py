"""Per-rollout async connections to the training job's shared sampler."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import secrets
import struct
from contextlib import asynccontextmanager

import numpy as np

from arl.algorithms.curriculum import RoundBudgetController, group_has_signal
from arl.algorithms.tail_extra import PrimaryCutoffController, TailExtraController
from arl.models.dist_sampling import SampleRequest
from arl.models.types import SampledSequence
from arl.utils import distributed as dist_utils

logger = logging.getLogger(__name__)
_SIZE = struct.Struct('!I')
_MAX_METADATA = 16 << 20
_MAX_ROUTING = 1 << 30
_KEY_SIZE = 32
_STREAM_LIMIT = 4 << 20
_CHUNK_BYTES = 4 << 20
_JSON_OFFLOAD_BYTES = 256 << 10
_SERVER_BACKLOG = 1024
_RPC_TIMEOUT = float(os.environ.get('KERNEL_RL_SAMPLER_RPC_TIMEOUT', '300'))
_RPC_RETRIES = max(0, int(os.environ.get('KERNEL_RL_SAMPLER_RPC_RETRIES', '3')))
_RPC_RETRY_BACKOFF = (0.5, 1.5, 3.0)
_BARRIER_POLL_SEC = max(0.05, float(os.environ.get('KERNEL_RL_BARRIER_POLL_SEC', '30')))


def _encode_json(value) -> bytes:
    return json.dumps(value, separators=(',', ':')).encode()


async def _read_metadata(reader):
    size, = _SIZE.unpack(await reader.readexactly(_SIZE.size))
    if size > _MAX_METADATA:
        raise ValueError('sampler metadata is too large')
    raw = await reader.readexactly(size)
    if size >= _JSON_OFFLOAD_BYTES:
        return await asyncio.to_thread(json.loads, raw)
    return json.loads(raw)


def _write_metadata(writer, value):
    payload = _encode_json(value)
    if len(payload) > _MAX_METADATA:
        raise ValueError('sampler metadata is too large')
    writer.write(_SIZE.pack(len(payload)))
    writer.write(payload)


async def _write_metadata_async(writer, value, *, offload: bool = False):
    payload = await asyncio.to_thread(_encode_json, value) if offload else _encode_json(value)
    if len(payload) > _MAX_METADATA:
        raise ValueError('sampler metadata is too large')
    writer.write(_SIZE.pack(len(payload)))
    for offset in range(0, len(payload), _CHUNK_BYTES):
        writer.write(memoryview(payload)[offset:offset + _CHUNK_BYTES])
        if len(payload) > _CHUNK_BYTES:
            await writer.drain()


async def _write_sequence(writer, sequence):
    if sequence is None:
        _write_metadata(writer, None)
        await writer.drain()
        return
    metadata = vars(sequence).copy()
    routing = metadata.pop('routed_experts')
    if routing is not None:
        if not routing.flags.c_contiguous:
            routing = await asyncio.to_thread(np.ascontiguousarray, routing)
        if routing.nbytes > _MAX_ROUTING:
            raise ValueError('sampler router trace is too large')
        metadata['routing'] = [routing.dtype.str, routing.shape, routing.nbytes]
    offload_meta = len(metadata.get('tokens') or ()) >= 8192
    await _write_metadata_async(writer, metadata, offload=offload_meta)
    await writer.drain()
    if routing is not None and routing.nbytes:
        view = memoryview(routing).cast('B')
        for offset in range(0, routing.nbytes, _CHUNK_BYTES):
            writer.write(view[offset:offset + _CHUNK_BYTES])
            await writer.drain()


async def _read_sequence(reader):
    metadata = await _read_metadata(reader)
    if metadata is None:
        return None
    routing = metadata.pop('routing', None)
    sequence = SampledSequence(**metadata)
    if routing is not None:
        dtype, shape, size = routing
        dtype = np.dtype(dtype)
        if dtype.type not in (np.uint8, np.int16) or not 0 <= size <= _MAX_ROUTING:
            raise ValueError('invalid sampler router trace')
        buffer = bytearray(size)
        mv = memoryview(buffer)
        offset = 0
        while offset < size:
            chunk_len = min(_CHUNK_BYTES, size - offset)
            chunk = await reader.readexactly(chunk_len)
            mv[offset:offset + chunk_len] = chunk
            offset += chunk_len
        sequence.routed_experts = np.frombuffer(buffer, dtype=dtype).reshape(shape)
    return sequence


class _GroupSelection:
    """Rank 0 RPC coordinator for oversample selection + ``RoundBudgetController``."""

    def __init__(
        self,
        group_size: int,
        total: int,
        sharded: bool,
        *,
        early_stop_on_pass: bool = False,
        meta_rounds: int = 1,
        target_rounds: int = 0,
        max_active_groups: int = 0,
        total_tasks: int = 0,
        max_refills_per_slot: int = 1,
        filter_zero_signal: bool = True,
        filter_r0_all_pass: bool = True,
        filter_all_fail: bool = True,
        tail_extra_enabled: bool = False,
        tail_extra_primary_count: int = 0,
        tail_extra_max_groups_per_node: int = 1,
        tail_extra_off_policy: bool = True,
        tail_extra_max_extra_groups: int = 0,
        tail_extra_resumed_caps: dict[int, int] | None = None,
        tail_extra_resumed_owners: dict[int, int] | None = None,
        tail_extra_resumed_node_counts: dict[int, dict[int, int]] | None = None,
        tail_cutoff_min_completed_ratio: float = 0.0,
        tail_cutoff_grace_sec: float = 0.0,
        tail_cutoff_max_wall_sec: float = 0.0,
        rank_to_node: dict[int, int] | None = None,
        world_size: int = 1,
    ):
        self.group_size = group_size
        self.total = total
        self.sharded = sharded
        self.early_stop_on_pass = bool(early_stop_on_pass)
        self.tail_extra_enabled = bool(tail_extra_enabled)
        self._tail_extra_opts = (
            dict(
                primary_count=int(tail_extra_primary_count),
                total_tasks=int(total_tasks),
                max_groups_per_node=int(tail_extra_max_groups_per_node),
                off_policy=bool(tail_extra_off_policy),
                max_extra_groups=int(tail_extra_max_extra_groups),
                resumed_owner_nodes=dict(tail_extra_resumed_owners or {}),
                resumed_node_counts=dict(tail_extra_resumed_node_counts or {}),
            )
            if self.tail_extra_enabled
            else None
        )
        budget_total_tasks = (
            int(tail_extra_primary_count) if self.tail_extra_enabled else int(total_tasks)
        )
        self.budget = RoundBudgetController(
            group_size=group_size,
            meta_rounds=meta_rounds,
            early_stop_on_pass=early_stop_on_pass,
            target_rounds=target_rounds,
            max_active_groups=max_active_groups,
            total_tasks=budget_total_tasks,
            max_refills_per_slot=max_refills_per_slot,
            filter_zero_signal=filter_zero_signal,
            filter_r0_all_pass=filter_r0_all_pass,
            filter_all_fail=filter_all_fail,
        )
        self.filter_r0_all_pass = bool(filter_r0_all_pass)
        self.filter_all_fail = bool(filter_all_fail)
        if tail_extra_resumed_caps:
            for gi, cap in tail_extra_resumed_caps.items():
                if cap is not None:
                    self.budget.record_pass(int(gi), int(cap))
        self.groups: dict = {}
        self.failed = False
        self.admit_waiters: dict[int, asyncio.Future] = {}
        self.extra_waiters: dict[tuple[int, int], asyncio.Future] = {}
        self._timers: list[asyncio.TimerHandle] = []
        self._wall_timer_started = False
        cutoff = PrimaryCutoffController(
            initial_admitted=self.budget.initial_admitted,
            min_completed_ratio=float(tail_cutoff_min_completed_ratio),
            grace_sec=float(tail_cutoff_grace_sec),
            max_wall_sec=float(tail_cutoff_max_wall_sec),
            require_signal=bool(filter_zero_signal and early_stop_on_pass),
        )
        self.primary_cutoff: PrimaryCutoffController | None = cutoff if cutoff.enabled else None
        self.tail_extra: TailExtraController | None = None
        if self.tail_extra_enabled:
            self.set_rank_topology(rank_to_node, world_size)

    def close(self) -> None:
        for h in self._timers:
            h.cancel()
        self._timers.clear()

    def set_rank_topology(
        self, rank_to_node: dict[int, int] | None, world_size: int
    ) -> None:
        if not self.tail_extra_enabled or self._tail_extra_opts is None:
            return
        self.tail_extra = TailExtraController(
            primary_count=self._tail_extra_opts["primary_count"],
            total_tasks=self._tail_extra_opts["total_tasks"],
            n_per=self.total,
            world_size=world_size,
            rank_to_node=rank_to_node,
            sharded=self.sharded,
            max_groups_per_node=self._tail_extra_opts["max_groups_per_node"],
            off_policy=self._tail_extra_opts["off_policy"],
            max_extra_groups=self._tail_extra_opts["max_extra_groups"],
            resumed_owner_nodes=self._tail_extra_opts["resumed_owner_nodes"],
            resumed_node_counts=self._tail_extra_opts["resumed_node_counts"],
        )
        for gi in range(self.budget.initial_admitted):
            self.tail_extra.register_primary_group(gi)
        if self.budget.initial_admitted == 0:
            self.tail_extra.finish_primary()

    @property
    def group_caps(self) -> dict:
        return self.budget.group_caps

    @property
    def admitted_count(self) -> int:
        return self.budget.admitted_count

    @property
    def active_groups(self) -> set:
        return self.budget.active_groups

    @property
    def cancelled_groups(self) -> set:
        return self.budget.cancelled_groups

    @property
    def completed_rounds(self) -> int:
        return self.budget.effective_completed_rounds

    @property
    def completed_groups(self) -> int:
        return self.budget.completed_groups

    @property
    def budget_reached(self) -> bool:
        return self.budget.budget_reached

    @property
    def admission_closed(self) -> bool:
        return self.budget.admission_closed

    def _ensure_group(self, key):
        if key not in self.groups:
            self.groups[key] = asyncio.get_running_loop().create_future(), set(), []
        return self.groups[key]

    def _update_cap(self, key, passed_round: int) -> int | None:
        return self.budget.record_pass(key, passed_round)

    def _flush_closed_waiters(self) -> None:
        payload = {'group': None, 'budget_reached': self.budget.budget_reached}
        for idx in list(self.admit_waiters):
            if self.budget.budget_reached or idx >= self.budget.admitted_count:
                fut = self.admit_waiters.pop(idx)
                if not fut.done():
                    fut.set_result(payload)

    def _notify_tail_dispatched(self, dispatched: list[tuple[int, int]]) -> None:
        if self.tail_extra is None or not dispatched:
            return
        for nid, gi in dispatched:
            seq = len(self.tail_extra.node_dispatch_log.get(nid, ())) - 1
            fut = self.extra_waiters.pop((nid, seq), None)
            if fut is not None and not fut.done():
                fut.set_result({
                    'group': gi,
                    'owner_node': nid,
                    'seq': seq + 1,
                    'primary_done': False,
                })

    def _notify_tail_interrupted(self, interrupted: list[int]) -> None:
        if self.tail_extra is None:
            return
        reason = self.tail_extra.interrupt_reason()
        for gi in interrupted:
            decision, _, _ = self._ensure_group(gi)
            if not decision.done():
                decision.set_result({'keep': [], 'reason': reason})
        if self.tail_extra.primary_done:
            payload = {'group': None, 'primary_done': True}
            for wkey in list(self.extra_waiters):
                fut = self.extra_waiters.pop(wkey)
                if not fut.done():
                    fut.set_result(payload)

    def _ensure_wall_timer(self) -> None:
        if (
            self.primary_cutoff is None
            or self._wall_timer_started
            or self.primary_cutoff.max_wall_sec <= 0.0
            or self.primary_cutoff.fired
        ):
            return
        self._wall_timer_started = True
        loop = asyncio.get_running_loop()
        self._timers.append(
            loop.call_later(self.primary_cutoff.max_wall_sec, self._on_wall_timeout)
        )

    def _on_wall_timeout(self) -> None:
        if self.failed or self.primary_cutoff is None:
            return
        if self.primary_cutoff.on_wall_timeout() == "fire_now":
            self._fire_primary_cutoff()

    def _fire_primary_cutoff(self) -> None:
        if self.failed or self.primary_cutoff is None or self.primary_cutoff.fired:
            return
        frozen = self.primary_cutoff.fire()
        self.close()
        self.budget.admission_closed = True
        self._flush_closed_waiters()
        for gi in frozen:
            self.budget.active_groups.discard(gi)
            if self.sharded:
                decision, _, _ = self._ensure_group(gi)
                if not decision.done():
                    decision.set_result({'keep': [], 'reason': 'tail_cutoff_freeze'})
            else:
                matched = False
                for gkey, (decision, _, _) in list(self.groups.items()):
                    if gkey == gi or (isinstance(gkey, tuple) and len(gkey) == 2 and gkey[1] == gi):
                        matched = True
                        if not decision.done():
                            decision.set_result({'keep': [], 'reason': 'tail_cutoff_freeze'})
                if not matched:
                    decision, _, _ = self._ensure_group((0, gi))
                    if not decision.done():
                        decision.set_result({'keep': [], 'reason': 'tail_cutoff_freeze'})
        if self.tail_extra is not None:
            interrupted = self.tail_extra.finish_primary()
            self._notify_tail_interrupted(interrupted)

    def _on_group_decided(self, key, kept_winners: list[tuple[int, int, int | None, float | None]]) -> None:
        if (
            self.tail_extra is not None
            and isinstance(key, int)
            and self.tail_extra.is_extra_group(key)
        ):
            dispatched = self.tail_extra.on_extra_group_completed(key)
            self._notify_tail_dispatched(dispatched)
            return
        newly_admitted, newly_cancelled = self.budget.on_group_completed(key, kept_winners)
        for gi in newly_admitted:
            fut = self.admit_waiters.pop(gi, None)
            if fut is not None and not fut.done():
                fut.set_result({'group': gi, 'budget_reached': False})
        for gi in newly_cancelled:
            decision, _, _ = self._ensure_group(gi)
            if not decision.done():
                decision.set_result({'keep': [], 'reason': 'refill_budget_reached'})
        if self.budget.admission_closed:
            self._flush_closed_waiters()
        if self.primary_cutoff is not None:
            gi_int = int(key) if isinstance(key, int) else int(key[1])
            pass_rounds = [pr for _, _, pr, _ in kept_winners if pr is not None]
            rewards = [rw for _, _, _, rw in kept_winners if rw is not None]
            has_sig = group_has_signal(
                rewards,
                n_valid=len(kept_winners),
                pass_rounds=pass_rounds,
                first_pass_round=self.budget.get_cap(key),
                filter_r0_all_pass=self.filter_r0_all_pass,
                filter_all_fail=self.filter_all_fail,
            )
            action = self.primary_cutoff.on_group_completed(
                gi_int,
                has_signal=has_sig,
                newly_admitted=newly_admitted,
                newly_cancelled=newly_cancelled,
            )
            if action == "arm_grace":
                self.budget.admission_closed = True
                self._flush_closed_waiters()
                loop = asyncio.get_running_loop()
                self._timers.append(
                    loop.call_later(self.primary_cutoff.grace_sec, self._fire_primary_cutoff)
                )
            elif action == "fire_now":
                self._fire_primary_cutoff()
                return
            elif not self.primary_cutoff.active_primary:
                self.close()
        if self.tail_extra is not None and isinstance(key, int):
            dispatched, interrupted = self.tail_extra.on_primary_group_finished(
                key,
                newly_admitted=newly_admitted,
                newly_cancelled=newly_cancelled,
                admission_closed=self.budget.admission_closed,
            )
            self._notify_tail_dispatched(dispatched)
            self._notify_tail_interrupted(interrupted)

    def summary(self, origin: int = 0) -> dict:
        out = self.budget.summary(sharded=self.sharded, origin=origin)
        if self.tail_extra is not None:
            out.update(self.tail_extra.summary())
        if self.primary_cutoff is not None:
            out.update(self.primary_cutoff.summary())
        return out

    async def dispatch(self, operation, fields, origin):
        if operation == 'abort':
            self.failed = True
            self.close()
            for decision, _, _ in self.groups.values():
                if not decision.done():
                    decision.set_result({'failed': True})
            for fut in self.admit_waiters.values():
                if not fut.done():
                    fut.set_result({'failed': True})
            for fut in self.extra_waiters.values():
                if not fut.done():
                    fut.set_result({'failed': True})
            return None

        self._ensure_wall_timer()

        if operation == 'summary':
            return self.summary(origin)

        if operation == 'wait_extra':
            node_id = int(fields[0])
            seq = int(fields[1])
            if self.failed:
                return {'failed': True}
            if self.tail_extra is None:
                return {'group': None, 'primary_done': True}
            self._notify_tail_dispatched(self.tail_extra.maybe_dispatch_extra())
            log = self.tail_extra.node_dispatch_log.get(node_id, [])
            if seq < len(log):
                return {
                    'group': log[seq],
                    'owner_node': node_id,
                    'seq': seq + 1,
                    'primary_done': False,
                }
            if self.tail_extra.primary_done:
                return {'group': None, 'primary_done': True}
            wkey = (node_id, seq)
            fut = self.extra_waiters.get(wkey)
            if fut is None:
                fut = asyncio.get_running_loop().create_future()
                self.extra_waiters[wkey] = fut
            return await asyncio.shield(fut)

        if operation == 'wait_admit':
            next_gi = int(fields[0])
            if self.failed:
                return {'failed': True}
            if self.budget.budget_reached:
                return {'group': None, 'budget_reached': True}
            if next_gi < self.budget.admitted_count:
                return {'group': next_gi, 'budget_reached': False}
            if self.budget.admission_closed:
                return {'group': None, 'budget_reached': False}
            fut = self.admit_waiters.get(next_gi)
            if fut is None:
                fut = asyncio.get_running_loop().create_future()
                self.admit_waiters[next_gi] = fut
            return await asyncio.shield(fut)

        group, *outcome = fields
        is_extra = (
            self.tail_extra is not None
            and isinstance(group, int)
            and self.tail_extra.is_extra_group(group)
        )
        key = group if (self.sharded or is_extra) else (origin, group)

        if operation == 'get_cap':
            return self.budget.get_cap(key)

        if operation == 'report_pass':
            if not self.early_stop_on_pass:
                return None
            passed_round = int(outcome[0])
            entry = self.groups.get(key)
            if entry is None or not entry[0].done():
                return self.budget.record_pass(key, passed_round)
            return self.budget.get_cap(key)

        decision, finished, winners = self._ensure_group(key)
        if self.failed and not decision.done():
            decision.set_result({'failed': True})
        if operation == 'wait':
            # Disconnecting a subscriber must not cancel the shared decision.
            return await asyncio.shield(decision)
        if operation != 'complete':
            raise ValueError(f'unknown rollout selection operation: {operation}')
        tid, eligible = outcome[0], bool(outcome[1])
        rounds_completed = int(outcome[2]) if len(outcome) > 2 else 1
        passed_round = outcome[3] if len(outcome) > 3 else None
        if passed_round is not None:
            passed_round = int(passed_round)
        reward = float(outcome[4]) if len(outcome) > 4 and outcome[4] is not None else None
        if not decision.done() and tid not in finished:
            finished.add(tid)
            if eligible:
                if self.early_stop_on_pass and passed_round is not None:
                    self.budget.record_pass(key, passed_round)
                winners.append((tid, rounds_completed, passed_round, reward))
            if len(winners) == self.group_size:
                keep = [w[0] for w in winners] if self.total > self.group_size else None
                decision.set_result({'keep': keep})
                self._on_group_decided(key, winners)
            elif len(finished) == self.total:
                decision.set_result({'keep': None})
                self._on_group_decided(key, winners)
            elif self.tail_extra is not None and not is_extra and isinstance(group, int):
                dispatched = self.tail_extra.on_primary_traj_completed(group, origin)
                self._notify_tail_dispatched(dispatched)
        return None


class _RolloutBarrier:
    """Rank-0 async RPC drain barrier so long-tail rollouts never trip Gloo's recv timeout."""

    def __init__(self, world_size: int, *, on_done=None):
        self.world_size = max(1, int(world_size))
        self.arrived: dict[int, bool] = {}
        self._done = asyncio.Event()
        self._on_done = on_done

    async def poll(self, origin: int, had_error: bool, wait_sec: float = _BARRIER_POLL_SEC) -> dict:
        self.arrived[int(origin)] = bool(had_error)
        if len(self.arrived) >= self.world_size and not self._done.is_set():
            if self._on_done is not None:
                self._on_done()
            self._done.set()
        if not self._done.is_set() and wait_sec > 0:
            try:
                await asyncio.wait_for(self._done.wait(), timeout=float(wait_sec))
            except asyncio.TimeoutError:
                pass
        done = self._done.is_set()
        return {
            'done': done,
            'any_failed': any(self.arrived.values()) if done else False,
        }


async def _serve(reader, writer, key, sample, selection, world_size, barrier=None):
    async def read_request():
        if not hmac.compare_digest(await reader.readexactly(_KEY_SIZE), key):
            raise ValueError('invalid sampler access key')
        origin, operation, fields = await _read_metadata(reader)
        if not isinstance(origin, int) or not 0 <= origin < world_size:
            raise ValueError('invalid sampler origin rank')
        return origin, operation, fields

    tasks = []
    try:
        origin, operation, fields = await asyncio.wait_for(read_request(), timeout=_RPC_TIMEOUT)
        if operation == 'sample':
            request = SampleRequest(**fields)
            if request.num_samples != 1:
                raise ValueError('async rollout requests require one sample')
            work = sample(request, origin)
        elif operation == 'barrier_poll' and barrier is not None:
            had_error = bool(fields[0]) if fields else False
            wait_sec = float(fields[1]) if len(fields) > 1 else _BARRIER_POLL_SEC
            work = barrier.poll(origin, had_error, wait_sec)
        elif selection is not None:
            work = selection.dispatch(operation, fields, origin)
        else:
            raise ValueError('group selection is disabled for this rollout')
        response = asyncio.create_task(work)
        disconnected = asyncio.create_task(reader.read(1))
        tasks = [response, disconnected]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if disconnected not in done:
            if operation == 'sample':
                await _write_sequence(writer, response.result())
            else:
                _write_metadata(writer, response.result())
                await writer.drain()
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    except Exception:
        logger.exception('sampler connection failed')
    finally:
        writer.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def _request(address, key, rank, operation, fields):
    for attempt in range(_RPC_RETRIES + 1):
        writer = None
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(*address, limit=_STREAM_LIMIT),
                timeout=_RPC_TIMEOUT,
            )
            writer.write(key)
            offload_req = operation == 'sample' and len(fields.get('prompt_ids') or ()) >= 16384
            await _write_metadata_async(writer, [rank, operation, fields], offload=offload_req)
            await writer.drain()
            if operation == 'sample':
                return await _read_sequence(reader)
            return await _read_metadata(reader)
        except (ConnectionError, asyncio.IncompleteReadError, TimeoutError) as exc:
            if attempt >= _RPC_RETRIES:
                raise
            delay = _RPC_RETRY_BACKOFF[min(attempt, len(_RPC_RETRY_BACKOFF) - 1)]
            logger.warning(
                'sampler RPC %s on rank %d failed (%s: %s); retrying in %.1fs (%d/%d)',
                operation, rank, type(exc).__name__, exc, delay, attempt + 1, _RPC_RETRIES,
            )
            await asyncio.sleep(delay)
        finally:
            if writer is not None:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()


@asynccontextmanager
async def rollout_sampler(
    client,
    *,
    selection_options=None,
    rollout_options=None,
    summary_out: dict | None = None,
):
    """Exchange the sampler address once, then keep serving until every rank drains.

    When ``summary_out`` is provided alongside ``selection_options``, it is populated
    with the final post-barrier ``_GroupSelection.summary`` snapshot so every rank
    observes identical cutoff/cancellation/extra-group state even if some ranks finish
    all their local trajectories before a cutoff timer fires on rank 0.
    """
    rank, world_size, _ = dist_utils.dist_info()

    async def sample(request, origin=rank):
        return await client._one(client._with_affinity(request, origin))

    selection = (_GroupSelection(*selection_options, **(rollout_options or {}))
                 if rank == 0 and selection_options is not None else None)
    barrier = (
        _RolloutBarrier(world_size, on_done=selection.close if selection is not None else None)
        if rank == 0
        else None
    )

    async def select(operation, *fields):
        return await selection.dispatch(operation, fields, rank)

    if world_size == 1:
        try:
            yield sample, select
            if selection is not None:
                selection.close()
                if summary_out is not None:
                    summary_out.clear()
                    summary_out.update(selection.summary(0))
        finally:
            if selection is not None:
                selection.close()
        return

    group = dist_utils.gloo_group()
    my_node = dist_utils.node_rank()
    has_engine = getattr(client, 'engine', None) is not None
    # Rank 0 always runs the coordinator server (global _GroupSelection + node 0 sampling).
    # In multi-node colocate mode, every other node's leader (LOCAL_RANK == 0) also runs a
    # local loopback server so sampling (and large routed_experts payloads) stay on-node.
    is_server = rank == 0 or has_engine
    server = None
    handlers = {}
    endpoint = None
    startup_error = None
    if is_server:
        key = secrets.token_bytes(_KEY_SIZE)

        def connected(reader, writer):
            task = asyncio.create_task(
                _serve(reader, writer, key, sample, selection, world_size, barrier=barrier)
            )
            handlers[task] = writer
            task.add_done_callback(handlers.pop)

        host = os.environ.get('MASTER_ADDR', '127.0.0.1') if rank == 0 else '127.0.0.1'
        try:
            server = await asyncio.start_server(
                connected, host, 0, limit=_STREAM_LIMIT, backlog=_SERVER_BACKLOG,
            )
            address = server.sockets[0].getsockname()[:2]
            endpoint = address, key
        except OSError as exc:
            startup_error = str(exc)

    try:
        gathered = await asyncio.to_thread(
            dist_utils.all_gather_object, (my_node, endpoint, startup_error), group=group)
        for r_idx, (_, _, err) in enumerate(gathered):
            if err is not None:
                raise RuntimeError(f'could not start async rollout sampler on rank {r_idx}: {err}')
        if selection is not None:
            rank_to_node = {r_idx: int(row[0]) for r_idx, row in enumerate(gathered)}
            selection.set_rank_topology(rank_to_node, world_size)
        select_endpoint = gathered[0][1]
        node_endpoints = {nid: ep for nid, ep, _ in gathered if ep is not None}
        sample_endpoint = node_endpoints.get(my_node, select_endpoint)

        async def remote_sample(request):
            address, key = sample_endpoint
            return await _request(address, key, rank, 'sample', vars(request))

        async def remote_select(operation, *fields):
            address, key = select_endpoint
            return await _request(address, key, rank, operation, fields)

        error = None
        try:
            sample_fn = sample if has_engine else remote_sample
            select_fn = select if rank == 0 else remote_select
            yield sample_fn, select_fn
        except Exception as exc:
            error = exc
            logger.exception('async rollout failed on rank %d; waiting for other ranks at barrier', rank)
        # Wait for all ranks via lightweight Rank-0 long-poll RPCs BEFORE entering the
        # Gloo collective so ranks finishing early never trip Gloo's recv timeout during
        # long-tail rollouts, while keeping each node leader's asyncio loop alive to serve
        # local vLLM generations.
        while True:
            if rank == 0:
                bstate = await barrier.poll(rank, error is not None, wait_sec=_BARRIER_POLL_SEC)
            else:
                bstate = await remote_select('barrier_poll', error is not None, _BARRIER_POLL_SEC)
            if bstate.get('done'):
                break
        final_summary = None
        if rank == 0 and selection is not None:
            selection.close()
            if summary_out is not None:
                final_summary = (
                    ('shared', selection.summary(0))
                    if selection.sharded
                    else ('per_rank', [selection.summary(r) for r in range(world_size)])
                )
        gathered_exit = await asyncio.to_thread(
            dist_utils.all_gather_object, (error is not None, final_summary), group=group
        )
        failures = [row[0] for row in gathered_exit]
        if error is not None:
            raise error
        if any(failures):
            raise RuntimeError('async rollout failed on another rank')
        if summary_out is not None:
            packed = gathered_exit[0][1]
            if packed is not None:
                mode, data = packed
                summary_out.clear()
                summary_out.update(data if mode == 'shared' else data[rank])
    finally:
        if selection is not None:
            selection.close()
        if server is not None:
            server.close()
            active = handlers.copy()
            for task, writer in active.items():
                writer.close()
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
            await server.wait_closed()
