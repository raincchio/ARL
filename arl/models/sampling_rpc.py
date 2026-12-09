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

from arl.algorithms.curriculum import RoundBudgetController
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
    ):
        self.group_size = group_size
        self.total = total
        self.sharded = sharded
        self.early_stop_on_pass = bool(early_stop_on_pass)
        self.budget = RoundBudgetController(
            group_size=group_size,
            meta_rounds=meta_rounds,
            early_stop_on_pass=early_stop_on_pass,
            target_rounds=target_rounds,
            max_active_groups=max_active_groups,
            total_tasks=total_tasks,
            max_refills_per_slot=max_refills_per_slot,
            filter_zero_signal=filter_zero_signal,
        )
        self.groups: dict = {}
        self.failed = False
        self.admit_waiters: dict[int, asyncio.Future] = {}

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

    def _on_group_decided(self, key, kept_winners: list[tuple[int, int, int | None, float | None]]) -> None:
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

    def summary(self, origin: int = 0) -> dict:
        return self.budget.summary(sharded=self.sharded, origin=origin)

    async def dispatch(self, operation, fields, origin):
        if operation == 'abort':
            self.failed = True
            for decision, _, _ in self.groups.values():
                if not decision.done():
                    decision.set_result({'failed': True})
            for fut in self.admit_waiters.values():
                if not fut.done():
                    fut.set_result({'failed': True})
            return None

        if operation == 'summary':
            return self.summary(origin)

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
        key = group if self.sharded else (origin, group)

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
        return None


async def _serve(reader, writer, key, sample, selection, world_size):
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
async def rollout_sampler(client, *, selection_options=None, rollout_options=None):
    """Exchange the sampler address once, then keep serving until every rank drains."""
    rank, world_size, _ = dist_utils.dist_info()

    async def sample(request, origin=rank):
        return await client._one(client._with_affinity(request, origin))

    selection = (_GroupSelection(*selection_options, **(rollout_options or {}))
                 if rank == 0 and selection_options is not None else None)

    async def select(operation, *fields):
        return await selection.dispatch(operation, fields, rank)

    if world_size == 1:
        yield sample, select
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
            task = asyncio.create_task(_serve(reader, writer, key, sample, selection, world_size))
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
        # A locally finished rank must keep its event loop running here. Any node
        # sampler leader may still be generating replies for ranks whose trajectories
        # are longer.
        failures = await asyncio.to_thread(dist_utils.all_gather_object, error is not None, group=group)
        if error is not None:
            raise error
        if any(failures):
            raise RuntimeError('async rollout failed on another rank')
    finally:
        if server is not None:
            server.close()
            active = handlers.copy()
            for task, writer in active.items():
                writer.close()
                task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
            await server.wait_closed()
