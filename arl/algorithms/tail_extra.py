"""Multi-node tail-wait extra rollout scheduling and round-boundary carry-over.

When multi-node synchronous RL suffers from uneven long-tail trajectories across
nodes, nodes that finish their primary trajectories early sit idle while waiting
for straggler nodes. This module implements a clean, feature-flagged controller
that lets idle nodes pull extra whole-task groups locally (zero cross-node
sampling traffic) and either:

  * **On-policy mode** (``off_policy=False``): completed extra groups join the
    current step's training batch; in-progress extra groups are aborted and
    re-queued as soon as the primary batch finishes.
  * **Off-policy carry-over mode** (``off_policy=True``, default when enabled):
    completed extra groups are buffered in ``ready_buffer`` for the next step
    (keeping per-step ``batch_size`` fixed and training load balanced), while
    in-progress multi-round extra groups freeze cleanly at their latest
    completed round boundary (zero container keepalive!) and resume at top
    priority on the next step with ``staleness <= max_staleness``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from arl.algorithms.curriculum import GroupOutcome


def node_local_siblings(
    gi: int,
    n_per: int,
    local_rank: int,
    node_world_size: int,
) -> list[int]:
    """Deterministically assign all ``n_per`` siblings of extra group ``gi`` within one node.

    Rotates starting local rank by ``(gi * n_per) % node_world_size`` so
    consecutive extra groups spread container/CPU load evenly across all ranks
    on the idle node.
    """
    n_local = max(1, int(node_world_size))
    if not (0 <= local_rank < n_local):
        return []
    offset = (int(gi) * int(n_per)) % n_local
    return [j for j in range(int(n_per)) if (offset + j) % n_local == local_rank]


def primary_counts_per_node(
    gi: int,
    n_per: int,
    world_size: int,
    rank_to_node: dict[int, int],
    *,
    sharded: bool = True,
    owner_node: int | None = None,
    node_counts: dict[int, int] | None = None,
) -> dict[int, int]:
    """Return ``{node_id: num_trajs}`` owned by each node for primary group ``gi``."""
    if node_counts:
        return {int(nid): int(cnt) for nid, cnt in node_counts.items() if int(cnt) > 0}
    counts: dict[int, int] = {}
    if owner_node is not None and int(owner_node) >= 0:
        counts[int(owner_node)] = int(n_per)
        return counts
    if not sharded or world_size <= 1:
        nid = int(rank_to_node.get(0, 0))
        counts[nid] = int(n_per)
        return counts
    from arl.agent.rollout import slot_owner_rank

    unique_nodes = sorted({int(rank_to_node.get(r, 0)) for r in range(world_size)})
    n_nodes = len(unique_nodes)
    if n_nodes > 1 and world_size % n_nodes == 0:
        local_world = world_size // n_nodes
        contiguous = all(
            int(rank_to_node.get(r, 0)) == unique_nodes[r // local_world]
            for r in range(world_size)
        )
        eff_nodes = n_nodes if contiguous else 1
    else:
        eff_nodes = 1
    base = int(gi) * int(n_per)
    for j in range(int(n_per)):
        owner_rank = slot_owner_rank(base + j, world_size, eff_nodes)
        nid = int(rank_to_node.get(owner_rank, 0))
        counts[nid] = counts.get(nid, 0) + 1
    return counts


@dataclass
class TrajCarryOver:
    """Frozen per-trajectory state at a completed round boundary (or completed episode)."""

    sibling: int
    tid: int
    task_key: str
    completed: bool
    dropped: str = ""
    infra: bool = False
    reward: float = 0.0
    format_reward: float = 0.0
    think_tokens: int = 0
    think_cost: float = 0.0
    n_think_forced: int = 0
    n_truncated: int = 0
    n_masked: int = 0
    n_appended: int = 0
    n_rerendered: int = 0
    trimmed_rounds: int = 0
    turns: int = 0
    transitions: list = field(default_factory=list)
    resp_lens: list[int] = field(default_factory=list)
    prompt_lens: list[int] = field(default_factory=list)
    turn_metrics: list[dict] = field(default_factory=list)
    turn_log: list[dict] = field(default_factory=list)
    turn_round_info: list[tuple] = field(default_factory=list)
    turn_neg_lp: list[tuple[float, int]] = field(default_factory=list)
    episode_metrics: dict = field(default_factory=dict)
    first_pass_round: int | None = None
    rounds_completed: int = 0
    env_checkpoint: dict[str, Any] | None = None
    env_summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class SuspendedGroup:
    """One partially-completed extra or straggler task group carried over across a policy update.

    ``owner_node >= 0`` indicates a node-local extra group owned exclusively by
    that node; ``owner_node == -1`` indicates a globally-sharded primary
    straggler whose ``local_siblings`` / ``local_trajs`` reside on their
    original global ranks.
    """

    task_idx: int
    task_key: str
    owner_node: int
    origin_step: int
    group_cap: int | None = None
    local_trajs: dict[int, TrajCarryOver] = field(default_factory=dict)
    local_siblings: list[int] = field(default_factory=list)
    node_counts: dict[int, int] | None = None


@dataclass
class ReadyExtraGroup:
    """One fully-completed extra task group buffered for the next training step."""

    task_idx: int
    task_key: str
    owner_node: int
    origin_step: int
    group_cap: int | None
    outcome: GroupOutcome
    local_datums: list = field(default_factory=list)
    local_returns: list[float] = field(default_factory=list)
    local_units: list[tuple] = field(default_factory=list)
    local_correctness: list[bool | None] = field(default_factory=list)
    local_n_trajs: int = 0
    local_completed_rounds: int = 0
    local_trimmed_rounds: int = 0
    local_format_reward_sum: float = 0.0


class TailExtraController:
    """Pure coordinator state machine for node-local extra task dispatch during tail wait.

    Tracks remaining primary trajectories per node. Whenever a node finishes all
    of its primary trajectories while at least one primary group is still active
    on another node, dispatches whole extra task groups from
    ``[primary_count, total_tasks)`` exclusively to that idle node.

    Once all primary groups finish (and no further primary refills can be
    admitted), sets ``primary_done = True`` and immediately interrupts all still
    active extra groups (``tail_extra_freeze`` in off-policy mode, or
    ``tail_extra_abort`` in on-policy mode).
    """

    def __init__(
        self,
        *,
        primary_count: int,
        total_tasks: int,
        n_per: int,
        world_size: int,
        rank_to_node: dict[int, int] | None = None,
        sharded: bool = True,
        max_groups_per_node: int = 1,
        off_policy: bool = True,
        max_extra_groups: int = 0,
        resumed_owner_nodes: dict[int, int] | None = None,
        resumed_node_counts: dict[int, dict[int, int]] | None = None,
    ) -> None:
        self.primary_count = max(0, int(primary_count))
        self.total_tasks = max(self.primary_count, int(total_tasks))
        self.n_per = max(1, int(n_per))
        self.world_size = max(1, int(world_size))
        self.sharded = bool(sharded)
        self.max_groups_per_node = max(1, int(max_groups_per_node))
        self.off_policy = bool(off_policy)
        self.max_extra_groups = max(0, int(max_extra_groups))
        self.resumed_owner_nodes = {int(k): int(v) for k, v in (resumed_owner_nodes or {}).items()}
        self.resumed_node_counts = {
            int(k): {int(nk): int(nv) for nk, nv in v.items()}
            for k, v in (resumed_node_counts or {}).items()
            if v
        }

        if rank_to_node:
            self.rank_to_node = {int(r): int(n) for r, n in rank_to_node.items()}
        else:
            self.rank_to_node = {r: 0 for r in range(self.world_size)}
        self.all_nodes: list[int] = sorted(set(self.rank_to_node.values()))

        self.node_primary_remaining: dict[int, int] = {nid: 0 for nid in self.all_nodes}
        self.group_node_remaining: dict[int, dict[int, int]] = {}
        self.primary_active_groups: set[int] = set()
        self.primary_done: bool = False

        self.next_extra_gi: int = self.primary_count
        self.extra_owner: dict[int, int] = {}
        self.extra_active_groups: set[int] = set()
        self.node_active_extras: dict[int, set[int]] = {nid: set() for nid in self.all_nodes}
        self.node_dispatch_log: dict[int, list[int]] = {nid: [] for nid in self.all_nodes}
        self.extra_completed_groups: list[int] = []
        self.extra_interrupted_groups: list[int] = []

    def is_extra_group(self, gi: int) -> bool:
        return int(gi) >= self.primary_count

    def register_primary_group(self, gi: int) -> None:
        gi = int(gi)
        if gi in self.group_node_remaining or gi >= self.primary_count:
            return
        counts = primary_counts_per_node(
            gi,
            self.n_per,
            self.world_size,
            self.rank_to_node,
            sharded=self.sharded,
            owner_node=self.resumed_owner_nodes.get(gi),
            node_counts=self.resumed_node_counts.get(gi),
        )
        self.group_node_remaining[gi] = counts
        self.primary_active_groups.add(gi)
        for nid, cnt in counts.items():
            self.node_primary_remaining[nid] = self.node_primary_remaining.get(nid, 0) + cnt
            self.node_active_extras.setdefault(nid, set())
            self.node_dispatch_log.setdefault(nid, [])
            if nid not in self.all_nodes:
                self.all_nodes.append(nid)
                self.all_nodes.sort()

    def on_primary_traj_completed(self, gi: int, origin_rank: int) -> list[tuple[int, int]]:
        gi = int(gi)
        if gi >= self.primary_count:
            return []
        nid = self.rank_to_node.get(int(origin_rank), 0)
        rem_map = self.group_node_remaining.get(gi)
        if rem_map is not None and rem_map.get(nid, 0) > 0:
            rem_map[nid] -= 1
            self.node_primary_remaining[nid] = max(0, self.node_primary_remaining.get(nid, 0) - 1)
        return self.maybe_dispatch_extra()

    def on_primary_group_finished(
        self,
        gi: int,
        *,
        newly_admitted: list[int] = (),
        newly_cancelled: list[int] = (),
        admission_closed: bool = True,
    ) -> tuple[list[tuple[int, int]], list[int]]:
        """Update primary accounting when group ``gi`` finishes.

        Returns ``(newly_dispatched_extras, interrupted_extra_groups)``.
        """
        gi = int(gi)
        self._clear_primary_group(gi)
        for cgi in newly_cancelled:
            self._clear_primary_group(int(cgi))
        for agi in newly_admitted:
            self.register_primary_group(int(agi))

        if not self.primary_active_groups and admission_closed:
            return [], self.finish_primary()
        return self.maybe_dispatch_extra(), []

    def _clear_primary_group(self, gi: int) -> None:
        self.primary_active_groups.discard(gi)
        rem_map = self.group_node_remaining.pop(gi, None)
        if rem_map:
            for nid, rem in rem_map.items():
                if rem > 0:
                    self.node_primary_remaining[nid] = max(
                        0, self.node_primary_remaining.get(nid, 0) - rem
                    )

    def on_extra_group_completed(self, gi: int) -> list[tuple[int, int]]:
        gi = int(gi)
        if gi not in self.extra_active_groups:
            return []
        self.extra_active_groups.discard(gi)
        nid = self.extra_owner.get(gi)
        if nid is not None:
            self.node_active_extras.get(nid, set()).discard(gi)
        if gi not in self.extra_completed_groups:
            self.extra_completed_groups.append(gi)
        return self.maybe_dispatch_extra()

    def maybe_dispatch_extra(self) -> list[tuple[int, int]]:
        """Dispatch extra whole-task groups to any currently idle node."""
        if self.primary_done or not self.primary_active_groups:
            return []
        if len(self.all_nodes) <= 1:
            return []
        # Never start new extra groups if no node still has primary work running.
        if not any(v > 0 for v in self.node_primary_remaining.values()):
            return []
        dispatched: list[tuple[int, int]] = []
        for nid in self.all_nodes:
            if self.next_extra_gi >= self.total_tasks:
                break
            if self.node_primary_remaining.get(nid, 0) > 0:
                continue
            active_on_node = self.node_active_extras.setdefault(nid, set())
            while (
                len(active_on_node) < self.max_groups_per_node
                and self.next_extra_gi < self.total_tasks
            ):
                if (
                    self.max_extra_groups > 0
                    and (len(self.extra_completed_groups) + len(self.extra_active_groups))
                    >= self.max_extra_groups
                ):
                    break
                gi = self.next_extra_gi
                self.next_extra_gi += 1
                self.extra_owner[gi] = nid
                self.extra_active_groups.add(gi)
                active_on_node.add(gi)
                self.node_dispatch_log.setdefault(nid, []).append(gi)
                dispatched.append((nid, gi))
        return dispatched

    def finish_primary(self) -> list[int]:
        """Mark primary phase done and return all active extra groups to interrupt."""
        if self.primary_done:
            return []
        self.primary_done = True
        interrupted = sorted(self.extra_active_groups)
        for gi in interrupted:
            self.extra_active_groups.discard(gi)
            nid = self.extra_owner.get(gi)
            if nid is not None:
                self.node_active_extras.get(nid, set()).discard(gi)
            if gi not in self.extra_interrupted_groups:
                self.extra_interrupted_groups.append(gi)
        return interrupted

    def interrupt_reason(self) -> str:
        return "tail_extra_freeze" if self.off_policy else "tail_extra_abort"

    def summary(self) -> dict[str, Any]:
        return {
            "extra_dispatched": self.next_extra_gi - self.primary_count,
            "extra_completed_groups": sorted(self.extra_completed_groups),
            "extra_interrupted_groups": sorted(self.extra_interrupted_groups),
            "extra_owners": [[int(gi), int(nid)] for gi, nid in sorted(self.extra_owner.items())],
        }


class PrimaryCutoffController:
    """Pure state machine for cutting off primary long-tail stragglers cleanly.

    Triggers once either:
      * ``completed_primary >= ceil(admitted_count * min_completed_ratio)``
        (with optional ``grace_sec`` wait before firing; refill admission closes
        immediately once armed), OR
      * rollout wall-clock time reaches ``max_wall_sec``.

    When ``require_signal=True``, defers firing until at least one completed
    primary group has non-zero GRPO signal so a cutoff never yields an empty
    training step.
    """

    def __init__(
        self,
        *,
        initial_admitted: int,
        min_completed_ratio: float = 0.0,
        grace_sec: float = 0.0,
        max_wall_sec: float = 0.0,
        require_signal: bool = True,
    ) -> None:
        self.min_completed_ratio = float(min_completed_ratio)
        self.grace_sec = max(0.0, float(grace_sec))
        self.max_wall_sec = max(0.0, float(max_wall_sec))
        self.require_signal = bool(require_signal)
        self.admitted_count: int = max(0, int(initial_admitted))
        self.active_primary: set[int] = set(range(self.admitted_count))
        self.completed_primary: int = 0
        self.completed_signal_groups: int = 0
        self.armed: bool = False
        self.wall_timeout_pending: bool = False
        self.fired: bool = False
        self.cutoff_frozen_groups: list[int] = []

    @property
    def enabled(self) -> bool:
        return self.min_completed_ratio > 0.0 or self.max_wall_sec > 0.0

    def has_required_signal(self) -> bool:
        return (not self.require_signal) or (self.completed_signal_groups >= 1)

    def on_group_completed(
        self,
        gi: int,
        *,
        has_signal: bool,
        newly_admitted: list[int] = (),
        newly_cancelled: list[int] = (),
    ) -> str:
        """Record primary group completion. Returns ``'none' | 'arm_grace' | 'fire_now'``."""
        gi = int(gi)
        if gi in self.active_primary:
            self.active_primary.discard(gi)
            self.completed_primary += 1
            if has_signal:
                self.completed_signal_groups += 1
        for cgi in newly_cancelled:
            self.active_primary.discard(int(cgi))
        for agi in newly_admitted:
            agi = int(agi)
            self.active_primary.add(agi)
            self.admitted_count = max(self.admitted_count, agi + 1)

        if self.fired or not self.active_primary:
            return "none"
        if self.wall_timeout_pending and self.has_required_signal():
            return "fire_now"
        if self.min_completed_ratio > 0.0 and self.admitted_count > 0:
            target = max(1, math.ceil(self.admitted_count * self.min_completed_ratio))
            if self.completed_primary >= target and self.has_required_signal():
                if self.grace_sec <= 0.0:
                    self.armed = True
                    return "fire_now"
                if not self.armed:
                    self.armed = True
                    return "arm_grace"
        return "none"

    def on_wall_timeout(self) -> str:
        """Called when ``max_wall_sec`` elapses. Returns ``'none' | 'fire_now'``."""
        if self.fired or not self.active_primary:
            return "none"
        self.wall_timeout_pending = True
        if self.has_required_signal():
            return "fire_now"
        return "none"

    def fire(self) -> list[int]:
        """Freeze all remaining active primary groups and return their sorted indices."""
        if self.fired:
            return []
        self.fired = True
        frozen = sorted(self.active_primary)
        self.active_primary.clear()
        self.cutoff_frozen_groups = list(frozen)
        return frozen

    def summary(self) -> dict[str, Any]:
        return {
            "cutoff_fired": bool(self.fired),
            "cutoff_frozen_groups": list(self.cutoff_frozen_groups),
        }


def rebalance_datums_across_ranks(
    data: list,
    *,
    num_substeps: int = 1,
    pad_datum_fn=None,
    ignore_inactive_cost: bool = False,
) -> list:
    """COLLECTIVE (gloo). LPT-redistribute datums across ranks before substep slicing.

    Used for carry-over batches (``tail_extra_rollout=True`` / primary cutoff)
    and by default for multi-SP-group / dynamic-SP runs so datums are balanced
    across all ranks / SP groups before ``train_step``.

    When ``ignore_inactive_cost=True`` (matching ``active_tokens_only=True`` in
    packed/SP training), zero-advantage datums get cost 0 during LPT assignment
    so dropped inactive datums do not skew active load balance across SP groups.

    Also attaches exact per-substep global ``resp_weight = world / G_substep``
    after padding to ``gmax`` (when ``pad_datum_fn`` is supplied) so every active
    datum receives identical weight ``1 / G_substep`` after DeepSpeed averages
    across ranks -- even under ``sp=8`` where LPT may give a rank with long
    sequences fewer datums than a rank with short sequences.
    """
    import torch
    import torch.distributed as dist
    from arl.algorithms.loop import plan_rebalance, slice_substeps
    from arl.models import tinker_compat as tinker
    from arl.utils import distributed as du

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return data

    group = du.gloo_group()
    rank, world = dist.get_rank(), dist.get_world_size()
    if ignore_inactive_cost:
        local_costs = [
            d.model_input.length
            if bool((d.loss_fn_inputs["advantages"].to_torch() != 0).any())
            else 0
            for d in data
        ]
    else:
        local_costs = [d.model_input.length for d in data]
    costs = du.all_gather_object(local_costs, group=group)
    if sum(len(cs) for cs in costs) == 0:
        return data
    assign = plan_rebalance(costs)
    dest = {(src, i): dst for dst, lst in enumerate(assign) for src, i in lst}
    got: dict[tuple[int, int], Any] = {}
    for src in range(world):
        if rank == src:
            out: list[list[tuple[int, Any]]] = [[] for _ in range(world)]
            for i, d in enumerate(data):
                dst = dest[(src, i)]
                if dst == rank:
                    got[(src, i)] = d
                else:
                    out[dst].append((i, d))
            recv = [None]
            dist.scatter_object_list(recv, out, src=src, group=group)
        else:
            recv = [None]
            dist.scatter_object_list(recv, None, src=src, group=group)
            for i, d in recv[0]:
                got[(src, i)] = d
    balanced = [got[k] for k in assign[rank]]
    if pad_datum_fn is not None:
        gmax = max(len(lst) for lst in assign)
        k_sub = min(max(1, int(num_substeps)), max(1, gmax))
        if k_sub > 1 and gmax > 0:
            # Distribute each rank's LPT-sorted datums round-robin across substep
            # buckets and pad per bucket so every substep (and every SP group) gets
            # balanced sequence lengths and active-datum counts instead of dumping
            # all long datums into substep 0 and all padding into the last substep.
            q, r = divmod(gmax, k_sub)
            targets = [q + (1 if i < r else 0) for i in range(k_sub)]
            buckets: list[list] = [[] for _ in range(k_sub)]
            for idx_d, d in enumerate(balanced):
                # Place in round-robin order among buckets still below capacity.
                placed = False
                for step_off in range(k_sub):
                    bi = (idx_d + step_off) % k_sub
                    if len(buckets[bi]) < targets[bi]:
                        buckets[bi].append(d)
                        placed = True
                        break
                if not placed:
                    buckets[idx_d % k_sub].append(d)
            for bi in range(k_sub):
                while len(buckets[bi]) < targets[bi]:
                    buckets[bi].append(pad_datum_fn())
            substep_chunks = buckets
        else:
            if len(balanced) < gmax:
                balanced = balanced + [pad_datum_fn() for _ in range(gmax - len(balanced))]
            substep_chunks = slice_substeps(balanced, num_substeps)
        weighted: list = []
        for chunk in substep_chunks:
            local_active = sum(
                1 for d in chunk if bool((d.loss_fn_inputs["advantages"].to_torch() != 0).any())
            )
            global_active = int(du.all_reduce_sum_list_gloo([float(local_active)])[0])
            w = tinker.TensorData.from_torch(
                torch.tensor([float(world) / max(1, global_active)], dtype=torch.float64)
            )
            for d in chunk:
                weighted.append(
                    tinker.Datum(
                        model_input=d.model_input,
                        loss_fn_inputs={**d.loss_fn_inputs, "resp_weight": w},
                    )
                )
        return weighted
    return balanced
