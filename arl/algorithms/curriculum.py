"""Automatic Curriculum Learning (ACL) for multi-round reflective meta-harness RL.

Unifies three layers of curriculum control behind clean, decoupled abstractions:

1. **Per-group round budget & async cap locking (``RoundBudgetController``)**:
   * When any valid sibling in a task group passes at round ``r``, locks the
     group's round cap to ``r`` so siblings skip remaining rounds (checking once
     per round boundary).
   * Tracks slot refill depth with a hard per-slot cap ``max_refills_per_slot``
     (default ``1``): a task finishing within ``meta_rounds`` (or producing zero
     GRPO signal) may draw at most ``max_refills_per_slot`` replacement task(s).
   * Stops immediately once effective completed rounds reach
     ``target_rounds = batch_size * group_size * meta_rounds`` and marks any
     undecided in-flight groups as cancelled so they are not consumed.

2. **Difficulty tracking & mastery downweighting (``TaskCurriculumScheduler``)**:
   * Classifies task difficulty by ``first_pass_round``:
       - ``0``               -> ``easy`` (solved on Round 0; downweighted on mastery)
       - ``1 .. R - 2``      -> ``medium`` (reflective learning frontier)
       - ``R - 1``           -> ``hard`` (final-round reflective frontier)
       - ``None``            -> ``unsolved`` (all rounds failed)
   * Downweights mastered tasks (especially Round-0 all-pass tasks) while keeping
     a nonzero floor weight so no task is permanently starved.
   * Samples candidate batches without replacement via deterministic weighted
     sampling (Efraimidis-Spirakis), and supports checkpoint ``state_dict`` /
     ``load_state_dict`` persistence.

3. **Zero-signal filtering (Layer 3 / dynamic sampling)**:
   * Groups whose valid siblings all receive identical rewards (e.g. all-pass at
     Round 0 or all-fail across all rounds) carry zero GRPO advantage.
   * When ``filter_zero_signal=True``, zero-signal groups contribute ``0`` toward
     ``target_rounds`` (triggering refill within ``max_refills_per_slot``) and
     their datums are excluded from policy forward/backward passes while still
     updating rollout metrics and curriculum difficulty history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any


@dataclass(frozen=True)
class CurriculumConfig:
    enabled: bool = True
    refill_enabled: bool = True
    meta_rounds: int = 4
    max_refills_per_slot: int = 1
    filter_zero_signal: bool = True
    filter_r0_all_pass: bool = True
    filter_all_fail: bool = True
    mastery_decay: float = 0.25
    partial_r0_decay: float = 0.7
    frontier_weight: float = 1.5
    unsolved_weight: float = 1.0
    min_weight: float = 0.05

    def __post_init__(self) -> None:
        if self.meta_rounds < 1:
            raise ValueError("meta_rounds must be >= 1")
        if self.max_refills_per_slot < 0:
            raise ValueError("meta_max_refills must be >= 0")
        if not (0.0 < self.mastery_decay <= 1.0):
            raise ValueError("mastery_decay must be in (0, 1]")
        if not (0.0 < self.partial_r0_decay <= 1.0):
            raise ValueError("partial_r0_decay must be in (0, 1]")
        if self.frontier_weight <= 0.0 or not math.isfinite(self.frontier_weight):
            raise ValueError("frontier_weight must be finite and > 0")
        if self.unsolved_weight <= 0.0 or not math.isfinite(self.unsolved_weight):
            raise ValueError("unsolved_weight must be finite and > 0")
        if not (0.0 < self.min_weight <= 1.0):
            raise ValueError("min_weight must be in (0, 1]")


def classify_difficulty(first_pass_round: int | None, meta_rounds: int) -> str:
    """Classify task difficulty solely from its earliest passing round."""
    if first_pass_round is None:
        return "unsolved"
    if first_pass_round <= 0:
        return "easy"
    if first_pass_round >= max(1, meta_rounds - 1):
        return "hard"
    return "medium"


def rewards_have_signal(rewards: list[float], *, eps: float = 1e-8) -> bool:
    """Return True iff a group has >= 2 valid siblings with non-uniform rewards."""
    if len(rewards) < 2:
        return False
    return (max(rewards) - min(rewards)) > eps


def group_has_signal(
    rewards: list[float],
    *,
    n_valid: int,
    pass_rounds: list[int],
    n_passed: int | None = None,
    first_pass_round: int | None = None,
    filter_r0_all_pass: bool = True,
    filter_all_fail: bool = True,
    eps: float = 1e-8,
) -> bool:
    """Return True iff a completed group carries meaningful GRPO learning signal.

    When ``filter_r0_all_pass=True``, groups where every valid sibling already
    passed on Round 0 (R0 all-pass) are treated as zero-signal even when reward
    shaping (e.g. think_cost_lambda or format_reward_weight) introduces minor
    numeric reward differences between passing trajectories.

    When ``filter_all_fail=True``, groups where no valid sibling passed any
    round (all-fail across all meta rounds) are likewise treated as zero-signal
    even when reward shaping introduces minor numeric reward differences
    between failing trajectories.
    """
    if n_valid < 2:
        return False
    passed_count = len(pass_rounds) if n_passed is None else int(n_passed)
    if filter_r0_all_pass:
        all_r0_passed = (
            passed_count == n_valid
            and (
                (len(pass_rounds) == n_valid and all(pr == 0 for pr in pass_rounds))
                or (first_pass_round == 0 and all(pr == 0 for pr in pass_rounds))
            )
        )
        if all_r0_passed:
            return False
    if filter_all_fail and passed_count == 0 and not pass_rounds:
        return False
    if len(rewards) == n_valid:
        return rewards_have_signal(rewards, eps=eps)
    return 0 < passed_count < n_valid


@dataclass
class GroupOutcome:
    """Curriculum summary of one completed (non-cancelled) task group."""

    group_idx: int
    n_valid: int
    n_passed: int
    first_pass_round: int | None
    raw_rounds: int
    has_signal: bool
    effective_rounds: int
    difficulty: str
    task_key: str = ""

    @property
    def pass_rate(self) -> float:
        return self.n_passed / self.n_valid if self.n_valid > 0 else 0.0

    @property
    def all_passed(self) -> bool:
        return self.n_valid > 0 and self.n_passed == self.n_valid


def compute_group_outcomes(
    trajs: list[Any],
    *,
    meta_rounds: int,
    cancelled_groups: set[int] | list[int] = (),
    group_caps: dict[int, int] | None = None,
    filter_zero_signal: bool = True,
    filter_r0_all_pass: bool = True,
    filter_all_fail: bool = True,
) -> dict[int, GroupOutcome]:
    """Aggregate per-group curriculum outcomes from local or gathered trajectory records.

    Accepts either ``_Traj`` objects or lightweight tuples
    ``(group, task_key, reward, rounds_completed, first_pass_round, passed)``.
    """
    cancelled = set(int(g) for g in cancelled_groups)
    caps = group_caps or {}
    grouped: dict[int, list[tuple[str, float, int, int | None, bool]]] = {}
    for item in trajs:
        if isinstance(item, tuple):
            gi, key, reward, rounds_done, fpr, passed = item
        else:
            if item.dropped or item.infra:
                continue
            gi = int(item.group)
            key = str(item.task_key)
            reward = float(item.shaped_reward)
            rounds_done = int(getattr(item.env, "rounds_completed", 1))
            fpr = getattr(item.env, "first_pass_round", None)
            if fpr is not None:
                fpr = int(fpr)
            passed = bool(
                fpr is not None
                or item.episode_metrics.get("meta/passed", 0.0) >= 0.5
                or item.episode_metrics.get("resolved", 0.0) >= 0.5
                or item.reward >= 1.0
            )
        if gi in cancelled:
            continue
        grouped.setdefault(gi, []).append((key, reward, rounds_done, fpr, passed))

    outcomes: dict[int, GroupOutcome] = {}
    for gi, rows in grouped.items():
        rewards = [r for _, r, _, _, _ in rows]
        pass_rounds = [fpr for _, _, _, fpr, _ in rows if fpr is not None]
        first_pass = min(pass_rounds) if pass_rounds else None
        if gi in caps:
            cap = int(caps[gi])
            first_pass = cap if first_pass is None else min(first_pass, cap)
        n_valid = len(rows)
        n_passed = sum(1 for _, _, _, _, p in rows if p)
        raw_rounds = sum(rd for _, _, rd, _, _ in rows)
        has_sig = group_has_signal(
            rewards,
            n_valid=n_valid,
            pass_rounds=pass_rounds,
            n_passed=n_passed,
            first_pass_round=first_pass,
            filter_r0_all_pass=filter_r0_all_pass,
            filter_all_fail=filter_all_fail,
        )
        eff_rounds = raw_rounds if (has_sig or not filter_zero_signal) else 0
        outcomes[gi] = GroupOutcome(
            group_idx=gi,
            n_valid=n_valid,
            n_passed=n_passed,
            first_pass_round=first_pass,
            raw_rounds=raw_rounds,
            has_signal=has_sig,
            effective_rounds=eff_rounds,
            difficulty=classify_difficulty(first_pass, meta_rounds),
            task_key=rows[0][0] if rows else "",
        )
    return outcomes


class RoundBudgetController:
    """Pure state machine governing group round caps and per-slot bounded refill.

    Used by both Rank 0's async RPC coordinator (``_GroupSelection``) and the
    local wave rollout path so both paths enforce identical curriculum rules:
      * Early-stop group cap locks to the earliest passing round ``r``.
      * Each of the ``initial_slots`` task slots may refill at most
        ``max_refills_per_slot`` time(s) (default ``1``) when its task finishes
        within ``meta_rounds`` or yields zero GRPO signal.
      * Once global ``effective_completed_rounds >= target_rounds``, stops
        admitting new tasks and marks remaining undecided active groups as
        cancelled.
    """

    def __init__(
        self,
        *,
        group_size: int,
        meta_rounds: int = 4,
        early_stop_on_pass: bool = True,
        target_rounds: int = 0,
        max_active_groups: int = 0,
        total_tasks: int = 0,
        max_refills_per_slot: int = 1,
        filter_zero_signal: bool = True,
        filter_r0_all_pass: bool = True,
        filter_all_fail: bool = True,
    ) -> None:
        self.group_size = max(1, int(group_size))
        self.meta_rounds = max(1, int(meta_rounds))
        self.early_stop_on_pass = bool(early_stop_on_pass)
        self.target_rounds = max(0, int(target_rounds))
        self.total_tasks = max(0, int(total_tasks))
        self.max_active_groups = max(0, int(max_active_groups)) or self.total_tasks
        self.max_refills_per_slot = max(0, int(max_refills_per_slot))
        self.filter_zero_signal = bool(filter_zero_signal)
        self.filter_r0_all_pass = bool(filter_r0_all_pass)
        self.filter_all_fail = bool(filter_all_fail)

        self.refill_active = self.target_rounds > 0 and self.total_tasks > 0
        initial_admitted = (
            min(self.max_active_groups, self.total_tasks) if self.refill_active else self.total_tasks
        )
        self.initial_admitted: int = initial_admitted
        self.admitted_count: int = initial_admitted
        self.slot_depth: dict[int, int] = {gi: 0 for gi in range(initial_admitted)}
        self.active_groups: set[int] = set(range(initial_admitted)) if self.refill_active else set()
        self.cancelled_groups: set[int] = set()
        self.group_caps: dict[Any, int] = {}

        self.completed_groups: int = 0
        self.zero_signal_groups: int = 0
        self.failed_groups: int = 0
        self.raw_completed_rounds: int = 0
        self.effective_completed_rounds: int = 0
        self.refills_dispatched: int = 0
        self.budget_reached: bool = False
        self.admission_closed: bool = (
            (not self.refill_active)
            or (self.max_refills_per_slot <= 0)
            or (self.admitted_count >= self.total_tasks)
        )

    def record_pass(self, key: Any, passed_round: int) -> int | None:
        if not self.early_stop_on_pass:
            return None
        passed_round = int(passed_round)
        prev = self.group_caps.get(key)
        cap = passed_round if prev is None else min(prev, passed_round)
        self.group_caps[key] = cap
        return cap

    def get_cap(self, key: Any) -> int | None:
        return self.group_caps.get(key)

    def _any_refillable_active(self) -> bool:
        return any(self.slot_depth.get(gi, 0) < self.max_refills_per_slot for gi in self.active_groups)

    def on_group_completed(
        self,
        key: Any,
        kept_winners: list[tuple[int, int, int | None, float | None]],
    ) -> tuple[list[int], list[int]]:
        """Process a completed group; return ``(newly_admitted_groups, newly_cancelled_groups)``."""
        if not self.refill_active:
            return [], []

        if kept_winners:
            pass_rounds = [pr for _, _, pr, _ in kept_winners if pr is not None]
            cap = self.group_caps.get(key)
            if pass_rounds and self.early_stop_on_pass:
                cap = self.record_pass(key, min(pass_rounds))
            if cap is not None:
                raw_rounds = sum(min(rc, cap + 1) for _, rc, _, _ in kept_winners)
            else:
                raw_rounds = sum(rc for _, rc, _, _ in kept_winners)
            rewards = [rw for _, _, _, rw in kept_winners if rw is not None]
            has_sig = group_has_signal(
                rewards,
                n_valid=len(kept_winners),
                pass_rounds=pass_rounds,
                first_pass_round=cap,
                filter_r0_all_pass=self.filter_r0_all_pass,
                filter_all_fail=self.filter_all_fail,
            )
            eff_rounds = raw_rounds if (has_sig or not self.filter_zero_signal) else 0
        else:
            cap = self.group_caps.get(key)
            raw_rounds = 0
            has_sig = False
            eff_rounds = 0

        self.active_groups.discard(key)
        self.completed_groups += 1
        if not has_sig:
            self.zero_signal_groups += 1
        if raw_rounds == 0:
            self.failed_groups += 1
        self.raw_completed_rounds += raw_rounds
        self.effective_completed_rounds += eff_rounds

        if self.effective_completed_rounds >= self.target_rounds:
            self.budget_reached = True
            self.admission_closed = True
            cancelled = sorted(self.active_groups)
            for gi in cancelled:
                self.active_groups.discard(gi)
                self.cancelled_groups.add(gi)
            return [], cancelled

        # Circuit breaker: if an entire initial batch produced 0 raw rounds, stop refilling.
        if self.raw_completed_rounds == 0 and self.failed_groups >= max(1, self.initial_admitted):
            self.admission_closed = True
            return [], []

        newly_admitted: list[int] = []
        depth = self.slot_depth.get(key, 0)
        finished_early = cap is not None and (cap + 1) < self.meta_rounds
        slot_under_budget = raw_rounds < (self.group_size * self.meta_rounds)
        zero_sig_refill = self.filter_zero_signal and not has_sig
        eligible_for_refill = (finished_early or slot_under_budget or zero_sig_refill)

        if (
            not self.admission_closed
            and eligible_for_refill
            and depth < self.max_refills_per_slot
            and self.admitted_count < self.total_tasks
            and len(self.active_groups) < self.max_active_groups
        ):
            new_gi = self.admitted_count
            self.admitted_count += 1
            self.slot_depth[new_gi] = depth + 1
            self.active_groups.add(new_gi)
            self.refills_dispatched += 1
            newly_admitted.append(new_gi)

        if self.admitted_count >= self.total_tasks or not self._any_refillable_active():
            self.admission_closed = True

        return newly_admitted, []

    def summary(self, *, sharded: bool = True, origin: int = 0) -> dict[str, Any]:
        if sharded:
            caps = [[int(k), int(v)] for k, v in self.group_caps.items() if isinstance(k, int)]
        else:
            caps = [
                [int(k[1]), int(v)]
                for k, v in self.group_caps.items()
                if isinstance(k, tuple) and len(k) == 2 and k[0] == origin
            ]
        return {
            "group_caps": caps,
            "admitted_count": self.admitted_count,
            "cancelled_groups": sorted(g for g in self.cancelled_groups if isinstance(g, int)),
            "completed_rounds": self.effective_completed_rounds,
            "raw_completed_rounds": self.raw_completed_rounds,
            "completed_groups": self.completed_groups,
            "zero_signal_groups": self.zero_signal_groups,
            "refills_dispatched": self.refills_dispatched,
            "budget_reached": self.budget_reached,
        }


@dataclass
class TaskDifficultyRecord:
    """Persistent difficulty and mastery state for one dataset task."""

    attempts: int = 0
    last_first_pass_round: int | None = None
    best_first_pass_round: int | None = None
    r0_mastery_streak: int = 0
    mastered: bool = False
    last_pass_rate: float = 0.0
    last_has_signal: bool = True
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "last_first_pass_round": self.last_first_pass_round,
            "best_first_pass_round": self.best_first_pass_round,
            "r0_mastery_streak": self.r0_mastery_streak,
            "mastered": self.mastered,
            "last_pass_rate": self.last_pass_rate,
            "last_has_signal": self.last_has_signal,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TaskDifficultyRecord":
        return cls(
            attempts=int(raw.get("attempts", 0)),
            last_first_pass_round=raw.get("last_first_pass_round"),
            best_first_pass_round=raw.get("best_first_pass_round"),
            r0_mastery_streak=int(raw.get("r0_mastery_streak", 0)),
            mastered=bool(raw.get("mastered", False)),
            last_pass_rate=float(raw.get("last_pass_rate", 0.0)),
            last_has_signal=bool(raw.get("last_has_signal", True)),
            weight=float(raw.get("weight", 1.0)),
        )


class TaskCurriculumScheduler:
    """Cross-step task difficulty tracker and mastery-downweighted sampler.

    Maintains per-task difficulty records keyed by dataset task index
    ``0 .. n_tasks - 1``. Difficulty is judged by ``first_pass_round``:
      * ``first_pass_round == 0`` (mastered): weight decays downward toward
        ``cfg.min_weight`` (faster decay when all siblings pass at R0, milder
        decay on partial R0 pass).
      * ``first_pass_round in 1 .. meta_rounds - 1`` (reflective frontier):
        resets mastery streak and receives ``cfg.frontier_weight``.
      * ``first_pass_round is None`` (unsolved): resets mastery streak and
        receives ``cfg.unsolved_weight``.

    Total training ends when ``tasks_consumed >= num_epochs * n_tasks``
    (matching the epoch-consumption stopping criterion while adapting which
    tasks are drawn).
    """

    def __init__(
        self,
        n_tasks: int,
        *,
        num_epochs: int = 1,
        seed: int = 0,
        cfg: CurriculumConfig | None = None,
    ) -> None:
        if n_tasks < 1:
            raise ValueError("n_tasks must be >= 1")
        if num_epochs < 1:
            raise ValueError("num_epochs must be >= 1")
        self.n_tasks = int(n_tasks)
        self.num_epochs = int(num_epochs)
        self.seed = int(seed)
        self.cfg = cfg or CurriculumConfig()
        self.total_budget: int = self.n_tasks * self.num_epochs
        self.tasks_consumed: int = 0
        self.records: list[TaskDifficultyRecord] = [
            TaskDifficultyRecord() for _ in range(self.n_tasks)
        ]
        self._rng = random.Random(self.seed)
        self._step_counter = 0

    @property
    def remaining_budget(self) -> int:
        return max(0, self.total_budget - self.tasks_consumed)

    def has_remaining(self) -> bool:
        return self.tasks_consumed < self.total_budget

    def skip_tasks(self, count: int) -> None:
        """Advance budget cursor deterministically (e.g. for start_batch resume)."""
        n = min(max(0, int(count)), self.remaining_budget)
        self.tasks_consumed += n

    def candidate_pool_size(self, batch_size: int) -> int:
        """Number of distinct candidate tasks to supply for one rollout step."""
        max_slots = batch_size * (1 + self.cfg.max_refills_per_slot) if self.cfg.refill_enabled else batch_size
        return min(self.remaining_budget, self.n_tasks, max(1, max_slots))

    def sample_candidates(
        self,
        batch_size: int,
        *,
        extra_count: int = 0,
        exclude_indices: set[int] | None = None,
    ) -> list[int]:
        """Draw candidate task indices without replacement using current difficulty weights.

        Uses Efraimidis-Spirakis weighted reservoir keys ``u ** (1 / w)`` for
        exact, deterministic weighted sampling without replacement across ranks.
        """
        k = self.candidate_pool_size(batch_size) + max(0, int(extra_count))
        excluded = set(exclude_indices) if exclude_indices else set()
        available = self.n_tasks - len(excluded)
        k = min(k, available)
        if k <= 0:
            return []
        self._step_counter += 1
        scored: list[tuple[float, int]] = []
        for idx, rec in enumerate(self.records):
            if idx in excluded:
                continue
            w = max(self.cfg.min_weight, float(rec.weight))
            # Avoid u == 0 for log stability.
            u = max(1e-12, self._rng.random())
            key = math.log(u) / w
            scored.append((key, idx))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [idx for _, idx in scored[:k]]

    def record_extra_outcomes(
        self,
        task_outcomes: list[tuple[int, GroupOutcome]],
    ) -> None:
        """Record completed off-policy/extra task outcomes and advance consumed budget."""
        for task_idx, outcome in task_outcomes:
            if 0 <= int(task_idx) < self.n_tasks and outcome.n_valid > 0:
                self._update_record(int(task_idx), outcome)
            self.tasks_consumed = min(self.total_budget, self.tasks_consumed + 1)

    def _update_record(self, task_idx: int, outcome: GroupOutcome) -> None:
        rec = self.records[task_idx]
        rec.attempts += 1
        rec.last_first_pass_round = outcome.first_pass_round
        rec.last_pass_rate = outcome.pass_rate
        rec.last_has_signal = outcome.has_signal
        if outcome.first_pass_round is not None:
            if rec.best_first_pass_round is None or outcome.first_pass_round < rec.best_first_pass_round:
                rec.best_first_pass_round = outcome.first_pass_round

        if outcome.first_pass_round == 0:
            if outcome.all_passed:
                rec.r0_mastery_streak += 1
                rec.mastered = True
                rec.weight = max(self.cfg.min_weight, rec.weight * self.cfg.mastery_decay)
            else:
                rec.mastered = True
                rec.weight = max(self.cfg.min_weight, rec.weight * self.cfg.partial_r0_decay)
        elif outcome.first_pass_round is not None:
            # Solved via reflection in R1 .. R_{K-1}: high-value learning frontier.
            rec.r0_mastery_streak = 0
            rec.mastered = False
            rec.weight = self.cfg.frontier_weight
        else:
            # Unsolved across all meta_rounds.
            rec.r0_mastery_streak = 0
            rec.mastered = False
            rec.weight = self.cfg.unsolved_weight

    def record_batch_outcomes(
        self,
        candidate_indices: list[int],
        *,
        admitted_groups: int,
        cancelled_groups: list[int] | set[int],
        group_outcomes: dict[int, GroupOutcome],
        batch_size: int = 0,
        extra_completed_groups: list[int] | set[int] = (),
        external_outcomes: list[tuple[int, GroupOutcome]] = (),
    ) -> dict[str, float]:
        """Update task weights & consumed budget from completed (non-cancelled) groups."""
        admitted = min(max(0, int(admitted_groups)), len(candidate_indices))
        cancelled = set(int(g) for g in cancelled_groups)
        completed_gis = [gi for gi in range(admitted) if gi not in cancelled]
        for egi in sorted(set(int(g) for g in extra_completed_groups)):
            if admitted <= egi < len(candidate_indices) and egi not in cancelled:
                completed_gis.append(egi)
        consumed = len(completed_gis) + len(external_outcomes)
        if consumed == 0 and admitted > 0:
            # Guard against pathological zero-consumption stall.
            consumed = min(max(1, batch_size or admitted), self.remaining_budget)
        self.tasks_consumed = min(self.total_budget, self.tasks_consumed + consumed)

        bucket_counts = {"easy": 0, "medium": 0, "hard": 0, "unsolved": 0}
        n_scored_groups = 0
        n_zero_signal = 0
        raw_rounds_total = 0
        eff_rounds_total = 0
        scored_pairs: list[tuple[int, GroupOutcome]] = []
        for gi in completed_gis:
            outcome = group_outcomes.get(gi)
            if outcome is None or outcome.n_valid <= 0:
                continue
            scored_pairs.append((candidate_indices[gi], outcome))
        for task_idx, outcome in external_outcomes:
            if outcome is None or outcome.n_valid <= 0:
                continue
            scored_pairs.append((int(task_idx), outcome))
        for task_idx, outcome in scored_pairs:
            self._update_record(task_idx, outcome)
            n_scored_groups += 1
            bucket_counts[outcome.difficulty] = bucket_counts.get(outcome.difficulty, 0) + 1
            if not outcome.has_signal:
                n_zero_signal += 1
            raw_rounds_total += outcome.raw_rounds
            eff_rounds_total += outcome.effective_rounds

        mastered_count = sum(1 for r in self.records if r.mastered)
        seen_count = sum(1 for r in self.records if r.attempts > 0)
        mean_weight = sum(r.weight for r in self.records) / self.n_tasks
        metrics: dict[str, float] = {
            "progress/tasks_consumed": float(self.tasks_consumed),
            "progress/tasks_total": float(self.total_budget),
            "progress/epochs_completed": float(self.tasks_consumed) / self.n_tasks,
            "curriculum/mastered_frac": float(mastered_count) / self.n_tasks,
            "curriculum/seen_frac": float(seen_count) / self.n_tasks,
            "curriculum/mean_weight": float(mean_weight),
            "curriculum/batch_consumed_tasks": float(consumed),
            "curriculum/batch_cancelled_tasks": float(len(cancelled)),
            "curriculum/batch_raw_rounds": float(raw_rounds_total),
            "curriculum/batch_effective_rounds": float(eff_rounds_total),
        }
        if batch_size > 0:
            metrics["curriculum/batch_refill_tasks"] = float(max(0, consumed - batch_size))
        if n_scored_groups > 0:
            metrics["curriculum/batch_zero_signal_frac"] = float(n_zero_signal) / n_scored_groups
            for bucket, cnt in bucket_counts.items():
                metrics[f"curriculum/batch_{bucket}_frac"] = float(cnt) / n_scored_groups
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_tasks": self.n_tasks,
            "num_epochs": self.num_epochs,
            "seed": self.seed,
            "tasks_consumed": self.tasks_consumed,
            "step_counter": self._step_counter,
            "rng_state": self._rng.getstate(),
            "records": [r.to_dict() for r in self.records],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state.get("n_tasks", self.n_tasks)) != self.n_tasks:
            raise ValueError("curriculum state n_tasks mismatch")
        self.tasks_consumed = int(state.get("tasks_consumed", 0))
        self._step_counter = int(state.get("step_counter", 0))
        if "rng_state" in state and state["rng_state"] is not None:
            # JSON deserialization turns tuples into lists; convert back cleanly.
            rs = state["rng_state"]
            self._rng.setstate((rs[0], tuple(rs[1]), rs[2]))
        raw_records = state.get("records")
        if isinstance(raw_records, list) and len(raw_records) == self.n_tasks:
            self.records = [TaskDifficultyRecord.from_dict(r) for r in raw_records]
