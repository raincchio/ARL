"""Reflective meta-harness core: fixed multi-round solve -> grade(rl_feedback) -> reflect.

Works with ANY inner harness that exposes ``env_factory(...)`` producing an
``AgentEnv`` accepting ``injected_context`` (e.g. ``mini_swe_agent``,
``claude_code``, ``arl_agent``, or future harnesses).

Each outer trajectory executes ``num_rounds`` sequential inner episodes:
  * Round ``0`` starts with no prior summaries (or optional ``initial_summaries``).
  * After rounds ``0 .. num_rounds - 2``, the round's container is closed,
    ``grade["rl_feedback"]`` is fed back to the model, and one in-trajectory
    reflection turn produces a short, template-constrained summary.
  * Round ``r`` injects ALL summaries from rounds ``0 .. r - 1`` via
    ``injected_context`` before ``inner_env.reset()``.
  * The final round (``num_rounds - 1``) does not generate a summary.
  * Trajectory reward uses nonnegative per-round increments over the running best
    ``delta_k = max(0, r_k - max_{j < k} r_j)`` and assigns each round ``k`` its
    discounted return-to-go ``G_k = sum_{m >= k} (gamma ** (m - k)) * delta_m``
    (with ``episode/reward = G_0``).
"""

from __future__ import annotations

from dataclasses import dataclass
import copy
import inspect
import json
import re
from typing import Any, Callable

PROMPT_OVER_BUDGET = "prompt over budget"
SUMMARY_TAG_RE = re.compile(r"<summary>(.*?)</summary>", re.DOTALL | re.IGNORECASE)
TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class MetaHarnessConfig:
    num_rounds: int = 4
    reward_gamma: float = 0.8
    max_summary_chars: int = 1200
    max_feedback_chars: int = 4000
    summary_reserve_tokens: int = 2048
    summarize_final_round: bool = False
    early_stop_on_pass: bool = True
    refill_on_early_stop: bool = True

    def __post_init__(self):
        if self.num_rounds < 1:
            raise ValueError("meta_rounds must be >= 1")
        if not (0.0 < self.reward_gamma <= 1.0):
            raise ValueError("meta_reward_gamma must be in (0, 1]")
        if self.max_summary_chars < 64:
            raise ValueError("meta_max_summary_chars must be >= 64")
        if self.max_feedback_chars < 0:
            raise ValueError("meta_max_feedback_chars must be >= 0")
        if self.summary_reserve_tokens < 0:
            raise ValueError("meta_summary_reserve_tokens must be >= 0")
        if not isinstance(self.early_stop_on_pass, bool):
            raise ValueError("meta_early_stop_on_pass must be a bool")
        if not isinstance(self.refill_on_early_stop, bool):
            raise ValueError("meta_refill_on_early_stop must be a bool")

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "MetaHarnessConfig":
        if not raw:
            return cls()
        allowed = {
            "num_rounds",
            "reward_gamma",
            "max_summary_chars",
            "max_feedback_chars",
            "summary_reserve_tokens",
            "summarize_final_round",
            "early_stop_on_pass",
            "refill_on_early_stop",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown meta_config keys: {sorted(unknown)}")
        return cls(**raw)


def is_round_passed(
    inner_metrics: dict[str, Any] | None,
    env_summary: dict[str, Any] | None,
    reward: float,
    *,
    infra_error: bool = False,
) -> bool:
    """Return binary pass/fail for one inner round."""
    if infra_error:
        return False
    if isinstance(env_summary, dict):
        grade = env_summary.get("grade")
        if isinstance(grade, dict):
            for key in ("resolved", "passed", "correct"):
                val = grade.get(key)
                if val is not None:
                    return bool(val)
        for key in ("resolved", "passed", "correct"):
            val = env_summary.get(key)
            if val is not None:
                return bool(val)
    if isinstance(inner_metrics, dict):
        for key in ("resolved", "passed", "correct"):
            val = inner_metrics.get(key)
            if val is not None:
                return bool(val)
    return float(reward) >= 1.0


REFLECTION_PROMPT_TEMPLATE = """\
Round {round_num}/{num_rounds} has finished and been evaluated by the environment.
<environment_feedback>
{feedback}
</environment_feedback>

Do NOT call any tools. Write a brief, factual summary for the next round inside \
<summary>...</summary> in AT MOST {max_chars} characters using this exact template:
<summary>
Status: {status_word}
Tried: <1 short sentence: files changed and core approach>
Feedback: <1 short sentence: key test/grader result from environment_feedback>
Findings: <1 short sentence: confirmed root cause, files, or symbols>
Next: <1 short sentence: pitfall to avoid and concrete direction for next round>
</summary>"""


def compute_round_increments(round_rewards: list[float]) -> list[float]:
    """Compute nonnegative per-round incremental rewards relative to the running best.

    ``delta_k = max(0, r_k - max(0, r_0, ..., r_{k-1}))``.
    For example, ``[1, 2, 3, 4] -> [1, 1, 1, 1]`` and ``[1, 0, 1, 0] -> [1, 0, 0, 0]``
    (using running best prevents oscillating reward hacking).
    """
    best = 0.0
    deltas: list[float] = []
    for raw in round_rewards:
        score = max(0.0, float(raw))
        delta = max(0.0, score - best)
        if score > best:
            best = score
        deltas.append(delta)
    return deltas


def compute_round_discounted_returns(
    round_rewards: list[float],
    gamma: float = 0.8,
) -> list[float]:
    """Compute per-round discounted return-to-go over incremental rewards.

    With per-round increments ``delta_0, ..., delta_{K-1}``:
      ``G_k = sum_{m=k}^{K-1} (gamma ** (m - k)) * delta_m = delta_k + gamma * G_{k+1}``

    For example, ``[1, 2, 3, 4]`` (``deltas = [1, 1, 1, 1]``) gives:
      * ``G_0 = 1 + gamma + gamma^2 + gamma^3``
      * ``G_1 = 1 + gamma + gamma^2``
      * ``G_2 = 1 + gamma``
      * ``G_3 = 1``
    And ``[1, 1]`` (``deltas = [1, 0]``) gives ``G_0 = 1.0, G_1 = 0.0``.
    """
    deltas = compute_round_increments(round_rewards)
    returns = [0.0] * len(deltas)
    running = 0.0
    for k in range(len(deltas) - 1, -1, -1):
        running = deltas[k] + gamma * running
        returns[k] = running
    return returns


def compute_incremental_discounted_reward(
    round_rewards: list[float],
    gamma: float = 0.8,
) -> tuple[float, list[float]]:
    """Compute Round-0 discounted return ``G_0`` and discounted per-round increments.

    Round ``k`` contributes ``(gamma ** k) * delta_k`` to ``G_0``, where
    ``delta_k = max(0, r_k - max(0, r_0, ..., r_{k-1}))``.
    """
    deltas = compute_round_increments(round_rewards)
    increments = [(gamma ** k) * delta for k, delta in enumerate(deltas)]
    return sum(increments), increments


def format_rl_feedback(
    env_summary: dict[str, Any],
    reward: float,
    exit_reason: str,
    max_chars: int = 4000,
) -> str:
    """Extract ``grade["rl_feedback"]`` directly for the reflection turn."""
    grade = env_summary.get("grade")
    rl_feedback = grade.get("rl_feedback") if isinstance(grade, dict) else None
    if isinstance(rl_feedback, str):
        body = rl_feedback.strip()
    elif rl_feedback is not None:
        body = json.dumps(rl_feedback, ensure_ascii=False, indent=2)
    elif isinstance(grade, dict) and grade.get("error"):
        body = str(grade["error"]).strip()
    else:
        body = "No rl_feedback returned (empty patch or no submission)."
    if max_chars > 0 and len(body) > max_chars:
        body = body[: max(0, max_chars - 15)].rstrip() + "\n...[truncated]"
    status = "PASSED" if reward >= 1.0 else "FAILED"
    exit_status = env_summary.get("exit_status") or exit_reason or "finished"
    header = f"Outcome: {status} (score={reward:.3g}, exit_status={exit_status})"
    return f"{header}\n{body}" if body else header


def _split_reasoning_and_tool_calls(text: str) -> tuple[str, bool]:
    """Extract post-reasoning content for reflection turns (which intentionally omit tool calls)."""
    if "</think>" in text:
        content = text.split("</think>", 1)[1]
    elif "<think>" in text:
        content = ""
    else:
        content = text
    has_tool_calls = bool(
        TOOL_CALL_RE.search(content) or "<tool_call>" in content or "<function=" in content
    )
    return content, has_tool_calls


def parse_reflection_summary(
    text: str,
    max_chars: int,
    *,
    truncated: bool = False,
) -> tuple[str, bool]:
    """Strip reasoning, extract ``<summary>...</summary>``, enforce hard char limit."""
    content, has_tool_calls = _split_reasoning_and_tool_calls(text)
    match = SUMMARY_TAG_RE.search(content)
    raw = (match.group(1) if match else TOOL_CALL_RE.sub("", content)).strip()
    format_ok = (
        match is not None
        and not has_tool_calls
        and not truncated
        and 0 < len(raw) <= max_chars
    )
    if len(raw) > max_chars:
        raw = raw[: max(1, max_chars - 3)].rstrip() + "..."
    return raw or "(empty summary)", format_ok


def format_injected_summaries(records: list[dict[str, Any]]) -> str:
    """Format all prior rounds' summaries to inject at the start of a round."""
    blocks = []
    for rec in records:
        label = rec.get("label") or f"Round {int(rec['round']) + 1}"
        score_str = f" (score={rec['reward']:.3g})" if "reward" in rec and rec["reward"] is not None else ""
        blocks.append(f"### {label}{score_str}\n{rec['summary']}")
    return (
        "<previous_round_summaries>\n"
        "Below are concise summaries from all previous rounds on this task. "
        "Note that each round starts in a fresh workspace at the base commit. "
        "Use these notes to avoid repeating failed paths and converge faster.\n\n"
        + "\n\n".join(blocks)
        + "\n</previous_round_summaries>"
    )


class InjectedUserEnv:
    """Generic fallback wrapper that appends ``injected_context`` to any AgentEnv's first user message."""

    def __init__(self, inner: Any, injected_context: str = ""):
        self._inner = inner
        self._injected_context = injected_context.strip()

    @property
    def tools(self):
        return self._inner.tools

    @property
    def done(self):
        return getattr(self._inner, "done", False)

    async def reset(self):
        return await self._inner.reset()

    def messages(self, aggressiveness: int = 0):
        msgs = [dict(m) for m in self._inner.messages(aggressiveness)]
        if self._injected_context:
            for i, msg in enumerate(msgs):
                if msg.get("role") == "user":
                    msgs[i] = {**msg, "content": f"{msg['content']}\n\n{self._injected_context}"}
                    break
        return msgs

    async def step(self, text: str, *, truncated: bool = False):
        return await self._inner.step(text, truncated=truncated)

    async def finish(self, reason: str = ""):
        return await self._inner.finish(reason)

    def summary(self):
        return self._inner.summary() if hasattr(self._inner, "summary") else {}

    async def close(self):
        if hasattr(self._inner, "close"):
            await self._inner.close()


def _new_step_output(reward: float, done: bool, tool_results: list, metrics: dict, infra_error: bool = False):
    try:
        from arl.envs.coding.swe import _import_sweenv
        StepOutput = _import_sweenv().StepOutput
        return StepOutput(reward, done, tool_results, metrics, infra_error)
    except Exception:
        from types import SimpleNamespace
        return SimpleNamespace(
            reward=reward,
            done=done,
            tool_results=tool_results,
            metrics=metrics,
            infra_error=infra_error,
        )


class MetaHarnessEnv:
    """Harness-agnostic AgentEnv wrapper running ``num_rounds`` sequential solve + reflect rounds.

    ``make_inner_env(round_idx, injected_context)`` constructs a fresh inner
    harness environment (e.g. ``MiniEnv``, ``ClaudeCodeEnv``, ``InjectedUserEnv``)
    with prior summaries injected before ``reset()``.
    """

    def __init__(
        self,
        make_inner_env: Callable[[int, str], Any],
        cfg: MetaHarnessConfig | None = None,
        *,
        renderer: Any = None,
        prompt_budget: int = 0,
        inner_harness_name: str = "",
        initial_summaries: list[str] | None = None,
    ):
        self._make_inner_env = make_inner_env
        self.cfg = cfg or MetaHarnessConfig()
        self._renderer = renderer
        self._prompt_budget = prompt_budget
        self._inner_harness_name = inner_harness_name

        self._inner: Any = None
        self._round: int = 0
        self._phase: str = "solve"  # "solve" | "reflect" | "done"
        self._summaries: list[dict[str, Any]] = [
            {"round": -1, "label": f"Prior Summary {i + 1}", "summary": s.strip()}
            for i, s in enumerate(initial_summaries or ())
            if s and s.strip()
        ]
        self._rounds_meta: list[dict[str, Any]] = []
        self._reflect_base_msgs: list[dict[str, Any]] = []
        self._reflect_prompt_msg: dict[str, Any] | None = None
        self._infra: bool = False
        self._infra_detail: str = ""
        self._get_round_cap: Callable[[], Any] | None = None
        self._first_pass_round: int | None = None
        self._stopped_by_cap: int | None = None
        self._early_stopped: bool = False
        self._trimmed_rounds: int = 0
        self._resuming: bool = False
        self.done: bool = False
        self.tools: list[dict[str, Any]] = []

    def bind_group_cap_hooks(
        self,
        *,
        get_round_cap: Callable[[], Any] | None = None,
    ) -> None:
        self._get_round_cap = get_round_cap

    @property
    def first_pass_round(self) -> int | None:
        return self._first_pass_round

    @property
    def stopped_by_cap(self) -> int | None:
        return self._stopped_by_cap

    @property
    def rounds_completed(self) -> int:
        return len(self._rounds_meta)

    async def _query_round_cap(self) -> int | None:
        if not self.cfg.early_stop_on_pass or self._get_round_cap is None:
            return None
        res = self._get_round_cap()
        if inspect.isawaitable(res):
            res = await res
        return None if res is None else int(res)

    def _recompute_first_pass_round(self) -> int | None:
        for r in self._rounds_meta:
            if not r.get("infra_error") and bool(r.get("passed", float(r["reward"]) >= 1.0)):
                return int(r["round"])
        return None

    def truncate_to_round(self, cap: int) -> tuple[float, dict[str, Any]]:
        """Discard rounds strictly after ``cap`` and reflection summaries at/after ``cap``."""
        cap = int(cap)
        before = len(self._rounds_meta)
        self._rounds_meta = [r for r in self._rounds_meta if int(r["round"]) <= cap]
        self._summaries = [s for s in self._summaries if int(s["round"]) < cap]
        dropped_rounds = max(0, before - len(self._rounds_meta))
        self._trimmed_rounds += dropped_rounds
        if self._stopped_by_cap is None or cap < self._stopped_by_cap:
            self._stopped_by_cap = cap
        if len(self._rounds_meta) < self.cfg.num_rounds or dropped_rounds > 0:
            self._early_stopped = True
        self._first_pass_round = self._recompute_first_pass_round()
        return self._compute_episode_outcome()

    def export_round_checkpoint(self, *, include_done: bool = False) -> dict[str, Any] | None:
        """Export lightweight round-boundary state for cross-step carry-over.

        Safe to call after closing any active inner container. Returns ``None``
        if the episode hit an infra error, already finished (unless
        ``include_done=True``), or has not yet completed at least one solve
        round.
        """
        if self._infra:
            return None
        if self.done:
            if not include_done or not self._rounds_meta:
                return None
            return {
                "kind": "meta_reflective",
                "round": int(self._round),
                "phase": "done",
                "completed_rounds": len(self._rounds_meta),
                "keep_max_round": int(max(int(r["round"]) for r in self._rounds_meta)),
                "keep_reflect_at_max": True,
                "summaries": copy.deepcopy(self._summaries),
                "rounds_meta": copy.deepcopy(self._rounds_meta),
                "reflect_base_msgs": [],
                "reflect_prompt_msg": None,
                "first_pass_round": self._first_pass_round,
                "stopped_by_cap": self._stopped_by_cap,
                "early_stopped": self._early_stopped,
                "trimmed_rounds": self._trimmed_rounds,
            }
        if self._phase == "reflect":
            if not self._rounds_meta or self._reflect_prompt_msg is None:
                return None
            return {
                "kind": "meta_reflective",
                "round": int(self._round),
                "phase": "reflect",
                "completed_rounds": len(self._rounds_meta),
                "keep_max_round": int(self._round),
                "keep_reflect_at_max": False,
                "summaries": copy.deepcopy(self._summaries),
                "rounds_meta": copy.deepcopy(self._rounds_meta),
                "reflect_base_msgs": copy.deepcopy(self._reflect_base_msgs),
                "reflect_prompt_msg": copy.deepcopy(self._reflect_prompt_msg),
                "first_pass_round": self._first_pass_round,
                "stopped_by_cap": self._stopped_by_cap,
                "early_stopped": self._early_stopped,
                "trimmed_rounds": self._trimmed_rounds,
            }
        if self._phase == "solve":
            if self._round <= 0 or not self._rounds_meta:
                return None
            completed_max = int(self._round) - 1
            rounds_meta = [
                copy.deepcopy(r) for r in self._rounds_meta if int(r["round"]) <= completed_max
            ]
            if not rounds_meta:
                return None
            summaries = [
                copy.deepcopy(s) for s in self._summaries if int(s["round"]) <= completed_max
            ]
            first_pass = None
            for r in rounds_meta:
                if not r.get("infra_error") and bool(r.get("passed", float(r["reward"]) >= 1.0)):
                    first_pass = int(r["round"])
                    break
            return {
                "kind": "meta_reflective",
                "round": int(self._round),
                "phase": "solve",
                "completed_rounds": len(rounds_meta),
                "keep_max_round": completed_max,
                "keep_reflect_at_max": True,
                "summaries": summaries,
                "rounds_meta": rounds_meta,
                "reflect_base_msgs": [],
                "reflect_prompt_msg": None,
                "first_pass_round": first_pass,
                "stopped_by_cap": self._stopped_by_cap,
                "early_stopped": self._early_stopped,
                "trimmed_rounds": self._trimmed_rounds,
            }
        return None

    def restore_round_checkpoint(self, state: dict[str, Any]) -> None:
        """Restore a previously exported checkpoint before calling ``reset()``."""
        if self._inner is not None or self.done:
            raise RuntimeError("cannot restore checkpoint onto an active or finished MetaHarnessEnv")
        if state.get("kind") != "meta_reflective":
            raise ValueError(f"unsupported checkpoint kind: {state.get('kind')!r}")
        phase = str(state["phase"])
        if phase not in ("solve", "reflect", "done"):
            raise ValueError(f"unsupported checkpoint phase: {phase!r}")
        self._round = int(state["round"])
        self._phase = phase
        self._summaries = copy.deepcopy(state.get("summaries") or [])
        self._rounds_meta = copy.deepcopy(state.get("rounds_meta") or [])
        self._reflect_base_msgs = copy.deepcopy(state.get("reflect_base_msgs") or [])
        self._reflect_prompt_msg = copy.deepcopy(state.get("reflect_prompt_msg"))
        self._first_pass_round = state.get("first_pass_round")
        self._stopped_by_cap = state.get("stopped_by_cap")
        self._early_stopped = bool(state.get("early_stopped", False))
        self._trimmed_rounds = int(state.get("trimmed_rounds", 0))
        if phase == "done":
            self.done = True
            self._resuming = False
        else:
            self._resuming = True

    async def reset(self) -> None:
        if self._inner is not None or self.done:
            raise RuntimeError("MetaHarnessEnv instances are single-use")
        if self._resuming:
            self._resuming = False
            if self.cfg.early_stop_on_pass:
                cap = await self._query_round_cap()
                if cap is not None:
                    if self._phase == "solve" and self._round > cap:
                        self.truncate_to_round(cap)
                        self._finalize_episode()
                        return
                    if self._phase == "reflect" and self._round >= cap:
                        self.truncate_to_round(cap)
                        self._finalize_episode()
                        return
            if self._phase == "reflect":
                self.tools = []
                return
            await self._start_round(self._round)
            return
        await self._start_round(0)

    async def _start_round(self, round_idx: int) -> None:
        self._round = round_idx
        self._phase = "solve"
        self._reflect_base_msgs = []
        self._reflect_prompt_msg = None
        injected = format_injected_summaries(self._summaries) if self._summaries else ""
        self._inner = self._make_inner_env(round_idx, injected)
        await self._inner.reset()
        # Some inner harnesses (e.g. ClaudeCodeEnv) populate .tools during reset().
        self.tools = getattr(self._inner, "tools", [])

    def _build_reflect_messages(
        self,
        base_msgs: list[dict[str, Any]],
        reflect_msg: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Close any dangling assistant tool_calls (e.g. after Submitted) before appending user feedback."""
        msgs = list(base_msgs)
        if msgs and msgs[-1].get("role") == "assistant" and msgs[-1].get("tool_calls"):
            for call in msgs[-1]["tool_calls"]:
                fn = call.get("function") or {}
                msgs.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", "0"),
                    "name": fn.get("name", "bash"),
                    "content": "Submission received for evaluation.",
                })
        if msgs and msgs[-1].get("role") == "user":
            msgs[-1] = {
                **msgs[-1],
                "content": f"{msgs[-1]['content']}\n\n{reflect_msg['content']}",
            }
        else:
            msgs.append(reflect_msg)
        return msgs

    def messages(self, aggressiveness: int = 0) -> list[dict[str, Any]]:
        if self._phase == "solve":
            return self._inner.messages(aggressiveness)
        assert self._reflect_prompt_msg is not None
        base = self._reflect_base_msgs
        if aggressiveness == 0:
            return self._build_reflect_messages(base, self._reflect_prompt_msg)
        if aggressiveness == 1:
            trimmed = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in base]
            return self._build_reflect_messages(trimmed, self._reflect_prompt_msg)
        if aggressiveness == 2:
            head = base[:2]
            tail = base[-6:] if len(base) > 8 else base[2:]
            trimmed = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in head + tail]
            return self._build_reflect_messages(trimmed, self._reflect_prompt_msg)
        if aggressiveness == 3:
            head = base[:2]
            tail = base[-2:] if len(base) > 4 else base[2:]
            trimmed = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in head + tail]
            return self._build_reflect_messages(trimmed, self._reflect_prompt_msg)
        return self._build_reflect_messages(base[:2], self._reflect_prompt_msg)

    def _round_approaching_budget(self) -> bool:
        if self._renderer is None or self._prompt_budget <= 0 or not hasattr(self._renderer, "encode"):
            return False
        limit = self._prompt_budget - self.cfg.summary_reserve_tokens
        if limit <= 0:
            return False
        msgs = self._inner.messages(0)
        approx_chars = sum(
            len(str(m.get("content", ""))) + len(str(m.get("reasoning_content", "")))
            for m in msgs
        )
        if approx_chars < limit * 2:
            return False
        try:
            ids = self._renderer.encode(msgs, self.tools)
        except Exception:
            return False
        return len(ids) >= limit

    async def step(self, text: str, *, truncated: bool = False):
        if self.done:
            raise RuntimeError("step after MetaHarnessEnv episode ended")

        if self._phase == "solve":
            out = await self._inner.step(text, truncated=truncated)
            self.tools = getattr(self._inner, "tools", self.tools)
            if not out.done and self._round_approaching_budget():
                prev_tool_results = list(getattr(out, "tool_results", []) or [])
                out = await self._inner.finish(PROMPT_OVER_BUDGET)
                if not getattr(out, "tool_results", None):
                    out.tool_results = prev_tool_results
            if not out.done:
                out.metrics["meta/round"] = float(self._round)
                out.metrics["meta/phase_reflect"] = 0.0
                return out
            return await self._on_round_finished(out, reason="round_complete")

        # ── phase == "reflect" ──
        summary_text, format_ok = parse_reflection_summary(
            text, self.cfg.max_summary_chars, truncated=truncated
        )
        last_round = self._rounds_meta[-1]
        last_round["summary"] = summary_text
        last_round["summary_chars"] = len(summary_text)
        last_round["summary_format_ok"] = format_ok
        self._summaries.append({
            "round": self._round,
            "reward": last_round["reward"],
            "summary": summary_text,
        })
        turn_metrics = {
            "meta/round": float(self._round),
            "meta/phase_reflect": 1.0,
            "meta/summary_chars": float(len(summary_text)),
            "format_ok": float(format_ok),
            "n_invalid_calls": float(not format_ok),
        }
        if self.cfg.early_stop_on_pass:
            cap = await self._query_round_cap()
            if cap is not None and self._round >= cap:
                self.truncate_to_round(cap)
                return self._finalize_episode(
                    extra_metrics=turn_metrics,
                    tool_results=[("reflection", summary_text)],
                )
        if self._round + 1 < self.cfg.num_rounds:
            await self._start_round(self._round + 1)
            return _new_step_output(0.0, False, [("reflection", summary_text)], turn_metrics)
        return self._finalize_episode(
            extra_metrics=turn_metrics,
            tool_results=[("reflection", summary_text)],
        )

    async def _on_round_finished(self, inner_out: Any, *, reason: str):
        env_sum = self._inner.summary() if hasattr(self._inner, "summary") else {}
        self._reflect_base_msgs = self._inner.messages(0)
        await self._close_inner()

        reward = float(inner_out.reward)
        infra = bool(inner_out.infra_error)
        round_passed = is_round_passed(
            inner_out.metrics, env_sum, reward, infra_error=infra
        )
        self._rounds_meta.append({
            "round": self._round,
            "reward": reward,
            "passed": round_passed,
            "infra_error": infra,
            "exit_status": env_sum.get("exit_status") or reason,
            "turns": env_sum.get("turns", 0),
            "grade": env_sum.get("grade"),
            "model_patch": env_sum.get("model_patch", ""),
        })
        base_metrics = {
            **dict(inner_out.metrics or {}),
            "meta/round": float(self._round),
            "meta/phase_reflect": 0.0,
        }
        tool_results = list(getattr(inner_out, "tool_results", []) or [])
        if infra:
            self._infra = True
            self._infra_detail = str(inner_out.metrics.get("infra_error_detail", ""))
            return self._finalize_episode(
                extra_metrics=base_metrics,
                tool_results=tool_results,
            )

        passed = self.cfg.early_stop_on_pass and round_passed
        if passed and self._first_pass_round is None:
            self._first_pass_round = self._round

        if self.cfg.early_stop_on_pass:
            remote_cap = await self._query_round_cap()
            cap: int | None = self._round if passed else remote_cap
            if passed and remote_cap is not None:
                cap = min(cap, remote_cap)
            if cap is not None and self._round >= cap:
                if self._round > cap:
                    self.truncate_to_round(cap)
                else:
                    self._stopped_by_cap = cap
                    self._early_stopped = True
                return self._finalize_episode(
                    extra_metrics=base_metrics,
                    tool_results=tool_results,
                )

        need_reflect = (self._round + 1 < self.cfg.num_rounds) or self.cfg.summarize_final_round
        if not need_reflect:
            return self._finalize_episode(
                extra_metrics=base_metrics,
                tool_results=tool_results,
            )

        feedback = format_rl_feedback(
            env_sum, reward, reason, max_chars=self.cfg.max_feedback_chars
        )
        self._reflect_prompt_msg = {
            "role": "user",
            "content": REFLECTION_PROMPT_TEMPLATE.format(
                round_num=self._round + 1,
                num_rounds=self.cfg.num_rounds,
                feedback=feedback,
                max_chars=self.cfg.max_summary_chars,
                status_word="PASSED" if round_passed else "FAILED",
            ),
        }
        self._phase = "reflect"
        step_metrics = {
            **base_metrics,
            f"meta/r{self._round}_reward": reward,
        }
        return _new_step_output(
            0.0,
            False,
            tool_results,
            step_metrics,
        )

    def _compute_episode_outcome(
        self,
        extra_metrics: dict[str, Any] | None = None,
    ) -> tuple[float, dict[str, Any]]:
        rs = [float(r["reward"]) for r in self._rounds_meta]
        if self._infra:
            total_reward, increments = 0.0, [0.0] * len(rs)
            round_returns = [0.0] * len(rs)
        else:
            total_reward, increments = compute_incremental_discounted_reward(
                rs, gamma=self.cfg.reward_gamma
            )
            round_returns = compute_round_discounted_returns(
                rs, gamma=self.cfg.reward_gamma
            )
        any_resolved = bool(rs) and any(r >= 1.0 for r in rs)
        final_resolved = bool(rs) and rs[-1] >= 1.0
        any_passed = bool(self._rounds_meta) and any(
            bool(r.get("passed", float(r["reward"]) >= 1.0)) for r in self._rounds_meta
        )
        sum_chars = [r["summary_chars"] for r in self._rounds_meta if "summary_chars" in r]

        metrics: dict[str, Any] = {
            **(extra_metrics or {}),
            "episode/reward": total_reward,
            "resolved": float(any_resolved),
            "correct": None if self._infra else any_resolved,
            "meta/rounds_completed": float(len(rs)),
            "meta/any_resolved": float(any_resolved),
            "meta/final_resolved": float(final_resolved),
            "meta/passed": float(any_passed),
            "meta/early_stopped": float(self._early_stopped),
        }
        if self._stopped_by_cap is not None:
            metrics["meta/stopped_by_cap"] = float(self._stopped_by_cap)
        if self._first_pass_round is not None:
            metrics["meta/first_pass_round"] = float(self._first_pass_round)
        if self._trimmed_rounds:
            metrics["meta/trimmed_rounds"] = float(self._trimmed_rounds)
        if sum_chars:
            metrics["meta/summary_chars_mean"] = sum(sum_chars) / len(sum_chars)
        for i, (raw_r, inc_r, ret_r) in enumerate(zip(rs, increments, round_returns)):
            metrics[f"meta/r{i}_reward"] = raw_r
            metrics[f"meta/r{i}_resolved"] = float(raw_r >= 1.0)
            metrics[f"meta/r{i}_increment"] = inc_r
            metrics[f"meta/r{i}_return"] = ret_r
        if self._infra and self._infra_detail:
            metrics["infra_error_detail"] = self._infra_detail
        return total_reward, metrics

    def _finalize_episode(
        self,
        extra_metrics: dict[str, Any] | None = None,
        tool_results: list | None = None,
    ):
        self.done = True
        self._phase = "done"
        total_reward, metrics = self._compute_episode_outcome(extra_metrics)
        return _new_step_output(total_reward, True, tool_results or [], metrics, self._infra)

    async def finish(self, reason: str = ""):
        """Handle trainer-initiated early termination cleanly."""
        if self.done:
            return self._finalize_episode()
        if self._phase == "solve" and self._inner is not None:
            out = await self._inner.finish(reason)
            env_sum = self._inner.summary() if hasattr(self._inner, "summary") else {}
            await self._close_inner()
            round_passed = is_round_passed(
                getattr(out, "metrics", None), env_sum, float(out.reward), infra_error=bool(out.infra_error)
            )
            self._rounds_meta.append({
                "round": self._round,
                "reward": float(out.reward),
                "passed": round_passed,
                "infra_error": bool(out.infra_error),
                "exit_status": env_sum.get("exit_status") or reason,
                "turns": env_sum.get("turns", 0),
                "grade": env_sum.get("grade"),
                "model_patch": env_sum.get("model_patch", ""),
            })
            if out.infra_error:
                self._infra = True
                self._infra_detail = str(out.metrics.get("infra_error_detail", ""))
            elif self.cfg.early_stop_on_pass and round_passed:
                if self._first_pass_round is None:
                    self._first_pass_round = self._round
        return self._finalize_episode()

    def _best_patch(self) -> str:
        if not self._rounds_meta:
            return ""
        best = max(self._rounds_meta, key=lambda r: (float(r["reward"]), int(r["round"])))
        return str(best.get("model_patch") or "")

    def summary(self) -> dict[str, Any]:
        rs = [float(r["reward"]) for r in self._rounds_meta]
        total_reward, increments = (
            (0.0, [0.0] * len(rs))
            if self._infra
            else compute_incremental_discounted_reward(rs, gamma=self.cfg.reward_gamma)
        )
        round_returns = (
            [0.0] * len(rs)
            if self._infra
            else compute_round_discounted_returns(rs, gamma=self.cfg.reward_gamma)
        )
        return {
            "meta_harness": "reflective",
            "harness": self._inner_harness_name or "unknown",
            "num_rounds": self.cfg.num_rounds,
            "reward_gamma": self.cfg.reward_gamma,
            "early_stop_on_pass": self.cfg.early_stop_on_pass,
            "early_stopped": self._early_stopped,
            "stopped_by_cap": self._stopped_by_cap,
            "first_pass_round": self._first_pass_round,
            "trimmed_rounds": self._trimmed_rounds,
            "reward": total_reward,
            "round_rewards": rs,
            "round_increments": increments,
            "round_returns": round_returns,
            "any_resolved": bool(rs) and any(r >= 1.0 for r in rs),
            "final_resolved": bool(rs) and rs[-1] >= 1.0,
            "infra_error": self._infra,
            "rounds": self._rounds_meta,
            "summaries": self._summaries,
            "model_patch": self._best_patch(),
        }

    async def _close_inner(self) -> None:
        inner, self._inner = self._inner, None
        if inner is not None and hasattr(inner, "close"):
            await inner.close()

    async def close(self) -> None:
        await self._close_inner()
