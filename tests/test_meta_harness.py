"""Unit tests for the orthogonal meta_harness + harness architecture."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from arl.harnesses import (
    HarnessCompatibilityError,
    get_harness,
    get_meta_harness,
    list_meta_harnesses,
    normalize_meta_harness,
    resolve_meta_harness,
    resolve_pair,
    run_with_meta_harness,
)
from arl.harnesses.meta_reflective import (
    InjectedUserEnv,
    MetaHarnessConfig,
    MetaHarnessEnv,
    compute_incremental_discounted_reward,
    compute_round_discounted_returns,
    compute_round_increments,
    format_rl_feedback,
    parse_reflection_summary,
)


class _FakeInnerEnv:
    """Minimal AgentEnv mimicking MiniEnv/ClaudeCodeEnv with pre-reset injected_context."""

    def __init__(
        self,
        *,
        round_idx: int,
        injected_context: str = "",
        reward: float = 0.0,
        rl_feedback: str = "",
        infra_error: bool = False,
        turns_to_submit: int = 2,
        patch: str = "",
        dangling_submit_tool_call: bool = True,
    ):
        self.round_idx = round_idx
        self.injected_context = injected_context
        self.target_reward = reward
        self.rl_feedback = rl_feedback
        self.infra_error = infra_error
        self.turns_to_submit = turns_to_submit
        self.patch = patch or f"diff-round-{round_idx}"
        self.dangling_submit_tool_call = dangling_submit_tool_call
        self.tools = [{"type": "function", "function": {"name": "bash"}}]
        self.done = False
        self.closed = False
        self.finish_reasons: list[str] = []
        self.turns = 0
        self.agent = SimpleNamespace(messages=[])

    async def reset(self):
        user_text = "Solve issue #42"
        if self.injected_context:
            user_text = f"{user_text}\n\n{self.injected_context}"
        self.agent.messages = [
            {"role": "system", "content": "SYSTEM PROMPT"},
            {"role": "user", "content": user_text},
        ]

    def messages(self, aggressiveness: int = 0):
        return [dict(m) for m in self.agent.messages if m.get("role") != "exit"]

    async def step(self, text: str, *, truncated: bool = False):
        self.turns += 1
        submitting = self.turns >= self.turns_to_submit
        self.agent.messages.append({
            "role": "assistant",
            "content": "",
            "reasoning_content": f"thinking round {self.round_idx} turn {self.turns}",
            "tool_calls": [{
                "id": str(self.turns),
                "type": "function",
                "function": {"name": "bash", "arguments": {"command": "submit" if submitting else "pytest"}},
            }],
        })
        if submitting:
            if not self.dangling_submit_tool_call:
                self.agent.messages.append({
                    "role": "tool",
                    "tool_call_id": str(self.turns),
                    "name": "bash",
                    "content": "ok",
                })
            self.agent.messages.append({"role": "exit", "content": "", "extra": {"exit_status": "Submitted"}})
            return await self.finish("Submitted")
        self.agent.messages.append({
            "role": "tool",
            "tool_call_id": str(self.turns),
            "name": "bash",
            "content": f"stdout turn {self.turns}",
        })
        return SimpleNamespace(
            reward=0.0, done=False, tool_results=[("tool", "ok")],
            metrics={"format_ok": 1.0, "n_invalid_calls": 0}, infra_error=False,
        )

    async def finish(self, reason: str = ""):
        self.done = True
        self.finish_reasons.append(reason)
        return SimpleNamespace(
            reward=0.0 if self.infra_error else self.target_reward,
            done=True,
            tool_results=[],
            metrics={"resolved": float(self.target_reward >= 1.0), "format_ok": 1.0},
            infra_error=self.infra_error,
        )

    def summary(self):
        return {
            "turns": self.turns,
            "exit_status": self.finish_reasons[-1] if self.finish_reasons else "Submitted",
            "model_patch": self.patch,
            "grade": {
                "resolved": self.target_reward >= 1.0,
                "rl_feedback": self.rl_feedback,
            },
        }

    async def close(self):
        self.closed = True


class IncrementalRewardTests(unittest.TestCase):
    def test_discounted_positive_incremental_rewards(self):
        gamma = 0.8
        total, incs = compute_incremental_discounted_reward([1, 1, 1, 1], gamma)
        self.assertAlmostEqual(total, 1.0)
        self.assertEqual(incs, [1.0, 0.0, 0.0, 0.0])

        # Oscillating [1, 0, 1, 0] must not earn double reward.
        total, incs = compute_incremental_discounted_reward([1, 0, 1, 0], gamma)
        self.assertAlmostEqual(total, 1.0)
        self.assertEqual(incs, [1.0, 0.0, 0.0, 0.0])

        total, incs = compute_incremental_discounted_reward([0, 1, 1, 1], gamma)
        self.assertAlmostEqual(total, gamma)
        self.assertEqual(incs, [0.0, gamma, 0.0, 0.0])

        total, incs = compute_incremental_discounted_reward([0, 0, 1, 1], gamma)
        self.assertAlmostEqual(total, gamma ** 2)
        self.assertEqual(incs, [0.0, 0.0, gamma ** 2, 0.0])

        total, incs = compute_incremental_discounted_reward([0, 0, 0, 1], gamma)
        self.assertAlmostEqual(total, gamma ** 3)
        self.assertEqual(incs, [0.0, 0.0, 0.0, gamma ** 3])

        total, incs = compute_incremental_discounted_reward([0, 0, 0, 0], gamma)
        self.assertAlmostEqual(total, 0.0)
        self.assertEqual(incs, [0.0, 0.0, 0.0, 0.0])

    def test_round_discounted_return_to_go(self):
        gamma = 0.8
        # Raw rewards [1, 2, 3, 4] -> increments [1, 1, 1, 1] -> per-round discounted returns:
        # G0 = 1 + g + g^2 + g^3, G1 = 1 + g + g^2, G2 = 1 + g, G3 = 1
        self.assertEqual(compute_round_increments([1, 2, 3, 4]), [1.0, 1.0, 1.0, 1.0])
        rets = compute_round_discounted_returns([1, 2, 3, 4], gamma)
        expected = [
            1.0 + gamma + gamma ** 2 + gamma ** 3,
            1.0 + gamma + gamma ** 2,
            1.0 + gamma,
            1.0,
        ]
        for a, b in zip(rets, expected):
            self.assertAlmostEqual(a, b)

        # No increment after R0 -> R0 gets 1.0, R1+ get 0.0.
        self.assertEqual(compute_round_discounted_returns([1, 1, 1, 1], gamma), [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(compute_round_discounted_returns([1, 0, 1, 0], gamma), [1.0, 0.0, 0.0, 0.0])

        # Pass at R1 -> R0 gets gamma, R1 gets 1.0, R2+ get 0.0.
        rets_r1 = compute_round_discounted_returns([0, 1, 1, 1], gamma)
        for a, b in zip(rets_r1, [gamma, 1.0, 0.0, 0.0]):
            self.assertAlmostEqual(a, b)

        # Pass at R2 -> R0 gets gamma^2, R1 gets gamma, R2 gets 1.0.
        rets_r2 = compute_round_discounted_returns([0, 0, 1], gamma)
        for a, b in zip(rets_r2, [gamma ** 2, gamma, 1.0]):
            self.assertAlmostEqual(a, b)

    def test_continuous_incremental_rewards(self):
        total, incs = compute_incremental_discounted_reward([0.2, 0.5, 0.4, 0.9], gamma=0.8)
        expected = [0.2, 0.3 * 0.8, 0.0, 0.4 * (0.8 ** 3)]
        for a, b in zip(incs, expected):
            self.assertAlmostEqual(a, b)
        self.assertAlmostEqual(total, sum(expected))
        rets = compute_round_discounted_returns([0.2, 0.5, 0.4, 0.9], gamma=0.8)
        self.assertAlmostEqual(rets[0], total)
        self.assertAlmostEqual(rets[1], 0.3 + 0.4 * (0.8 ** 2))
        self.assertAlmostEqual(rets[2], 0.4 * 0.8)
        self.assertAlmostEqual(rets[3], 0.4)


class FormattingAndParsingTests(unittest.TestCase):
    def test_format_rl_feedback_reads_grade_field_directly(self):
        fb = format_rl_feedback(
            {"exit_status": "Submitted", "grade": {"resolved": False, "rl_feedback": "FAILED test_foo.py::test_bar"}},
            reward=0.0, exit_reason="Submitted", max_chars=200,
        )
        self.assertIn("Outcome: FAILED", fb)
        self.assertIn("FAILED test_foo.py::test_bar", fb)

        fb_empty = format_rl_feedback(
            {"exit_status": "LimitsExceeded", "grade": {"resolved": False, "error": "empty patch"}},
            reward=0.0, exit_reason="LimitsExceeded", max_chars=200,
        )
        self.assertIn("empty patch", fb_empty)

    def test_parse_reflection_summary_strips_think_and_caps_chars(self):
        raw = (
            "<think>Long private reasoning that should never be injected into next round.</think>\n"
            "<summary>\nStatus: FAILED\nTried: edited a.py\nNext: check b.py\n</summary>"
        )
        summary, ok = parse_reflection_summary(raw, max_chars=200)
        self.assertTrue(ok)
        self.assertNotIn("private reasoning", summary)
        self.assertIn("Tried: edited a.py", summary)

        qwen_raw = "private thought\n</think>\n<summary>Status: PASSED\nTried: fixed bug</summary>"
        qwen_summary, qwen_ok = parse_reflection_summary(qwen_raw, max_chars=200)
        self.assertTrue(qwen_ok)
        self.assertNotIn("private thought", qwen_summary)
        self.assertIn("fixed bug", qwen_summary)

        plain_summary, plain_ok = parse_reflection_summary("<summary>Plain concise summary</summary>", max_chars=200)
        self.assertTrue(plain_ok)
        self.assertEqual(plain_summary, "Plain concise summary")

        unclosed, ok_unclosed = parse_reflection_summary("<think>still thinking", max_chars=200, truncated=True)
        self.assertFalse(ok_unclosed)
        self.assertEqual(unclosed, "(empty summary)")

        bad = '<summary>hi</summary><tool_call>{"name":"bash","arguments":{"command":"ls"}}</tool_call>'
        _, ok_bad = parse_reflection_summary(bad, max_chars=200)
        self.assertFalse(ok_bad)

        over = "<summary>" + ("x" * 300) + "</summary>"
        short, ok_over = parse_reflection_summary(over, max_chars=100)
        self.assertFalse(ok_over)
        self.assertLessEqual(len(short), 100)
        self.assertTrue(short.endswith("..."))


class MetaHarnessEnvTests(unittest.IsolatedAsyncioTestCase):
    async def test_four_rounds_all_summaries_carried_and_no_fourth_summary(self):
        rewards = [0.0, 0.0, 1.0, 1.0]
        feedbacks = [
            "R0 rl_feedback: AssertionError in parser",
            "R1 rl_feedback: KeyError in resolver",
            "R2 rl_feedback: All 12 tests passed",
            "R3 rl_feedback: All 12 tests passed",
        ]
        created: list[_FakeInnerEnv] = []

        def make_inner(r: int, injected_context: str):
            env = _FakeInnerEnv(
                round_idx=r,
                injected_context=injected_context,
                reward=rewards[r],
                rl_feedback=feedbacks[r],
                turns_to_submit=2,
            )
            created.append(env)
            return env

        cfg = MetaHarnessConfig(
            num_rounds=4, reward_gamma=0.8, max_summary_chars=200, early_stop_on_pass=False
        )
        meta = MetaHarnessEnv(make_inner, cfg, inner_harness_name="mini_swe_agent")
        await meta.reset()

        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].injected_context, "")
        self.assertNotIn("<previous_round_summaries>", meta.messages()[1]["content"])
        self.assertEqual(meta.messages()[0]["content"], "SYSTEM PROMPT")

        for r in range(4):
            out1 = await meta.step("turn1")
            self.assertFalse(out1.done)
            self.assertEqual(out1.metrics["meta/phase_reflect"], 0.0)

            out2 = await meta.step("turn2")
            self.assertTrue(created[r].closed, f"round {r} container must close immediately")

            if r < 3:
                self.assertFalse(out2.done)
                reflect_msgs = meta.messages(0)
                self.assertEqual(reflect_msgs[-2]["role"], "tool")
                self.assertEqual(reflect_msgs[-1]["role"], "user")
                self.assertIn(feedbacks[r], reflect_msgs[-1]["content"])

                out_ref = await meta.step(f"<think>internal</think><summary>Summary-R{r}</summary>")
                self.assertFalse(out_ref.done)
                self.assertEqual(out_ref.metrics["meta/phase_reflect"], 1.0)
                self.assertEqual(out_ref.metrics["format_ok"], 1.0)

                next_msgs = meta.messages(0)
                self.assertEqual(next_msgs[0]["content"], "SYSTEM PROMPT")
                for prev in range(r + 1):
                    self.assertIn(f"Summary-R{prev}", next_msgs[1]["content"])
                self.assertNotIn("internal", next_msgs[1]["content"])
            else:
                self.assertTrue(out2.done)
                self.assertAlmostEqual(out2.reward, 0.8 ** 2)
                self.assertEqual(out2.metrics["correct"], True)
                self.assertEqual(out2.metrics["meta/any_resolved"], 1.0)
                self.assertEqual(out2.metrics["meta/final_resolved"], 1.0)
                self.assertEqual(out2.metrics["meta/r0_resolved"], 0.0)
                self.assertEqual(out2.metrics["meta/r1_resolved"], 0.0)
                self.assertEqual(out2.metrics["meta/r2_resolved"], 1.0)
                self.assertEqual(out2.metrics["meta/r3_resolved"], 1.0)

        self.assertEqual(len(created), 4)
        summary = meta.summary()
        self.assertEqual(summary["meta_harness"], "reflective")
        self.assertEqual(summary["harness"], "mini_swe_agent")
        self.assertEqual(len(summary["summaries"]), 3)
        self.assertEqual(summary["model_patch"], "diff-round-3")

    async def test_injected_user_env_generic_fallback_works_with_meta_harness(self):
        def make_inner(r: int, injected_context: str):
            raw = _FakeInnerEnv(round_idx=r, reward=1.0 if r == 1 else 0.0, rl_feedback="err", turns_to_submit=1)
            return InjectedUserEnv(raw, injected_context) if injected_context else raw

        meta = MetaHarnessEnv(make_inner, MetaHarnessConfig(num_rounds=2, reward_gamma=0.8), inner_harness_name="arl_agent")
        await meta.reset()
        self.assertFalse((await meta.step("r0")).done)
        self.assertFalse((await meta.step("<summary>Generic-S0</summary>")).done)
        self.assertEqual(meta.messages(0)[0]["content"], "SYSTEM PROMPT")
        self.assertIn("Generic-S0", meta.messages(0)[1]["content"])
        out = await meta.step("r1")
        self.assertTrue(out.done)
        self.assertAlmostEqual(out.reward, 0.8)

    async def test_initial_summaries_can_be_injected_into_round_zero(self):
        meta = MetaHarnessEnv(
            lambda r, inj: _FakeInnerEnv(round_idx=r, injected_context=inj, reward=1.0, turns_to_submit=1),
            MetaHarnessConfig(num_rounds=1),
            initial_summaries=["Seed hint from external memory"],
        )
        await meta.reset()
        self.assertIn("Seed hint from external memory", meta.messages()[1]["content"])
        out = await meta.step("submit")
        self.assertTrue(out.done)
        self.assertAlmostEqual(out.reward, 1.0)

    async def test_budget_guard_closes_round_and_compression_keeps_reflect_alive(self):
        class _CountingRenderer:
            def encode(self, msgs, tools):
                total_chars = sum(len(str(m.get("content", ""))) for m in msgs)
                return list(range(total_chars // 2))

        created: list[_FakeInnerEnv] = []

        def make_inner(r: int, inj: str):
            env = _FakeInnerEnv(round_idx=r, injected_context=inj, reward=1.0 if r == 1 else 0.0,
                                rl_feedback="feedback-" + str(r), turns_to_submit=5)
            created.append(env)
            return env

        cfg = MetaHarnessConfig(num_rounds=2, reward_gamma=0.8, summary_reserve_tokens=10)
        meta = MetaHarnessEnv(make_inner, cfg, renderer=_CountingRenderer(), prompt_budget=25)
        await meta.reset()
        out = await meta.step("turn1")
        self.assertFalse(out.done)
        self.assertEqual(created[0].finish_reasons, ["prompt over budget"])
        self.assertTrue(created[0].closed)
        for a in range(5):
            msgs = meta.messages(a)
            self.assertEqual(msgs[-1]["role"], "user")
            self.assertIn("feedback-0", msgs[-1]["content"])
        self.assertLessEqual(len(meta.messages(4)), len(meta.messages(0)))

    async def test_infra_error_aborts_episode_and_closes_container(self):
        created: list[_FakeInnerEnv] = []

        def make_inner(r: int, inj: str):
            env = _FakeInnerEnv(round_idx=r, injected_context=inj, reward=0.0, infra_error=(r == 1), turns_to_submit=1)
            created.append(env)
            return env

        meta = MetaHarnessEnv(make_inner, MetaHarnessConfig(num_rounds=4))
        await meta.reset()
        self.assertFalse((await meta.step("r0")).done)
        self.assertFalse((await meta.step("<summary>s0</summary>")).done)
        out = await meta.step("r1-infra")
        self.assertTrue(out.done)
        self.assertTrue(out.infra_error)
        self.assertIsNone(out.metrics["correct"])
        self.assertEqual(out.reward, 0.0)
        self.assertEqual(len(created), 2)
        self.assertTrue(all(e.closed for e in created))


class OrthogonalMetaHarnessRegistryTests(unittest.IsolatedAsyncioTestCase):
    def test_meta_harness_registry_aliases_and_normalization(self):
        self.assertEqual(normalize_meta_harness(""), "")
        self.assertEqual(normalize_meta_harness(None), "")
        self.assertEqual(normalize_meta_harness("none"), "")
        self.assertEqual(normalize_meta_harness("NONE"), "")
        self.assertEqual(normalize_meta_harness("reflective"), "reflective")
        self.assertIn("reflective", [s.name for s in list_meta_harnesses()])
        self.assertIs(get_meta_harness("iterative_reflective"), get_meta_harness("reflective"))
        with self.assertRaisesRegex(ValueError, "unknown meta_harness"):
            get_meta_harness("nonexistent")

    def test_resolve_meta_harness_orthogonal_across_harnesses(self):
        with patch("arl.harnesses.mini_swe.check_dependencies"), patch("arl.harnesses.claude_code.check_dependencies"):
            for env, harness in (
                ("swe", "mini_swe_agent"),
                ("programbench", "mini_swe_agent"),
                ("swe", "claude_code"),
                ("cuda", "arl_agent"),
            ):
                for op in ("collect", "train", "evaluate"):
                    pair = resolve_pair(env, harness, operation=op, model_backend="local")
                    self.assertIsNone(resolve_meta_harness("", pair))
                    self.assertIsNone(resolve_meta_harness("none", pair))
                    meta = resolve_meta_harness("reflective", pair)
                    self.assertEqual(meta.name, "reflective")

            # A harness without env_factory() fails closed when paired with meta_harness.
            direct_pair = resolve_pair("ifeval", "direct", operation="train", model_backend="local")
            with self.assertRaises(HarnessCompatibilityError):
                resolve_meta_harness("reflective", direct_pair)

    def test_experiment_plan_accepts_orthogonal_meta_harness_and_preserves_identity(self):
        from arl.experiments.config import from_dict

        with patch("arl.harnesses.mini_swe.check_dependencies"), patch("arl.harnesses.claude_code.check_dependencies"):
            plain = from_dict({
                "models": {"p": {"name": "policy"}},
                "train": {"env": "swe", "harness": "mini_swe_agent", "model": "p"},
            }).plan("train")
            self.assertEqual(plain.meta_harness, "")
            self.assertNotIn("meta_harness", plain.identity)

            wrapped = from_dict({
                "models": {"p": {"name": "policy"}},
                "train": {
                    "env": "swe",
                    "harness": "claude_code",
                    "meta_harness": "reflective",
                    "model": "p",
                    "options": {"meta_rounds": 4, "meta_reward_gamma": 0.8},
                },
            }).plan("train")
            self.assertEqual(wrapped.harness, "claude_code")
            self.assertEqual(wrapped.meta_harness, "reflective")
            self.assertEqual(wrapped.identity["harness"], "claude_code")
            self.assertEqual(wrapped.identity["meta_harness"], "reflective")

    async def test_run_with_meta_harness_passthrough_and_delegation(self):
        fake_spec = SimpleNamespace(name="fake", run=AsyncMock(return_value="direct-ok"))
        res = await run_with_meta_harness(
            fake_spec, meta_harness="", tasks=[], source=None, sampling_client=None,
            renderer=None, params=None, operation="train", env_name="coding.swe",
        )
        self.assertEqual(res, "direct-ok")
        fake_spec.run.assert_awaited_once()

        fake_spec.run.reset_mock()
        res_none = await run_with_meta_harness(
            fake_spec, meta_harness="none", tasks=[], source=None, sampling_client=None,
            renderer=None, params=None, operation="evaluate", env_name="coding.swe",
        )
        self.assertEqual(res_none, "direct-ok")

        mock_meta_run = AsyncMock(return_value="meta-ok")
        fake_meta = SimpleNamespace(name="reflective", operations=("train",), run_fn=mock_meta_run)
        with patch("arl.harnesses.meta.get_meta_harness", return_value=fake_meta):
            res_meta = await run_with_meta_harness(
                fake_spec, meta_harness="reflective", tasks=["t1"], source=None,
                sampling_client=None, renderer=None, params=None, operation="train",
                env_name="coding.swe",
            )
        self.assertEqual(res_meta, "meta-ok")
        mock_meta_run.assert_awaited_once()

    def test_swe10_cli_and_configurations_forward_meta_harness(self):
        from pathlib import Path
        import script.swe10 as swe10

        argv = swe10.normalize_key_values([
            "harness=mini_swe_agent",
            "meta_harness=reflective",
            "meta_rounds=4",
            "meta_reward_gamma=0.8",
            "meta_max_summary_chars=600",
            "eval_meta_harness=none",
        ])
        args = swe10.parser().parse_args(argv)
        self.assertEqual(args.harness, "mini_swe_agent")
        self.assertEqual(args.meta_harness, "reflective")
        self.assertEqual(args.eval_meta_harness, "none")
        self.assertEqual(args.meta_rounds, 4)
        self.assertAlmostEqual(args.meta_reward_gamma, 0.8)
        self.assertEqual(args.meta_max_summary_chars, 600)

        with patch.object(swe10, "context_limits", return_value=(65536, 55296)):
            configs = swe10.configurations(args, Path("/tmp/fake-run"))
        self.assertEqual(configs["train"]["train"]["meta_harness"], "reflective")
        self.assertEqual(configs["train"]["train"]["options"]["meta_rounds"], 4)
        self.assertAlmostEqual(configs["train"]["train"]["options"]["meta_reward_gamma"], 0.8)
        self.assertEqual(configs["train"]["train"]["options"]["meta_max_summary_chars"], 600)
        self.assertTrue(configs["train"]["train"]["options"]["meta_early_stop_on_pass"])
        self.assertTrue(configs["train"]["train"]["options"]["meta_refill_on_early_stop"])
        self.assertEqual(configs["train"]["train"]["options"]["meta_max_refills"], 1)
        self.assertTrue(configs["train"]["train"]["options"]["meta_filter_zero_signal"])
        self.assertTrue(configs["train"]["train"]["options"]["meta_filter_r0_all_pass"])
        self.assertTrue(configs["train"]["train"]["options"]["meta_filter_all_fail"])
        # eval_meta_harness=none disables meta_harness in baseline & evaluate stages.
        self.assertNotIn("meta_harness", configs["baseline"]["evaluate"])
        self.assertNotIn("meta_harness", configs["evaluate"]["evaluate"])

        # Omitting eval_meta_harness also defaults to plain inner harness in eval, while
        # explicit eval_meta_harness=reflective still opts in.
        default_args = swe10.parser().parse_args(
            swe10.normalize_key_values([
                "harness=mini_swe_agent",
                "meta_harness=reflective",
                "meta_early_stop_on_pass=False",
                "meta_refill_on_early_stop=False",
                "meta_max_refills=0",
                "meta_filter_zero_signal=False",
                "meta_filter_r0_all_pass=False",
                "meta_filter_all_fail=False",
            ])
        )
        self.assertEqual(default_args.eval_meta_harness, "none")
        self.assertFalse(default_args.meta_early_stop_on_pass)
        self.assertFalse(default_args.meta_refill_on_early_stop)
        self.assertEqual(default_args.meta_max_refills, 0)
        self.assertFalse(default_args.meta_filter_zero_signal)
        self.assertFalse(default_args.meta_filter_r0_all_pass)
        self.assertFalse(default_args.meta_filter_all_fail)
        with patch.object(swe10, "context_limits", return_value=(65536, 55296)):
            default_cfgs = swe10.configurations(default_args, Path("/tmp/fake-run"))
        self.assertNotIn("meta_harness", default_cfgs["baseline"]["evaluate"])
        self.assertNotIn("meta_harness", default_cfgs["evaluate"]["evaluate"])
        self.assertFalse(default_cfgs["train"]["train"]["options"]["meta_early_stop_on_pass"])
        self.assertFalse(default_cfgs["train"]["train"]["options"]["meta_refill_on_early_stop"])
        self.assertEqual(default_cfgs["train"]["train"]["options"]["meta_max_refills"], 0)
        self.assertFalse(default_cfgs["train"]["train"]["options"]["meta_filter_zero_signal"])
        self.assertFalse(default_cfgs["train"]["train"]["options"]["meta_filter_r0_all_pass"])
        self.assertFalse(default_cfgs["train"]["train"]["options"]["meta_filter_all_fail"])

        optin_args = swe10.parser().parse_args(
            swe10.normalize_key_values([
                "harness=mini_swe_agent",
                "meta_harness=reflective",
                "eval_meta_harness=reflective",
            ])
        )
        with patch.object(swe10, "context_limits", return_value=(65536, 55296)):
            optin_cfgs = swe10.configurations(optin_args, Path("/tmp/fake-run"))
        self.assertEqual(optin_cfgs["baseline"]["evaluate"]["meta_harness"], "reflective")
        self.assertEqual(optin_cfgs["evaluate"]["evaluate"]["meta_harness"], "reflective")


class MetaEarlyStopAndRefillTests(unittest.IsolatedAsyncioTestCase):
    async def test_early_stop_on_pass_default_skips_reflection_and_remaining_rounds(self):
        created: list[_FakeInnerEnv] = []
        rewards = [0.0, 1.0, 0.0, 0.0]

        def make_inner(r: int, inj: str):
            env = _FakeInnerEnv(round_idx=r, injected_context=inj, reward=rewards[r], turns_to_submit=1)
            created.append(env)
            return env

        cfg = MetaHarnessConfig(num_rounds=4, reward_gamma=0.8)
        self.assertTrue(cfg.early_stop_on_pass)
        self.assertTrue(cfg.refill_on_early_stop)

        meta = MetaHarnessEnv(make_inner, cfg, inner_harness_name="mini_swe_agent")
        await meta.reset()
        # Round 0 fails -> enters reflection.
        out0 = await meta.step("r0")
        self.assertFalse(out0.done)
        out_ref0 = await meta.step("<summary>S0</summary>")
        self.assertFalse(out_ref0.done)
        # Round 1 passes -> stops immediately without reflection, never creates Round 2/3.
        out1 = await meta.step("r1")
        self.assertTrue(out1.done)
        self.assertAlmostEqual(out1.reward, 0.8)
        self.assertEqual(out1.metrics["meta/rounds_completed"], 2.0)
        self.assertEqual(out1.metrics["meta/early_stopped"], 1.0)
        self.assertEqual(out1.metrics["meta/first_pass_round"], 1.0)
        self.assertEqual(len(created), 2)
        self.assertEqual(len(meta.summary()["summaries"]), 1)

    async def test_binary_pass_fail_signal_ignores_partial_numeric_reward(self):
        from arl.harnesses.meta_reflective import is_round_passed

        # Explicit grade["resolved"] / metrics["correct"] drives pass vs fail directly.
        self.assertFalse(is_round_passed({"resolved": 0.0}, {"grade": {"resolved": False}}, 0.9))
        self.assertTrue(is_round_passed({"resolved": 0.0}, {"grade": {"resolved": True}}, 0.5))
        self.assertTrue(is_round_passed({"correct": True}, {}, 0.5))
        self.assertFalse(is_round_passed({"correct": True}, {}, 1.0, infra_error=True))
        self.assertTrue(is_round_passed({}, {}, 1.0))
        self.assertFalse(is_round_passed({}, {}, 0.8))

    def _make_fake_renderer(self):
        class _FakeRenderer:
            tokenizer = None

            def stop_token_ids(self):
                return []

            def encode(self, msgs, tools):
                # Deterministic unique token sequence per message list, preserving prefix extension.
                ids: list[int] = [1]
                for m in msgs:
                    role_id = {"system": 2, "user": 3, "assistant": 4, "tool": 5}.get(m.get("role"), 6)
                    ids.append(role_id)
                    content = str(m.get("content", ""))
                    ids.extend(10 + (ord(ch) % 50) for ch in content[:24])
                return ids

            def fit(self, env, prompt_budget, max_aggressiveness):
                ids = self.encode(env.messages(0), env.tools)
                return ids, str(ids), 0

            def continue_prompt(self, env, prompt_ids, prompt_text, last_resp_ids, prompt_budget):
                # Extend previous sequence when still in the same round (same user message).
                msgs = env.messages(0)
                if len(msgs) >= 3 and msgs[-1].get("role") in ("tool", "user"):
                    new_ids = list(prompt_ids) + list(last_resp_ids) + [7, 8]
                    return new_ids, str(new_ids)
                return None

            def decode(self, tokens):
                return "<summary>S</summary>" if tokens == [99, 98] else "act"

        return _FakeRenderer()

    async def test_group_cap_async_trimming_preserves_router_replay_and_grpo_alignment(self):
        import numpy as np
        from arl.agent.rollout import RolloutParams, run_agent_rollout
        from arl.algorithms.ppo_data import finalize_ppo_data
        from arl.algorithms.rollout_data import validate_rollout
        from arl.models.types import SampledSequence

        # 1 task, 2 siblings:
        #   sibling 0 (slow): takes 3 turns in R0, then PASSES R0 (reward=1.0).
        #   sibling 1 (fast): takes 1 turn in R0 (fails 0.0), reflects, runs R1 (fails 0.0)
        #                     before sibling 0 finishes R0 -> must be trimmed back to R0!
        class _FakeWaveSampler:
            async def submit_and_poll(self, requests, timeout=1.0, abort=()):
                out = []
                for req in requests:
                    # Emit routed_experts covering prompt + response to test router_replay preservation.
                    toks = [11, 12]
                    seq_len = len(req.prompt_ids) + len(toks)
                    routing = np.arange(seq_len * 2, dtype=np.int16).reshape(seq_len, 2)
                    out.append((
                        req.extras["req_id"],
                        SampledSequence(
                            tokens=toks,
                            logprobs=[-0.1, -0.2],
                            stop_reason="stop",
                            routed_experts=routing,
                        ),
                    ))
                return out

        class _Source:
            def task_key(self, task):
                return task

            def make_env(self, task, uid):
                sib = int(uid.rsplit("-", 1)[-1])
                cfg = MetaHarnessConfig(num_rounds=4, reward_gamma=0.8, early_stop_on_pass=True)

                def make_inner(r: int, inj: str):
                    if sib == 0:
                        return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=1.0, turns_to_submit=3)
                    return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=0.0, turns_to_submit=1)

                return MetaHarnessEnv(make_inner, cfg, inner_harness_name="mini_swe_agent")

        params = RolloutParams(
            gen_cap=64,
            prompt_budget=4096,
            group_size=2,
            extra_samples=0,
            poll_seconds=0.01,
            meta_early_stop=True,
            meta_rounds=4,
            format_reward_weight=0.1,
        )
        res = await run_agent_rollout(
            ["task-0"], _Source(), _FakeWaveSampler(), self._make_fake_renderer(), params, train=True
        )
        validate_rollout(res)
        self.assertEqual(res.group_caps, {0: 0})
        self.assertEqual(res.completed_rounds, 2)
        self.assertEqual(len(res.trajs), 2)
        for t in res.trajs:
            self.assertEqual(t.env.rounds_completed, 1)
            self.assertEqual(t.episode_metrics["meta/rounds_completed"], 1.0)
            self.assertEqual(len(t.datums), 1)
            # Router replay trace must survive dropping the reflection turn & R1!
            re_arr = t.datums[0].loss_fn_inputs["routed_experts"].to_numpy()
            self.assertEqual(re_arr.shape[0], t.datums[0].model_input.length)
        # Sibling 0 passed R0 (reward 1.0); Sibling 1 trimmed back to R0 (reward 0.0).
        by_tid = {t.tid: t for t in res.trajs}
        self.assertAlmostEqual(by_tid[0].reward, 1.0)
        self.assertAlmostEqual(by_tid[1].reward, 0.0)
        self.assertGreater(by_tid[1].trimmed_rounds, 0)

        data, adv_metrics = finalize_ppo_data(
            res.datums, res.returns, groups=res.groups, units=res.units,
            whiten=True, whiten_std=False, group_adv_std=False,
            response_correctness=res.correctness,
        )
        self.assertEqual(adv_metrics["ppo/adv_zero_frac"], 0.0)
        self.assertEqual(len(data), 2)

    async def test_per_round_return_to_go_splits_datums_reflect_to_next_round_and_preserves_routing(self):
        import numpy as np
        from arl.agent.rollout import RolloutParams, run_agent_rollout
        from arl.algorithms.ppo_data import finalize_ppo_data
        from arl.algorithms.rollout_data import validate_rollout
        from arl.models.types import SampledSequence

        gamma = 0.8

        class _FakeWaveSampler:
            async def submit_and_poll(self, requests, timeout=1.0, abort=()):
                out = []
                for req in requests:
                    toks = [11, 12]
                    seq_len = len(req.prompt_ids) + len(toks)
                    routing = np.arange(seq_len * 2, dtype=np.int16).reshape(seq_len, 2)
                    out.append((
                        req.extras["req_id"],
                        SampledSequence(
                            tokens=toks,
                            logprobs=[-0.1, -0.2],
                            stop_reason="stop",
                            routed_experts=routing,
                        ),
                    ))
                return out

        # 1 task, 2 siblings, 4 rounds, early_stop_on_pass=False:
        #   sibling 0: raw rewards [1, 2, 3, 4] -> deltas [1, 1, 1, 1] -> G = [2.952, 2.44, 1.8, 1.0]
        #   sibling 1: raw rewards [1, 1, 1, 1] -> deltas [1, 0, 0, 0] -> G = [1.0, 0.0, 0.0, 0.0]
        class _Source:
            def task_key(self, task):
                return task

            def make_env(self, task, uid):
                sib = int(uid.rsplit("-", 1)[-1])
                cfg = MetaHarnessConfig(num_rounds=4, reward_gamma=gamma, early_stop_on_pass=False)
                rws = [1.0, 2.0, 3.0, 4.0] if sib == 0 else [1.0, 1.0, 1.0, 1.0]

                def make_inner(r: int, inj: str):
                    return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=rws[r], turns_to_submit=1)

                return MetaHarnessEnv(make_inner, cfg, inner_harness_name="mini_swe_agent")

        params = RolloutParams(
            gen_cap=64,
            prompt_budget=4096,
            group_size=2,
            extra_samples=0,
            poll_seconds=0.01,
            meta_early_stop=False,
            meta_rounds=4,
            format_reward_weight=0.0,
        )
        res = await run_agent_rollout(
            ["task-0"], _Source(), _FakeWaveSampler(), self._make_fake_renderer(), params, train=True
        )
        validate_rollout(res)

        # Verify router_replay survives on EVERY split datum (both solve and reflect).
        for d in res.datums:
            re_arr = d.loss_fn_inputs["routed_experts"].to_numpy()
            self.assertEqual(re_arr.shape[0], d.model_input.length)

        # Map (tid, round) -> (group, return, correct, datum_count).
        # Round 0 has 1 datum (solve only); Rounds 1..3 each have 2 datums (preceding reflect + solve).
        by_unit: dict[tuple[int, int], tuple[tuple, float, bool | None, int]] = {}
        for g, u, ret, corr in zip(res.groups, res.units, res.returns, res.correctness):
            prev = by_unit.get(u)
            if prev is None:
                by_unit[u] = (g, ret, corr, 1)
            else:
                self.assertEqual(prev[0], g)
                self.assertAlmostEqual(prev[1], ret)
                self.assertEqual(prev[2], corr)
                by_unit[u] = (g, ret, corr, prev[3] + 1)

        expected_s0 = compute_round_discounted_returns([1.0, 2.0, 3.0, 4.0], gamma)
        expected_s1 = [1.0, 0.0, 0.0, 0.0]
        for r in range(4):
            exp_g = (0,) if r == 0 else (0, r)
            exp_cnt = 1 if r == 0 else 2
            g0, ret0, corr0, cnt0 = by_unit[(0, r)]
            g1, ret1, corr1, cnt1 = by_unit[(1, r)]
            self.assertEqual(g0, exp_g)
            self.assertEqual(g1, exp_g)
            self.assertEqual(cnt0, exp_cnt)
            self.assertEqual(cnt1, exp_cnt)
            self.assertAlmostEqual(ret0, expected_s0[r])
            self.assertAlmostEqual(ret1, expected_s1[r])
            self.assertTrue(corr0)
            self.assertEqual(corr1, r == 0)

        data, adv_metrics = finalize_ppo_data(
            res.datums, res.returns, groups=res.groups, units=res.units,
            whiten=True, whiten_std=False, group_adv_std=False,
            response_correctness=res.correctness,
        )
        self.assertEqual(adv_metrics["ppo/adv_zero_frac"], 0.0)
        self.assertEqual(len(data), len(res.datums))

    async def test_dynamic_refill_max_one_refill_and_zero_signal_filtering_waves_and_async_rpc(self):
        from arl.agent.rollout import RolloutParams, run_agent_rollout
        from arl.algorithms.curriculum import CurriculumConfig, TaskCurriculumScheduler
        from arl.algorithms.rollout_data import validate_rollout
        from arl.grpo import GRPOConfig, _effective_meta_harness
        from arl.models.dist_sampling import DistributedSamplingClient
        from arl.models.types import SampledSequence

        # Verify eval_meta_harness default in GRPOConfig.
        gcfg = GRPOConfig(model_name="m", log_path="/tmp/x", meta_harness="reflective")
        self.assertEqual(_effective_meta_harness(gcfg, evaluate=False), "reflective")
        self.assertEqual(_effective_meta_harness(gcfg, evaluate=True), "")
        self.assertEqual(gcfg.meta_max_refills, 1)
        self.assertTrue(gcfg.meta_filter_zero_signal)
        gcfg_eval = GRPOConfig(
            model_name="m", log_path="/tmp/x", meta_harness="reflective", eval_meta_harness="reflective"
        )
        self.assertEqual(_effective_meta_harness(gcfg_eval, evaluate=True), "reflective")

        # 6 candidate tasks, batch_size=2, group_size=2, extra_samples=1, meta_rounds=4,
        # curriculum_max_refills=1 -> target_rounds = 16, max admitted = 2 * (1 + 1) = 4!
        # Task 0: R0 all-pass (zero GRPO signal -> filtered from datums, triggers 1 refill, mastered!)
        # Tasks 1..5: R0 partial-pass (sibling 0 passes R0, sibling 1 fails -> has signal, 2 rounds/group).
        class _Source:
            def task_key(self, task):
                return task

            def make_env(self, task, uid):
                sib = int(uid.rsplit("-", 1)[-1])
                cfg = MetaHarnessConfig(num_rounds=4, reward_gamma=0.8, early_stop_on_pass=True)

                def make_inner(r: int, inj: str):
                    if task == "task-0":
                        rw = 1.0  # all-pass -> zero signal
                    else:
                        rw = 1.0 if sib == 0 else 0.0
                    return _FakeInnerEnv(round_idx=r, injected_context=inj, reward=rw, turns_to_submit=1)

                return MetaHarnessEnv(make_inner, cfg, inner_harness_name="mini_swe_agent")

        class _WaveSampler:
            async def submit_and_poll(self, requests, timeout=1.0, abort=()):
                return [
                    (req.extras["req_id"], SampledSequence(tokens=[11, 12], logprobs=[-0.1, -0.1], stop_reason="stop"))
                    for req in requests
                ]

        class _FakeDistributedSampler(DistributedSamplingClient):
            def __init__(self):
                self.engine = None

            def begin_affinity_scope(self):
                return "scope0"

            async def end_affinity_scope(self, scope):
                return None

            def _with_affinity(self, request, origin):
                return request

            async def _one(self, request):
                return SampledSequence(tokens=[11, 12], logprobs=[-0.1, -0.1], stop_reason="stop")

        tasks = [f"task-{i}" for i in range(6)]
        for sampler in (_WaveSampler(), _FakeDistributedSampler()):
            params = RolloutParams(
                gen_cap=64,
                prompt_budget=4096,
                group_size=2,
                extra_samples=1,
                poll_seconds=0.01,
                shard_trajectories=True,
                meta_early_stop=True,
                meta_rounds=4,
                refill_target_rounds=16,
                refill_max_active_groups=2,
                curriculum_max_refills=1,
                curriculum_filter_zero_signal=True,
            )
            res = await run_agent_rollout(
                tasks, _Source(), sampler, self._make_fake_renderer(), params, train=True
            )
            validate_rollout(res)
            # Hard per-slot refill cap of 1: 2 initial + 2 refill = 4 groups max!
            self.assertEqual(res.admitted_groups, 4)
            self.assertEqual(res.cancelled_groups, [])
            # Task 0 (group 0) had zero signal (R0 all-pass) -> filtered out of datums!
            self.assertEqual(res.filtered_zero_signal_groups, 1)
            self.assertNotIn((0,), res.groups)
            self.assertIn((1,), res.groups)
            # Raw completed rounds = 4 groups * 2 rounds = 8; effective rounds = 3 signal groups * 2 = 6.
            self.assertEqual(res.completed_rounds, 8)
            self.assertEqual(res.effective_completed_rounds, 6)

            # Feed into TaskCurriculumScheduler and verify Task 0 is mastered & downweighted.
            sched = TaskCurriculumScheduler(
                n_tasks=6, num_epochs=2, seed=0, cfg=CurriculumConfig(meta_rounds=4, max_refills_per_slot=1)
            )
            cm = sched.record_batch_outcomes(
                list(range(6)),
                admitted_groups=res.admitted_groups,
                cancelled_groups=res.cancelled_groups,
                group_outcomes=res.group_outcomes,
                batch_size=2,
            )
            self.assertEqual(sched.tasks_consumed, 4)
            self.assertTrue(sched.records[0].mastered)
            self.assertAlmostEqual(sched.records[0].weight, 0.25)
            self.assertAlmostEqual(cm["curriculum/batch_zero_signal_frac"], 0.25)
            self.assertEqual(cm["curriculum/batch_refill_tasks"], 2.0)

    async def test_group_selection_coordinator_cap_locking_and_refill_cancellation(self):
        """Unit-test _GroupSelection + RoundBudgetController async cap lock & budget cancellation."""
        from arl.models.sampling_rpc import _GroupSelection

        # batch_size=2, group_size=2, extra_samples=1 (total=3), meta_rounds=4, max_refills=1 -> target=16.
        coord = _GroupSelection(
            2, 3, True,
            early_stop_on_pass=True,
            meta_rounds=4,
            target_rounds=16,
            max_active_groups=2,
            total_tasks=4,
            max_refills_per_slot=1,
            filter_zero_signal=True,
        )
        self.assertEqual(coord.admitted_count, 2)
        self.assertEqual(coord.active_groups, {0, 1})

        # Group 0: sibling 0 passes at round 0 -> locks cap=0.
        cap = await coord.dispatch("report_pass", [0, 0], 0)
        self.assertEqual(cap, 0)
        self.assertEqual(await coord.dispatch("get_cap", [0], 1), 0)

        # Even if another sibling reports pass at round 2 later, cap stays 0.
        self.assertEqual(await coord.dispatch("report_pass", [0, 2], 1), 0)

        # Group 0 finishes with 2 winners (1 pass, 1 fail -> has signal, 2 effective rounds) -> admits refill group 2.
        await coord.dispatch("complete", [0, 0, True, 1, 0, 1.0], 0)
        await coord.dispatch("complete", [0, 1, True, 2, None, 0.0], 1)
        dec0 = await coord.dispatch("wait", [0], 0)
        self.assertEqual(dec0["keep"], [0, 1])
        self.assertEqual(coord.completed_rounds, 2)
        self.assertEqual(coord.admitted_count, 3)
        self.assertEqual(await coord.dispatch("wait_admit", [2], 1), {"group": 2, "budget_reached": False})

        # Complete groups 1 and 2 with full 4 rounds each with signal (8 + 8 = 16 -> total 18 >= 16).
        for gi in (1, 2):
            await coord.dispatch("complete", [gi, gi * 3, True, 4, 3, 0.512], 0)
            await coord.dispatch("complete", [gi, gi * 3 + 1, True, 4, None, 0.0], 1)

        self.assertTrue(coord.budget_reached)
        self.assertTrue(coord.admission_closed)
        self.assertGreaterEqual(coord.completed_rounds, 16)
        self.assertEqual(
            await coord.dispatch("wait_admit", [coord.admitted_count], 1),
            {"group": None, "budget_reached": True},
        )
        for cg in coord.cancelled_groups:
            dec_c = await coord.dispatch("wait", [cg], 0)
            self.assertEqual(dec_c, {"keep": [], "reason": "refill_budget_reached"})


if __name__ == "__main__":
    unittest.main()
