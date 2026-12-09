"""Orthogonal meta-harness registry and runner.

``harness`` selects the inner single-episode agent loop (e.g. ``mini_swe_agent``,
``claude_code``, ``arl_agent``). ``meta_harness`` selects an optional outer
orchestrator wrapped around any compatible inner harness (e.g. ``reflective``).
"""

from __future__ import annotations

from dataclasses import dataclass, is_dataclass, replace
from typing import Any, Callable

from .compatibility import HarnessCompatibilityError, ResolvedPair
from .meta_reflective import MetaHarnessConfig, MetaHarnessEnv
from .registry import HarnessSpec, get_harness


@dataclass(frozen=True)
class MetaHarnessSpec:
    name: str
    display_name: str
    aliases: tuple[str, ...] = ()
    operations: tuple[str, ...] = ("collect", "train", "evaluate")
    interfaces: tuple[str, ...] = ("agent_messages",)
    run_fn: Callable[..., Any] | None = None


def normalize_meta_harness(name: str | None) -> str:
    """Normalize empty / 'none' values to '' (disabled)."""
    if name is None:
        return ""
    cleaned = name.strip()
    return "" if cleaned.lower() in ("", "none", "null") else cleaned


async def _run_reflective(
    spec: HarnessSpec,
    *,
    tasks,
    source,
    sampling_client,
    renderer,
    params,
    operation: str,
    env_name: str | None = None,
    uid_prefix: str = "",
    log_turns: bool = False,
    meta_cfg: MetaHarnessConfig | None = None,
):
    cfg = meta_cfg if meta_cfg is not None else MetaHarnessConfig.from_dict(
        getattr(params, "meta_config", None)
    )
    training = operation in ("collect", "train")
    from arl.agent.rollout import run_agent_rollout

    with spec.env_factory(
        tasks=tasks,
        source=source,
        params=params,
        operation=operation,
        env_name=env_name,
    ) as make_inner:
        class MetaSource:
            def task_key(self, task):
                return source.task_key(task)

            def make_env(self, task, uid):
                return MetaHarnessEnv(
                    make_inner_env=lambda round_idx, injected_context: make_inner(
                        task, f"{uid}-iter{round_idx}", injected_context=injected_context
                    ),
                    cfg=cfg,
                    renderer=renderer,
                    prompt_budget=params.prompt_budget,
                    inner_harness_name=spec.name,
                )

        rollout_params = params
        if is_dataclass(params) and hasattr(params, "meta_early_stop"):
            rollout_params = replace(
                params,
                meta_early_stop=bool(cfg.early_stop_on_pass),
                meta_rounds=int(cfg.num_rounds),
            )

        return await run_agent_rollout(
            tasks,
            MetaSource(),
            sampling_client,
            renderer,
            rollout_params,
            train=training,
            uid_prefix=uid_prefix,
            log_turns=log_turns,
        )


_META_HARNESSES: tuple[MetaHarnessSpec, ...] = (
    MetaHarnessSpec(
        name="reflective",
        display_name="Multi-round reflective meta-harness",
        aliases=("iterative_reflective", "4round_reflective"),
        operations=("collect", "train", "evaluate"),
        interfaces=("agent_messages",),
        run_fn=_run_reflective,
    ),
)


def list_meta_harnesses() -> tuple[MetaHarnessSpec, ...]:
    return _META_HARNESSES


def get_meta_harness(name: str) -> MetaHarnessSpec:
    cleaned = normalize_meta_harness(name)
    for spec in _META_HARNESSES:
        if cleaned in (spec.name, *spec.aliases):
            return spec
    available = ", ".join(s.name for s in _META_HARNESSES)
    raise ValueError(f"unknown meta_harness {name!r}; available: {available} (or empty/none)")


def resolve_meta_harness(
    meta_harness: str | None,
    pair: ResolvedPair,
    *,
    check_inner_support: bool = True,
) -> MetaHarnessSpec | None:
    """Validate that ``meta_harness`` is compatible with the resolved (env, harness, operation)."""
    cleaned = normalize_meta_harness(meta_harness)
    if not cleaned:
        return None
    spec = get_meta_harness(cleaned)
    if pair.operation not in spec.operations:
        raise HarnessCompatibilityError(
            f"meta_harness {spec.name!r} does not support operation {pair.operation!r}"
        )
    if pair.interface not in spec.interfaces:
        raise HarnessCompatibilityError(
            f"meta_harness {spec.name!r} requires interface in {spec.interfaces}, "
            f"got {pair.interface!r} for ({pair.env}, {pair.harness})"
        )
    if check_inner_support:
        inner = get_harness(pair.harness)
        module = inner.load()
        if not hasattr(module, "env_factory"):
            raise HarnessCompatibilityError(
                f"harness {inner.name!r} does not implement env_factory() required by meta_harness {spec.name!r}"
            )
    return spec


async def run_with_meta_harness(
    harness: HarnessSpec | str,
    *,
    meta_harness: str | None = "",
    tasks,
    source,
    sampling_client,
    renderer,
    params,
    operation: str,
    env_name: str | None = None,
    uid_prefix: str = "",
    log_turns: bool = False,
    meta_cfg: MetaHarnessConfig | None = None,
):
    """Run ``harness`` directly or wrapped by ``meta_harness``."""
    spec = get_harness(harness) if isinstance(harness, str) else harness
    cleaned = normalize_meta_harness(meta_harness)
    if not cleaned:
        return await spec.run(
            tasks=tasks,
            source=source,
            sampling_client=sampling_client,
            renderer=renderer,
            params=params,
            operation=operation,
            env_name=env_name,
            uid_prefix=uid_prefix,
            log_turns=log_turns,
        )
    meta = get_meta_harness(cleaned)
    if operation not in meta.operations:
        raise HarnessCompatibilityError(
            f"meta_harness {meta.name!r} does not support operation {operation!r}"
        )
    assert meta.run_fn is not None
    return await meta.run_fn(
        spec,
        tasks=tasks,
        source=source,
        sampling_client=sampling_client,
        renderer=renderer,
        params=params,
        operation=operation,
        env_name=env_name,
        uid_prefix=uid_prefix,
        log_turns=log_turns,
        meta_cfg=meta_cfg,
    )
