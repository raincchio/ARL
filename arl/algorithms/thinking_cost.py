"""Linear cost of sampled reasoning tokens, independent of task reward."""
import math


def validate_thinking_cost(cfg):
    free = getattr(cfg, "think_cost_free_tokens", 0)
    if not isinstance(free, int) or isinstance(free, bool) or free < 0:
        raise ValueError("think_cost_free_tokens must be an integer >= 0")
    cap = getattr(cfg, "think_cost_cap", 0.0)
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap < 0:
        raise ValueError("think_cost_cap must be a finite number >= 0")
    correct_only = getattr(cfg, "think_cost_correct_only", False)
    if not isinstance(correct_only, bool):
        raise ValueError("think_cost_correct_only must be a bool")
    lam = cfg.think_cost_lambda
    if not math.isfinite(lam):
        raise ValueError("think_cost_lambda must be finite")
    if lam and not cfg.enable_thinking:
        raise ValueError("thinking cost requires enable_thinking=True")


def trajectory_thinking_cost(
    total_think_tokens: int,
    lam: float,
    free_tokens: int = 0,
    cap: float = 0.0,
) -> float:
    """Compute trajectory-level thinking cost once per task from total valid thinking tokens.

    When ``cap > 0``, clamps ``abs(cost)`` to ``cap`` (preserving sign: negative ``lam``
    rewards thinking up to ``+cap``; positive ``lam`` penalizes thinking up to ``-cap``).
    """
    if lam == 0:
        return 0.0
    raw = float(lam) * max(0, int(total_think_tokens) - int(free_tokens)) / 8192.0
    if cap and raw != 0.0:
        limit = float(cap)
        if raw > limit:
            return limit
        if raw < -limit:
            return -limit
    return raw


def thinking_cost(resp, tokenizer, lam, free_tokens=0, cap=0.0):
    """Return (sampled thinking token count, signed cost subtracted from reward).

    Qwen thinking renderers open <think> in the prompt. Count completion tokens
    before </think>; when truncated without a closing tag, count the whole prefix.
    Exclude forced transition text via the sampler's loss mask. No decoding or
    re-tokenization of generated text, so counts retain the sampled token boundaries.
    """
    if lam == 0:
        return 0, 0.0
    if tokenizer is None:
        raise ValueError("thinking cost requires a tokenizer")
    end = list(tokenizer.encode("</think>", add_special_tokens=False))
    if not end:
        raise ValueError("tokenizer returned an empty </think> sequence")
    tokens = resp.tokens
    stop = next((i for i in range(len(tokens) - len(end) + 1)
                 if tokens[i:i + len(end)] == end), len(tokens))
    start = 0
    opening = list(tokenizer.encode("<think>", add_special_tokens=False))
    if opening and tokens[:len(opening)] == opening:
        start = len(opening)
    mask = resp.maybe_mask
    if mask is not None and len(mask) != len(tokens):
        raise ValueError("thinking cost: loss mask and response token lengths differ")
    count = sum(1 for i in range(start, stop) if mask is None or mask[i] > 0)
    return count, trajectory_thinking_cost(count, lam, free_tokens, cap=cap)
