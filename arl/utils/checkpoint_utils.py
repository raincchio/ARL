"""Local checkpointing, replacing tinker_cookbook.checkpoint_utils.

Checkpoints are directories under ``{log_path}/checkpoints/{name}`` containing a
full HF ``policy/`` checkpoint (the sampler weights) and, for ``kind="both"``,
DeepSpeed optimizer/engine state. Only the latest optimizer state is retained;
older policy weights remain available. A ``{log_path}/checkpoints.jsonl`` index
records each checkpoint so the loop can resume.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import shutil
from typing import Any

from arl.utils.distributed import all_reduce_max

logger = logging.getLogger(__name__)


def _index_path(log_path: str) -> str:
    return os.path.join(log_path, "checkpoints.jsonl")


def load_checkpoints_file(log_path: str) -> list[dict[str, Any]]:
    path = _index_path(log_path)
    if not os.path.isfile(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def get_last_checkpoint(log_path: str) -> dict[str, Any] | None:
    ckpts = load_checkpoints_file(log_path)
    # Prefer the highest batch with a resumable optimizer state.
    resumable = [c for c in ckpts if c.get("state_path")
                 and os.path.isdir(os.path.join(c["state_path"], "ds_state"))]
    if not resumable:
        return None
    return max(resumable, key=lambda c: c.get("batch", -1))


def _append_index(log_path: str, record: dict[str, Any]) -> None:
    # Under SPMD only rank 0 writes the index (all ranks save their own DeepSpeed
    # shard + participate in the collective weight consolidation, but a single
    # process owns the shared jsonl to avoid interleaved/corrupt lines).
    if os.environ.get("RANK", "0") != "0":
        return
    # A short append on ENOSPC would corrupt the index for future saves/readers.
    _rewrite_index(log_path, [*load_checkpoints_file(log_path), record])


def _rewrite_index(log_path: str, records: list[dict[str, Any]]) -> None:
    """Overwrite the index with ``records`` (rank 0 only)."""
    if os.environ.get("RANK", "0") != "0":
        return
    path = _index_path(log_path)
    with open(path + ".tmp", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    os.replace(path + ".tmp", path)


def _prune_optimizer_states(log_path: str, state_path: str) -> None:
    """Drop older DeepSpeed state only after the new checkpoint is complete."""
    if os.environ.get("RANK", "0") != "0":
        return
    records = load_checkpoints_file(log_path)
    previous = {c["state_path"] for c in records
                if c.get("state_path") and c["state_path"] != state_path}
    for path in previous:
        state_dir = os.path.join(path, "ds_state")
        if os.path.isdir(state_dir):
            shutil.rmtree(state_dir)
        latest = os.path.join(path, "latest")
        if os.path.isfile(latest):
            os.remove(latest)
        logger.info(f"[checkpoint] removed old optimizer state -> {path}")
    for record in records:
        if record.get("state_path") in previous:
            record["state_path"] = ""
    _rewrite_index(log_path, records)


def _prune_keep_best(log_path: str, keep_best_n: int) -> None:
    """Keep top-scored checkpoints plus the latest resumable checkpoint.

    Only checkpoints saved with a numeric ``score`` are pruning candidates;
    unscored ones (e.g. ``final``) and the latest resumable one are always kept.
    The losers' whole checkpoint
    directory (policy + any optimizer state) is removed and the index rewritten.
    Rank 0 only (it owns the shared index + on-disk files).
    """
    if os.environ.get("RANK", "0") != "0" or keep_best_n <= 0:
        return
    ckpts = load_checkpoints_file(log_path)
    # The latest resumable checkpoint must survive even if its score is low.
    ranked = [c for c in ckpts if isinstance(c.get("score"), (int, float))
              and not c.get("state_path")]
    others = [c for c in ckpts if not isinstance(c.get("score"), (int, float))
              or c.get("state_path")]
    ranked.sort(key=lambda c: c["score"], reverse=True)
    keep, drop = ranked[:keep_best_n], ranked[keep_best_n:]
    for c in drop:
        ckpt_dir = os.path.dirname(c.get("sampler_path", ""))  # parent of policy/
        if ckpt_dir:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            logger.info(f"[checkpoint] pruned {c.get('name')} (score={c['score']:.4f})")
    _rewrite_index(log_path, others + keep)


def _heldout_score_key(row: dict[str, Any], batch: int) -> tuple[str, float, tuple[float, float, float, int]] | None:
    """Extract comparable heldout evaluation score tuple from an async_eval/done record.

    Prefers ``eval/mean_pass_at_1``, falling back to ``eval/resolved_rate`` then
    ``eval/reward_mean``. Returns ``None`` if no finite numeric score is present.
    """
    def _num(key: str) -> float | None:
        v = row.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return float(v)
        return None

    p1 = _num("eval/mean_pass_at_1")
    rr = _num("eval/resolved_rate")
    rw = _num("eval/reward_mean")
    if p1 is not None:
        metric, primary = "eval/mean_pass_at_1", p1
    elif rr is not None:
        metric, primary = "eval/resolved_rate", rr
    elif rw is not None:
        metric, primary = "eval/reward_mean", rw
    else:
        return None
    return (
        metric,
        primary,
        (
            primary,
            rr if rr is not None else float("-inf"),
            rw if rw is not None else float("-inf"),
            int(batch),
        ),
    )


def prune_heldout_keep_best_and_latest(
    run_dir: str | os.PathLike[str],
    keep_best_n: int = 1,
) -> list[str]:
    """Prune superseded on-disk checkpoints under ``<run_dir>/train/checkpoints/``.

    Retains:
      1. The top-``keep_best_n`` heldout-evaluated checkpoints (from ``async_eval/done/``).
      2. The latest published checkpoint (highest ``batch``, i.e. current step ckpt),
         ``final``, and any checkpoint still holding active ``ds_state``.
      3. Any checkpoint not yet evaluated or currently being evaluated
         (``async_eval/done/<name>`` absent or ``async_eval/running/<name>`` present),
         so async evaluation never races with pruning.

    Does NOT rewrite ``train/checkpoints.jsonl`` so training rank 0 and async eval
    workers never race on index writes. Writes ``async_eval/best_checkpoint.json``
    with the current top heldout checkpoint. Returns the list of pruned checkpoint names.
    """
    if keep_best_n <= 0:
        return []
    run = Path(run_dir)
    train_dir = run / "train"
    async_dir = run / "async_eval"
    done_dir = async_dir / "done"
    running_dir = async_dir / "running"
    if not done_dir.is_dir():
        return []

    records = load_checkpoints_file(str(train_dir))
    if not records:
        return []

    # Deduplicate by name, keeping the latest published record for each name.
    by_name: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(records):
        name = rec.get("name")
        if name:
            by_name[name] = {**rec, "_order": idx}
    if not by_name:
        return []

    # Always protect the latest checkpoint ("当前步 ckpt"), `final`, and active ds_state.
    protected: set[str] = set()
    latest_name: str | None = None
    latest_key: tuple[int, int] = (-1, -1)
    for name, rec in by_name.items():
        if name == "final":
            protected.add(name)
        st = rec.get("state_path") or ""
        if st and os.path.isdir(os.path.join(st, "ds_state")):
            protected.add(name)
        batch = rec.get("batch")
        if isinstance(batch, int) and not isinstance(batch, bool):
            key = (batch, rec["_order"])
            if key > latest_key:
                latest_key = key
                latest_name = name
    if latest_name is not None:
        protected.add(latest_name)

    # Collect heldout scores for all completed checkpoints; protect unevaluated/running ones.
    scored: list[tuple[tuple[float, float, float, int], str, str, float, dict[str, Any], dict[str, Any]]] = []
    for name, rec in by_name.items():
        if running_dir.is_dir() and (running_dir / name).exists():
            protected.add(name)
            continue
        done_file = done_dir / name
        if not done_file.is_file():
            protected.add(name)
            continue
        try:
            row = json.loads(done_file.read_text())
        except (OSError, ValueError):
            protected.add(name)
            continue
        batch_val = rec.get("batch")
        batch_int = int(batch_val) if isinstance(batch_val, int) else int(row.get("batch") or 0)
        parsed = _heldout_score_key(row, batch_int)
        if parsed is None:
            protected.add(name)
            continue
        metric, primary, sort_key = parsed
        scored.append((sort_key, name, metric, primary, rec, row))

    scored.sort(key=lambda item: item[0], reverse=True)
    for _, name, _, _, _, _ in scored[:keep_best_n]:
        protected.add(name)

    # Record current heldout best checkpoint pointer for quick inspection.
    if scored:
        _, best_name, best_metric, best_score, best_rec, best_row = scored[0]
        best_meta = {
            "checkpoint": best_name,
            "batch": best_rec.get("batch"),
            "metric": best_metric,
            "score": best_score,
            "eval/mean_pass_at_1": best_row.get("eval/mean_pass_at_1"),
            "eval/resolved_rate": best_row.get("eval/resolved_rate"),
            "eval/reward_mean": best_row.get("eval/reward_mean"),
            "sampler_path": best_rec.get("sampler_path"),
            "latest_checkpoint": latest_name,
        }
        best_path = async_dir / "best_checkpoint.json"
        tmp_path = async_dir / f".best_checkpoint.{os.getpid()}.tmp"
        try:
            tmp_path.write_text(json.dumps(best_meta, indent=2) + "\n")
            os.replace(tmp_path, best_path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    pruned: list[str] = []
    for _, name, metric, primary, rec, _ in scored[keep_best_n:]:
        if name in protected:
            continue
        sampler_path = rec.get("sampler_path") or ""
        ckpt_dir = Path(sampler_path).parent if sampler_path else None
        if ckpt_dir is not None and ckpt_dir.exists():
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            pruned.append(name)
            logger.info(
                "[checkpoint] pruned heldout-superseded %s (%s=%.4f; keeping best=%s, latest=%s)",
                name,
                metric,
                primary,
                [x[1] for x in scored[:keep_best_n]],
                latest_name,
            )
    return pruned


def is_checkpoint_io_error(exc: Exception) -> bool:
    # torch's zip writer and the Rust safetensors writer wrap OS errors.
    while exc is not None:
        if isinstance(exc, OSError):
            return True
        message = str(exc).lower()
        if any(marker in message for marker in (
            "pytorchstreamwriter failed writing", "cannot be opened",
            "i/o error", "ioerror(", "no space left on device", "disk quota exceeded",
        )):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def try_checkpoint_write(path, write, *args, **kwargs):
    """Agree on local I/O failures before entering the next collective."""
    failed = False
    try:
        write(*args, **kwargs)
    except Exception as exc:
        if not is_checkpoint_io_error(exc):
            raise
        logger.warning("Checkpoint write failed at %s: %s", path, exc)
        failed = True
    return not all_reduce_max(failed)


async def save_checkpoint_async(
    training_client,
    name: str,
    log_path: str,
    loop_state: dict[str, Any] | None = None,
    kind: str = "both",
    score: float | None = None,
    keep_best_n: int = 0,
    background: bool = False,
) -> dict[str, str] | None:
    """Return checkpoint paths, or None if a synchronous disk write failed.

    ``kind="sampler"`` saves only the policy weights (~1x model size); ``kind="both"``
    also saves the DeepSpeed optimizer/engine state (``ds_state``, ~6x) for exact resume.
    Once the new checkpoint is complete, older ``ds_state`` directories are
    removed and their index entries become weights-only checkpoints.

    If ``score`` is given, it's recorded so retention can rank checkpoints; if
    ``keep_best_n > 0``, the best-``keep_best_n`` scored checkpoints are kept
    alongside the latest resumable checkpoint (worse ones are deleted).

    ``background=True``: the serialize+write half of the weight save runs in a
    background thread on rank 0 and this call returns after the (collective,
    unavoidable) ZeRO-3 consolidation -- training overlaps the disk write. The
    index line is appended, "saved" logged and pruning run only AFTER the files
    are complete (from the writer thread), so anything trusting
    ``checkpoints.jsonl`` never sees a half-written checkpoint. The next save --
    or teardown -- joins the in-flight write first; a synchronous ``final`` save
    therefore waits for every earlier background write to finish or warn.
    """
    # Join before touching optimizer files or the index, including when a name
    # is reused. The previous writer may still be publishing/pruning its save.
    training_client.wait_pending_save()
    base = os.path.join(log_path, "checkpoints", name)
    ckpt_dir = base
    attempt = 1
    # A retry/resume with the same name must not overwrite published weights.
    while all_reduce_max(os.path.lexists(ckpt_dir)):
        attempt += 1
        ckpt_dir = f"{base}.{attempt}"
    policy_dir = os.path.join(ckpt_dir, "policy")
    staging = ckpt_dir + ".incomplete"
    attempt = 1
    while all_reduce_max(os.path.lexists(staging)):
        attempt += 1
        staging = f"{ckpt_dir}.{attempt}.incomplete"
    if not try_checkpoint_write(staging, os.makedirs, staging, exist_ok=True):
        return None

    # Optimizer state first (when asked for): DeepSpeed's save_checkpoint is a
    # collective every rank enters, so it can't be backgrounded -- and doing it
    # before the weight save keeps the collective order identical on all ranks
    # while letting `record` below carry the final state_path either way.
    state_path = ""
    if kind in ("both", "state"):
        if not try_checkpoint_write(staging, training_client.save_optimizer_state, staging):
            return None
        state_path = ckpt_dir

    record = {
        "name": name,
        "batch": (loop_state or {}).get("batch"),
        "sampler_path": policy_dir,
        "state_path": state_path,
    }
    if score is not None:
        record["score"] = float(score)

    def _publish() -> None:
        if os.environ.get("RANK", "0") != "0":
            return
        os.rename(staging, ckpt_dir)
        _append_index(log_path, record)
        logger.info(
            f"[checkpoint] saved {name} -> {ckpt_dir} (kind={kind}"
            + (f", score={score:.4f}" if score is not None else "")
            + ")"
        )
        try:
            if state_path:
                _prune_optimizer_states(log_path, state_path)
            if keep_best_n and keep_best_n > 0:
                _prune_keep_best(log_path, keep_best_n)
                run_parent = Path(log_path).parent
                if (run_parent / "async_eval" / "done").is_dir():
                    prune_heldout_keep_best_and_latest(run_parent, keep_best_n=keep_best_n)
        except OSError as exc:
            logger.warning("Could not prune checkpoints in %s: %s", log_path, exc)

    staged_policy = os.path.join(staging, "policy")
    if not try_checkpoint_write(staged_policy, training_client.save_policy_weights, staged_policy,
                               background=background, on_done=_publish if background else None):
        return None
    if not background and not try_checkpoint_write(ckpt_dir, _publish):
        return None
    return {"sampler_path": policy_dir, "state_path": state_path}
