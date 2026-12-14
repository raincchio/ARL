"""Backfill dropped or missing SWE evaluation trajectories and merge results cleanly.

Designed to run either:
  - offline (0 GPUs) via ``--scan``, ``--check``, or ``--merge``
  - inside a NodeSched GPU worker via ``--run`` (invoked by ``script/eval_backfill_ns.sh``)
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

from arl.experiments.artifacts import write_json
from arl.experiments.async_swe_eval import (
    _infra_retry_percent,
    evaluation_config,
    finish_result,
)
from arl.experiments.pass_metrics import TaskPassCounts
from arl.utils.eval_io import storage_error
from arl.utils.ml_log import warn_on_write_error

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def normalize_ckpt(raw: str) -> str:
    s = str(raw).strip()
    if s.isdigit():
        return f"{int(s):06d}"
    return s


def resolve_run_dir(raw: str, runs_dir: Path | None = None) -> Path:
    p = Path(raw).expanduser()
    if p.is_dir():
        return p.resolve()
    base = runs_dir or (ROOT / "runs")
    cand = base / raw
    if cand.is_dir():
        return cand.resolve()
    raise FileNotFoundError(f"run directory not found: {raw} (also checked {cand})")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _atomic_write_text(path: Path, text: str, mode: int | None = None) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        if mode is not None:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
        else:
            tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def is_dropped_row(row: dict) -> bool:
    return bool(row.get("dropped")) or bool((row.get("summary") or {}).get("infra_error"))


def _latest_metrics_row(run_dir: Path, ckpt: str) -> dict | None:
    metrics_path = run_dir / "async_eval" / "metrics.jsonl"
    found = None
    for row in _read_jsonl(metrics_path):
        if row.get("checkpoint") == ckpt:
            found = row
    return found


def resolve_attempt_dir(run_dir: Path, ckpt: str, attempt_dir: Path | None = None) -> Path:
    if attempt_dir is not None:
        p = Path(attempt_dir).resolve()
        if not (p / "outcomes.jsonl").is_file():
            raise FileNotFoundError(f"outcomes.jsonl not found in {p}")
        return p

    done_file = run_dir / "async_eval" / "done" / ckpt
    if done_file.is_file():
        done = json.loads(done_file.read_text(encoding="utf-8"))
        ev_dir = done.get("evaluation_dir")
        if ev_dir and (Path(ev_dir) / "outcomes.jsonl").is_file():
            return Path(ev_dir).resolve()

    mrow = _latest_metrics_row(run_dir, ckpt)
    if mrow and mrow.get("evaluation_dir"):
        ev_dir = Path(mrow["evaluation_dir"])
        if (ev_dir / "outcomes.jsonl").is_file():
            return ev_dir.resolve()

    results_dir = run_dir / "async_eval" / "results" / ckpt
    if results_dir.is_dir():
        candidates = []
        for child in results_dir.iterdir():
            if not (child / "outcomes.jsonl").is_file():
                continue
            mf = child / "manifest.json"
            if mf.is_file():
                try:
                    if json.loads(mf.read_text(encoding="utf-8")).get("status") != "complete":
                        continue
                except Exception:
                    continue
            candidates.append(((child / "outcomes.jsonl").stat().st_mtime, child))
        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][1].resolve()

    raise FileNotFoundError(f"no completed evaluation attempt with outcomes.jsonl found for {run_dir.name}/{ckpt}")


def inspect_missing(run_dir: Path, ckpt: str, attempt_dir: Path | None = None) -> dict:
    run_dir = Path(run_dir).resolve()
    ckpt = normalize_ckpt(ckpt)
    ae_dir = run_dir / "async_eval"
    spec_path = ae_dir / "spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"async_eval/spec.json not found in {run_dir}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "tasks.json").read_text(encoding="utf-8"))
    eval_ids = list(manifest.get("evaluation_instance_ids", manifest["instance_ids"]))
    eval_samples = int(spec["launch_args"]["eval_samples"])
    target_attempt = resolve_attempt_dir(run_dir, ckpt, attempt_dir)

    rows = _read_jsonl(target_attempt / "outcomes.jsonl")
    scored_by_task: dict[str, list[dict]] = defaultdict(list)
    dropped_by_task: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        task = row["task"]
        if is_dropped_row(row):
            dropped_by_task[task].append(row)
        else:
            scored_by_task[task].append(row)

    missing_by_task: dict[str, list[int]] = {}
    dropped_details: list[dict] = []
    for task_idx, task_id in enumerate(eval_ids):
        scored_rows = scored_by_task.get(task_id, [])
        needed = max(0, eval_samples - len(scored_rows))
        if needed == 0:
            continue
        used_tids = {r.get("tid") for r in scored_rows if r.get("tid") is not None}
        candidate_tids: list[int] = []
        for drow in dropped_by_task.get(task_id, []):
            tid = drow.get("tid")
            dropped_details.append(
                {
                    "task": task_id,
                    "tid": tid,
                    "dropped": drow.get("dropped"),
                    "error": (drow.get("summary") or {}).get("error", ""),
                }
            )
            if tid is not None and tid not in used_tids and tid not in candidate_tids:
                candidate_tids.append(int(tid))
        # Fill any completely absent slots using standard rollout tid layout:
        # tid = task_idx * eval_samples + sample_idx (preserves tid % eval_samples).
        for sample_idx in range(eval_samples):
            if len(candidate_tids) >= needed:
                break
            synth_tid = task_idx * eval_samples + sample_idx
            if synth_tid not in used_tids and synth_tid not in candidate_tids:
                candidate_tids.append(synth_tid)
        missing_by_task[task_id] = candidate_tids[:needed]

    config, batch = evaluation_config(run_dir, ckpt, spec, target_attempt)
    weights = config["models"]["policy"]["name"]
    scored_count = sum(min(eval_samples, len(scored_by_task.get(tid, []))) for tid in eval_ids)
    expected_total = len(eval_ids) * eval_samples
    missing_count = sum(len(v) for v in missing_by_task.values())

    return {
        "run_dir": str(run_dir),
        "run": run_dir.name,
        "ckpt": ckpt,
        "batch": batch,
        "weights": weights,
        "sampler_tp": spec.get("sampler_tp"),
        "attempt_dir": str(target_attempt),
        "eval_samples": eval_samples,
        "num_eval_tasks": len(eval_ids),
        "expected_total": expected_total,
        "scored_count": scored_count,
        "dropped_count": sum(len(v) for v in dropped_by_task.values()),
        "missing_count": missing_count,
        "missing_by_task": missing_by_task,
        "dropped_details": dropped_details,
    }


def plan_backfill_buckets(
    missing_by_task: dict[str, list[int]],
    *,
    max_single_pass_extra: int = 4,
) -> list[tuple[int, list[str]]]:
    """Group missing tasks into (group_size, task_ids) execution buckets.

    Minimizes vLLM engine startups: if running all missing tasks at max(k) wastes at most
    ``max_single_pass_extra`` trajectories, prefer a single pass over reloading vLLM.
    """
    if not missing_by_task:
        return []
    counts = {task: len(tids) for task, tids in missing_by_task.items() if tids}
    if not counts:
        return []
    distinct_k = sorted(set(counts.values()), reverse=True)
    if len(distinct_k) == 1:
        return [(distinct_k[0], list(counts.keys()))]
    max_k = distinct_k[0]
    wasted = sum(max_k - k for k in counts.values())
    if wasted <= max_single_pass_extra:
        return [(max_k, list(counts.keys()))]
    buckets: list[tuple[int, list[str]]] = []
    for k in distinct_k:
        buckets.append((k, [task for task, cnt in counts.items() if cnt == k]))
    return buckets


def _recompute_summary(attempt_dir: Path, eval_ids: list[str], eval_samples: int, merged_rows: list[dict]) -> dict:
    summary_path = attempt_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    scored = [r for r in merged_rows if not is_dropped_row(r)]
    dropped = len(merged_rows) - len(scored)
    rewards = [r["shaped_reward"] for r in scored if "shaped_reward" in r]
    if not rewards:
        rewards = [r["reward"] for r in scored]
    passes = TaskPassCounts(eval_samples)
    for row in scored:
        passes.record(row["task"], row["reward"], row.get("tid"))
    summary["trajectories_scored"] = len(scored)
    summary["trajectories_dropped"] = dropped
    summary["reward_mean"] = (sum(rewards) / len(rewards)) if rewards else None
    summary["pass_rate"] = (sum(1 for r in scored if r["reward"] >= 1) / len(scored)) if scored else None
    summary["mean_pass_at_1"] = passes.mean_pass_at_1()
    summary["pass_at_1_std"] = passes.pass_at_1_std()
    return summary


def merge_backfill_outcomes(
    run_dir: Path,
    ckpt: str,
    backfill_rows: list[dict],
    *,
    attempt_dir: Path | None = None,
    backfill_elapsed: float = 0.0,
    dry_run: bool = False,
) -> dict:
    """Merge new scored rows into attempt_dir/outcomes.jsonl and refresh summary/done/metrics."""
    from script.swe10 import evaluation_report

    run_dir = Path(run_dir).resolve()
    ckpt = normalize_ckpt(ckpt)
    ae_dir = run_dir / "async_eval"
    spec = json.loads((ae_dir / "spec.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "tasks.json").read_text(encoding="utf-8"))
    eval_ids = list(manifest.get("evaluation_instance_ids", manifest["instance_ids"]))
    eval_samples = int(spec["launch_args"]["eval_samples"])

    info = inspect_missing(run_dir, ckpt, attempt_dir)
    target_attempt = Path(info["attempt_dir"])
    missing_by_task: dict[str, list[int]] = info["missing_by_task"]

    orig_rows = _read_jsonl(target_attempt / "outcomes.jsonl")
    scored_by_task: dict[str, list[dict]] = defaultdict(list)
    dropped_by_task_tid: dict[tuple[str, int | None], dict] = {}
    dropped_fallback: dict[str, list[dict]] = defaultdict(list)
    for r in orig_rows:
        if is_dropped_row(r):
            dropped_by_task_tid[(r["task"], r.get("tid"))] = r
            dropped_fallback[r["task"]].append(r)
        else:
            scored_by_task[r["task"]].append(r)

    new_scored_by_task: dict[str, list[dict]] = defaultdict(list)
    new_dropped_by_task: dict[str, list[dict]] = defaultdict(list)
    for r in backfill_rows:
        if is_dropped_row(r):
            new_dropped_by_task[r["task"]].append(r)
        else:
            new_scored_by_task[r["task"]].append(r)

    merged_rows: list[dict] = []
    # Keep all existing scored rows first (in original order, capped at eval_samples per task).
    kept_counts: Counter[str] = Counter()
    for r in orig_rows:
        if not is_dropped_row(r):
            task = r["task"]
            if kept_counts[task] < eval_samples:
                merged_rows.append(r)
                kept_counts[task] += 1

    filled_count = 0
    still_missing_count = 0
    for task_id, missing_tids in missing_by_task.items():
        avail_scored = list(new_scored_by_task.get(task_id, []))
        avail_dropped = list(new_dropped_by_task.get(task_id, []))
        for tid in missing_tids:
            if avail_scored:
                chosen = copy.deepcopy(avail_scored.pop(0))
                chosen["batch"] = 0
                chosen["tid"] = tid
                chosen["backfilled"] = True
                merged_rows.append(chosen)
                filled_count += 1
            else:
                # Preserve exact attempt count per task even if backfill still hit infra_error.
                fallback = (
                    avail_dropped.pop(0)
                    if avail_dropped
                    else dropped_by_task_tid.get((task_id, tid))
                    or (dropped_fallback[task_id].pop(0) if dropped_fallback[task_id] else None)
                )
                if fallback is None:
                    fallback = {
                        "task": task_id,
                        "batch": 0,
                        "tid": tid,
                        "reward": 0.0,
                        "shaped_reward": 0.0,
                        "format_reward": 0.0,
                        "think_cost": 0.0,
                        "dropped": "infra_error",
                        "summary": {"infra_error": True, "error": "backfill produced no outcome"},
                    }
                else:
                    fallback = copy.deepcopy(fallback)
                    fallback["batch"] = 0
                    fallback["tid"] = tid
                merged_rows.append(fallback)
                still_missing_count += 1

    # Sanity check: exact expected row count per task.
    expected_counts = Counter({i: eval_samples for i in eval_ids})
    actual_counts = Counter(r["task"] for r in merged_rows)
    if actual_counts != expected_counts:
        raise RuntimeError(
            f"merged outcomes count mismatch for {run_dir.name}/{ckpt}: "
            f"missing={dict(expected_counts - actual_counts)} extra={dict(actual_counts - expected_counts)}"
        )

    backup_dir: Path | None = None
    if not dry_run:
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_dir = target_attempt / "backfill_backups" / f"{ts}_{uuid.uuid4().hex[:6]}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        for src in (
            target_attempt / "outcomes.jsonl",
            target_attempt / "summary.json",
            ae_dir / "done" / ckpt,
            ae_dir / "metrics.jsonl",
        ):
            if src.is_file():
                dst_name = src.name if src.parent == target_attempt else f"async_eval_{src.name}"
                shutil.copy2(src, backup_dir / dst_name)

        merged_text = "".join(json.dumps(r, allow_nan=False) + "\n" for r in merged_rows)
        _atomic_write_text(target_attempt / "outcomes.jsonl", merged_text)

        new_summary = _recompute_summary(target_attempt, eval_ids, eval_samples, merged_rows)
        write_json(target_attempt / "summary.json", new_summary)

        # Preserve original eval duration + backfill duration.
        orig_elapsed = 0.0
        done_file = ae_dir / "done" / ckpt
        if done_file.is_file():
            try:
                orig_elapsed = float(json.loads(done_file.read_text(encoding="utf-8")).get("time/eval") or 0.0)
            except Exception:
                orig_elapsed = 0.0
        if not orig_elapsed:
            mrow = _latest_metrics_row(run_dir, ckpt)
            if mrow:
                orig_elapsed = float(mrow.get("time/eval") or 0.0)
        total_elapsed = orig_elapsed + float(backfill_elapsed or 0.0)

        config, batch = evaluation_config(run_dir, ckpt, spec, target_attempt)
        weights = config["models"]["policy"]["name"]
        report = evaluation_report(target_attempt, eval_ids, eval_samples)
        threshold = _infra_retry_percent()
        if report["infra_errors"] * 100 >= threshold * report["attempts"]:
            raise RuntimeError(
                f"{ckpt}: still has {report['infra_errors']}/{report['attempts']} infra_errors after backfill"
            )
        published_row = finish_result(run_dir, ckpt, batch, target_attempt, report, total_elapsed, weights)
    else:
        published_row = None

    return {
        "run": run_dir.name,
        "ckpt": ckpt,
        "attempt_dir": str(target_attempt),
        "backup_dir": str(backup_dir) if backup_dir else None,
        "filled": filled_count,
        "still_dropped": still_missing_count,
        "published": published_row,
    }


def _load_frozen_eval_records(run_dir: Path, spec: dict) -> dict[str, dict]:
    eval_file = run_dir / spec.get("evaluation_tasks_file", "tasks.private.jsonl")
    expected_sha = spec.get("evaluation_tasks_sha256", spec["tasks_sha256"])
    actual_sha = hashlib.sha256(eval_file.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"frozen evaluation tasks sha256 mismatch for {eval_file}")
    from arl.envs.coding.swe import _import_sweenv

    ce = _import_sweenv()
    by_id: dict[str, dict] = {}
    for row in _read_jsonl(eval_file):
        by_id[ce.SweTask.from_record(row).instance_id] = row
    return by_id


async def run_backfill(
    run_dir: Path,
    ckpt: str,
    *,
    attempt_dir: Path | None = None,
    extra_samples: int = 0,
) -> dict:
    from arl.experiments.config import from_dict
    from arl.experiments.runner import run_native, validate_plan

    run_dir = Path(run_dir).resolve()
    ckpt = normalize_ckpt(ckpt)
    info = inspect_missing(run_dir, ckpt, attempt_dir)
    if info["missing_count"] == 0:
        logger.info("[backfill] %s/%s already complete (%d/%d scored)",
                    run_dir.name, ckpt, info["scored_count"], info["expected_total"])
        return {"status": "already_complete", **info}

    ae_dir = run_dir / "async_eval"
    spec = json.loads((ae_dir / "spec.json").read_text(encoding="utf-8"))
    if spec.get("schema") != "arl.swe10.async_eval.v1":
        raise ValueError(f"unsupported async_eval spec schema: {spec.get('schema')}")

    frozen_by_id = _load_frozen_eval_records(run_dir, spec)
    missing_by_task = info["missing_by_task"]
    absent = [tid for tid in missing_by_task if tid not in frozen_by_id]
    if absent:
        raise ValueError(f"missing task IDs absent from frozen evaluation file: {absent}")

    buckets = plan_backfill_buckets(missing_by_task)
    ts = time.strftime("%Y%m%d_%H%M%S")
    work_root = ae_dir / "backfill" / f"{ckpt}-{ts}-{uuid.uuid4().hex[:6]}"
    work_root.mkdir(parents=True, exist_ok=True)
    write_json(work_root / "plan.json", {"inspect": info, "buckets": buckets, "extra_samples": extra_samples})

    logger.info(
        "[backfill] %s/%s: %d missing trajectory(ies) across %d task(s) -> %d bucket(s): %s",
        run_dir.name,
        ckpt,
        info["missing_count"],
        len(missing_by_task),
        len(buckets),
        [(k + extra_samples, len(tids)) for k, tids in buckets],
    )

    all_new_rows: list[dict] = []
    start = time.monotonic()
    for idx, (group_size, task_ids) in enumerate(buckets):
        eff_group = int(group_size) + max(0, int(extra_samples))
        bucket_dir = work_root / f"bucket_{idx}_g{eff_group}"
        bucket_dir.mkdir(parents=True, exist_ok=True)
        tasks_path = bucket_dir / "tasks.private.jsonl"
        text = "".join(json.dumps(frozen_by_id[tid], ensure_ascii=False) + "\n" for tid in task_ids)
        _atomic_write_text(tasks_path, text, mode=0o600)

        out_dir = bucket_dir / "out"
        config, _ = evaluation_config(run_dir, ckpt, spec, out_dir)
        opts = config["evaluate"]["options"]
        opts["train_set"] = str(tasks_path)
        opts["task_limit"] = len(task_ids)
        opts["batch_size"] = len(task_ids)
        opts["group_size"] = eff_group
        orig_conc = int(opts.get("eval_task_concurrency") or len(task_ids))
        opts["eval_task_concurrency"] = max(1, min(orig_conc, len(task_ids)))

        if opts.get("router_replay"):
            from arl.models.vllm_overlay import prepare_overlay

            overlay = prepare_overlay()
            if overlay:
                sys.path.insert(0, str(overlay))
                os.environ["PYTHONPATH"] = str(overlay) + os.pathsep + os.environ.get("PYTHONPATH", "")

        plan = from_dict(config).plan("evaluate")
        validate_plan(plan)
        with warn_on_write_error(bucket_dir / "config.json"):
            write_json(bucket_dir / "config.json", config)
        out_dir.mkdir(parents=True, exist_ok=True)
        await run_native(plan, progress_path=bucket_dir / "progress.json")
        all_new_rows.extend(_read_jsonl(out_dir / "outcomes.jsonl"))

    elapsed = time.monotonic() - start
    merged = merge_backfill_outcomes(
        run_dir,
        ckpt,
        all_new_rows,
        attempt_dir=Path(info["attempt_dir"]),
        backfill_elapsed=elapsed,
    )
    merged["backfill_work_dir"] = str(work_root)
    merged["backfill_elapsed"] = elapsed
    return merged


def scan_runs(runs_dir: Path) -> list[dict]:
    found: list[dict] = []
    if not runs_dir.is_dir():
        return found
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if "backfill" in run_dir.name.lower():
            continue
        done_dir = run_dir / "async_eval" / "done"
        if not done_dir.is_dir():
            continue
        for fp in sorted(done_dir.iterdir()):
            if not fp.is_file():
                continue
            try:
                row = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            dropped = int(row.get("eval/trajectories_dropped") or 0)
            scored = int(row.get("eval/trajectories_scored") or 0)
            spec_p = run_dir / "async_eval" / "spec.json"
            if dropped <= 0:
                if not spec_p.is_file():
                    continue
                try:
                    spec = json.loads(spec_p.read_text(encoding="utf-8"))
                    manifest = json.loads((run_dir / "tasks.json").read_text(encoding="utf-8"))
                    eval_ids = manifest.get("evaluation_instance_ids", manifest["instance_ids"])
                    expected = len(eval_ids) * int(spec["launch_args"]["eval_samples"])
                except Exception:
                    continue
                if scored >= expected:
                    continue
            try:
                info = inspect_missing(run_dir, fp.name)
            except Exception as exc:
                found.append(
                    {
                        "run": run_dir.name,
                        "ckpt": fp.name,
                        "error": str(exc),
                        "scored_count": scored,
                        "dropped_count": dropped,
                    }
                )
                continue
            if info["missing_count"] > 0:
                found.append(info)
    return found


def _print_check(info: dict) -> None:
    print(f"Run        : {info['run']} ({info['run_dir']})")
    print(f"Checkpoint : {info['ckpt']} (batch={info['batch']})")
    print(f"Weights    : {info['weights']}")
    print(f"Attempt    : {info['attempt_dir']}")
    print(f"Sampler TP : {info['sampler_tp']}")
    print(
        f"Progress   : {info['scored_count']}/{info['expected_total']} scored, "
        f"{info['missing_count']} missing across {len(info['missing_by_task'])} task(s)"
    )
    if info["missing_by_task"]:
        err_by_key = {(d["task"], d["tid"]): d for d in info["dropped_details"]}
        print("Missing slots:")
        for task, tids in info["missing_by_task"].items():
            for tid in tids:
                d = err_by_key.get((task, tid))
                reason = ""
                if d:
                    reason = f"  [{d.get('dropped')}] {d.get('error', '')}".rstrip()
                print(f"  - {task} (tid={tid}){reason}")
    else:
        print("Nothing to backfill (already complete).")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scan", action="store_true", help="Scan runs/ for checkpoints with missing/dropped trajectories")
    mode.add_argument("--check", nargs=2, metavar=("RUN", "CKPT"), help="Inspect missing trajectories for RUN CKPT")
    mode.add_argument("--run", nargs=2, metavar=("RUN", "CKPT"), help="Run missing trajectories and merge back (GPU worker)")
    mode.add_argument("--merge", nargs="+", metavar="ARG", help="Offline merge: RUN CKPT OUTCOMES_JSONL [OUTCOMES_JSONL ...]")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--attempt-dir", type=Path, default=None)
    ap.add_argument("--extra-samples", type=int, default=0, help="Extra rollout buffer per missing task during backfill")
    ap.add_argument("--dry-run", action="store_true", help="For --merge: validate without modifying files")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    code = 0
    try:
        if args.scan:
            items = scan_runs(args.runs_dir)
            if args.json:
                print(json.dumps(items, indent=2, ensure_ascii=False))
            elif not items:
                print(f"All completed checkpoints in {args.runs_dir} have 0 missing trajectories.")
            else:
                print(f"{'RUN':<32} {'CKPT':<8} {'SCORED':<10} {'MISSING':<8} {'TP':<4} COMMAND")
                print("-" * 105)
                for it in items:
                    if "error" in it:
                        print(f"{it['run']:<32} {it['ckpt']:<8} {it['scored_count']:<10} ?        -    ERROR: {it['error']}")
                    else:
                        sc = f"{it['scored_count']}/{it['expected_total']}"
                        tp = str(it.get("sampler_tp") or "-")
                        cmd = f"./script/eval_backfill_ns.sh {it['run']} {it['ckpt']}"
                        print(f"{it['run']:<32} {it['ckpt']:<8} {sc:<10} {it['missing_count']:<8} {tp:<4} {cmd}")
            return 0

        if args.check:
            run_dir = resolve_run_dir(args.check[0], args.runs_dir)
            info = inspect_missing(run_dir, args.check[1], args.attempt_dir)
            if args.json:
                print(json.dumps(info, indent=2, ensure_ascii=False))
            else:
                _print_check(info)
            return 0

        if args.merge:
            if len(args.merge) < 3:
                raise ValueError("--merge requires: RUN CKPT OUTCOMES_JSONL [...]")
            run_dir = resolve_run_dir(args.merge[0], args.runs_dir)
            ckpt = args.merge[1]
            rows: list[dict] = []
            for p_str in args.merge[2:]:
                rows.extend(_read_jsonl(Path(p_str)))
            res = merge_backfill_outcomes(
                run_dir,
                ckpt,
                rows,
                attempt_dir=args.attempt_dir,
                dry_run=args.dry_run,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0

        if args.run:
            run_dir = resolve_run_dir(args.run[0], args.runs_dir)
            res = asyncio.run(
                run_backfill(
                    run_dir,
                    args.run[1],
                    attempt_dir=args.attempt_dir,
                    extra_samples=args.extra_samples,
                )
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
    except OSError as exc:
        if storage_error(exc):
            logger.warning("Storage unavailable during backfill: %s", exc)
            code = os.EX_TEMPFAIL
        else:
            logger.exception("Backfill failed")
            code = 1
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        for stream in (sys.stdout, sys.stderr):
            with warn_on_write_error(getattr(stream, "name", "backfill log")):
                stream.flush()
    return code


if __name__ == "__main__":
    rc = main()
    # In --run mode, GPU worker subprocesses may hold background threads; exit cleanly via os._exit.
    if "--run" in sys.argv[1:]:
        os._exit(rc)
    sys.exit(rc)
