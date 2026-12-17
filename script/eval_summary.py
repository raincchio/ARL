#!/usr/bin/env python3
"""Summarize SWE async evaluation results across all runs and checkpoints (0 GPUs)."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fnmatch
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any
import urllib.error
import urllib.request

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = REPO / "runs"
DEFAULT_WATCH_STATUS = REPO / "logs" / "eval_ns_watch" / "status.json"
DEFAULT_DAEMON_LOG = REPO / "logs" / "eval_ns_watch" / "daemon.log"
DEFAULT_IGNORE_FILE = REPO / "logs" / "eval_ns_watch" / "summary_ignore"


def _default_ns_logs_dir() -> Path:
    user = os.environ.get("NODESCHED_USER") or os.environ.get("RGT_USER") or "xing"
    cand = Path(f"/root/{user}/.nodesched/logs")
    if cand.is_dir():
        return cand
    return Path("/root/xing/.nodesched/logs")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _short_model(raw: str | None) -> str:
    if not raw:
        return "-"
    name = raw.rstrip("/").split("/")[-1]
    return name or raw


def _infer_model_from_name(run_name: str) -> str:
    low = run_name.lower()
    if "38fn" in low or "qwen38" in low or "flash_next" in low:
        return "Qwen3.8-Flash-Next"
    if "q4_" in low or "qwen4" in low:
        return "Qwen4-35B-A3B"
    return "-"


def _ckpt_sort_key(ckpt: str) -> tuple[int, int, str]:
    if ckpt == "base":
        return (0, 0, ckpt)
    if ckpt == "final":
        return (2, 0, ckpt)
    if ckpt.isdigit():
        return (1, int(ckpt), ckpt)
    return (1, 10**9, ckpt)


def _fmt_dur(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "-"
    s = int(round(sec))
    if s >= 3600:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    return f"{s // 60}m{s % 60:02d}s"


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else "-"


def _fmt_pass1(val: float | None, std: float | None) -> str:
    if val is None:
        return "-"
    if std is not None:
        return f"{val * 100:.2f}% ±{std * 100:.2f}%"
    return f"{val * 100:.2f}%"


def _fmt_float(val: float | None, digits: int = 4) -> str:
    return f"{val:.{digits}f}" if val is not None else "-"


def _fmt_delta(val: float | None, base_val: float | None, *, is_base: bool = False) -> str:
    if is_base:
        return "base"
    if val is None or base_val is None:
        return "-"
    diff = (val - base_val) * 100.0
    if abs(diff) < 0.005:
        return "0.00%"
    return f"{diff:+.2f}%"


class _Ansi:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"


def _use_color(mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if os.environ.get("TERM") == "dumb":
        return False
    return sys.stdout.isatty()


def _style(text: str, *codes: str, color: bool) -> str:
    if not color or not codes or not text:
        return text
    return "".join(codes) + text + _Ansi.RESET


def _is_done(rec: dict[str, Any]) -> bool:
    return str(rec.get("status", "")).startswith("DONE")


def _is_active(rec: dict[str, Any]) -> bool:
    st = str(rec.get("status", ""))
    return "#" in st and not st.startswith(("DONE", "FAILED"))


def _is_failed(rec: dict[str, Any]) -> bool:
    return str(rec.get("status", "")).startswith("FAILED")


def _is_pending(rec: dict[str, Any]) -> bool:
    return str(rec.get("status", "")) == "PENDING"


def _is_train_running(rec: dict[str, Any]) -> bool:
    return str(rec.get("train_state", "")) in ("RUNNING", "STARTING", "QUEUED")


def _is_train_stopped(rec: dict[str, Any]) -> bool:
    return str(rec.get("train_state", "")) == "STOPPED"


def _detect_ns_user() -> str:
    for k in ("NODESCHED_USER", "RGT_USER"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    root = Path("/root")
    if root.is_dir():
        try:
            matches = [p.parent.parent.name for p in root.glob("*/.nodesched/token") if p.is_file()]
            if len(matches) == 1:
                return matches[0]
        except OSError:
            pass
    return os.environ.get("USER") or "xing"


def _detect_ns_token(user: str) -> str:
    env_tok = os.environ.get("NODESCHED_TOKEN", "").strip()
    if env_tok:
        return env_tok
    for p in (
        Path(f"/root/{user}/.nodesched/token"),
        Path(f"/mnt/efs-013e7987/{user}/.nodesched/token"),
        Path("/var/lib/nodesched/admin.token"),
    ):
        try:
            if p.is_file():
                tok = p.read_text(encoding="utf-8").strip()
                if tok:
                    return tok
        except OSError:
            continue
    return ""


def _detect_ns_url(user: str) -> str:
    env_url = os.environ.get("NODESCHED_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    for p in (
        Path(f"/root/{user}/.nodesched/url"),
        Path("/root/share/script/.nodesched_url"),
        Path("/mnt/efs-013e7987/share/script/.nodesched_url"),
    ):
        try:
            if p.is_file():
                u = p.read_text(encoding="utf-8").strip()
                if u:
                    return u.rstrip("/")
        except OSError:
            continue
    return "http://10.0.134.70:9800"


_RE_CMD_RUN_DIR = re.compile(r"""(?:^|[\s='"])(?:/[^\s'"]*/)?runs/([A-Za-z0-9_.-]+)""")
_EVAL_CMD_MARKERS = ("eval_async_ns.sh", "eval_backfill_ns.sh", "async_swe_eval", "eval_swe10")
_TRAIN_STATE_PRIORITY = {"RUNNING": 3, "STARTING": 2, "QUEUED": 1}


def _is_eval_or_backfill_job(job: dict[str, Any]) -> bool:
    env = job.get("env") or {}
    if isinstance(env, dict) and ("ARL_EVAL_RUN" in env or "ARL_EVAL_CKPT" in env):
        return True
    name = str(job.get("name") or "")
    if name.startswith(("eval_", "backfill_")):
        return True
    cmd = str(job.get("command") or "")
    if any(m in cmd for m in _EVAL_CMD_MARKERS):
        return True
    return False


def _train_job_keys(job: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    env = job.get("env") or {}
    if isinstance(env, dict):
        for k in ("RUN_DIR", "ARL_RUN_DIR", "EXP_DIR"):
            raw = str(env.get(k) or "").strip().rstrip("/")
            if raw:
                name = Path(raw).name
                if name:
                    keys.add(name)
    jname = str(job.get("name") or "").strip()
    if jname:
        keys.add(jname)
    cmd = str(job.get("command") or "")
    for m in _RE_CMD_RUN_DIR.finditer(cmd):
        keys.add(m.group(1))
    return keys


def _load_active_train_jobs(
    *,
    enabled: bool = True,
    timeout: float = 5.0,
) -> tuple[dict[str, dict[str, Any]], bool, str | None]:
    """Query NodeSched for active (QUEUED/STARTING/RUNNING) training jobs.

    Returns ``(jobs_by_run_key, ns_ok, error_msg)``.
    """
    if not enabled:
        return {}, False, None
    user = _detect_ns_user()
    token = _detect_ns_token(user)
    if not token:
        return {}, False, f"NodeSched token not found for user '{user}'"
    url = _detect_ns_url(user)
    req = urllib.request.Request(
        f"{url}/v1/jobs?user=me&state=QUEUED,STARTING,RUNNING&limit=500",
        headers={
            "X-NodeSched-User": user,
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        },
        method="GET",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
        return {}, False, str(exc)

    jobs = data.get("jobs") if isinstance(data, dict) else None
    if not isinstance(jobs, list):
        return {}, False, "unexpected NodeSched response"

    by_run: dict[str, dict[str, Any]] = {}
    for job in jobs:
        if not isinstance(job, dict) or _is_eval_or_backfill_job(job):
            continue
        state = str(job.get("state") or "").upper()
        prio = _TRAIN_STATE_PRIORITY.get(state, 0)
        if prio <= 0:
            continue
        jid = int(job.get("id") or 0)
        for key in _train_job_keys(job):
            prev = by_run.get(key)
            if prev is None:
                by_run[key] = job
            else:
                prev_prio = _TRAIN_STATE_PRIORITY.get(str(prev.get("state") or "").upper(), 0)
                prev_jid = int(prev.get("id") or 0)
                if (prio, jid) > (prev_prio, prev_jid):
                    by_run[key] = job
    return by_run, True, None


def _load_local_train_runs() -> set[str]:
    """Detect training runs running directly in the local container (outside NodeSched)."""
    active: set[str] = set()
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return active
    skip_markers = ("async_swe_eval", "eval_ns_watch", "eval_summary", "eval_async_ns", "eval_backfill_ns")
    for proc in proc_root.glob("[0-9]*"):
        try:
            argv = proc.joinpath("cmdline").read_bytes().decode("utf-8", errors="replace").split("\0")
        except OSError:
            continue
        if not argv:
            continue
        joined = " ".join(argv)
        if any(m in joined for m in skip_markers):
            continue
        if "arl.experiments" in argv:
            for arg in argv:
                if arg.endswith("/train.json") or arg == "train.json":
                    try:
                        p = Path(arg).resolve()
                        if p.parent.name:
                            active.add(p.parent.name)
                    except OSError:
                        pass
        elif any(arg.endswith("swe10.py") for arg in argv):
            for m in _RE_CMD_RUN_DIR.finditer(joined):
                active.add(m.group(1))
    return active


def _run_lookup_keys(run_name: str, run_dir: Path | None) -> list[str]:
    keys: list[str] = [run_name]
    if run_dir is not None:
        for rel in (("train", "checkpoints"), ("train", "checkpoints.jsonl")):
            p = run_dir.joinpath(*rel)
            if p.is_symlink():
                try:
                    target_run = p.resolve().parent.name
                    if target_run and target_run not in keys:
                        keys.append(target_run)
                except OSError:
                    pass
    if len(run_name) > 60:
        short = run_name[:60]
        if short not in keys:
            keys.append(short)
    return keys


def _resolve_run_train_state(
    run_name: str,
    run_dir: Path | None,
    ckpts: set[str],
    active_train_jobs: dict[str, dict[str, Any]],
    local_train_runs: set[str],
    ns_ok: bool,
) -> tuple[str, int | None]:
    keys = _run_lookup_keys(run_name, run_dir)
    for k in keys:
        job = active_train_jobs.get(k)
        if job is not None:
            st = str(job.get("state") or "RUNNING").upper()
            jid = job.get("id")
            return st, (int(jid) if jid is not None else None)
    for k in keys:
        if k in local_train_runs:
            return "RUNNING", None

    if run_dir is not None:
        is_train_run = (run_dir / "train").is_dir() or any(c != "base" for c in ckpts)
    else:
        is_train_run = any(c != "base" for c in ckpts) or not run_name.endswith("_base")
    if not is_train_run:
        return "-", None
    return ("STOPPED", None) if ns_ok else ("?", None)


def _extract_base_by_model(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    base_by_model: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("ckpt") != "base" or not _is_done(r) or r.get("resolved_rate") is None:
            continue
        model = str(r["model"])
        prev = base_by_model.get(model)
        if prev is None or (r.get("updated_ts") or 0.0) >= (prev.get("updated_ts") or 0.0):
            base_by_model[model] = r
    return base_by_model


def _compute_highlights(
    records: list[dict[str, Any]],
    base_by_model: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    eps = 1e-9
    resolved_base: dict[str, dict[str, Any]] = dict(base_by_model or {})
    # Prefer base rows that are actually present in the displayed records.
    for model, rec in _extract_base_by_model(records).items():
        resolved_base[model] = rec

    models_order: list[str] = []
    by_model: dict[str, list[dict[str, Any]]] = {}
    by_run: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        m = str(r["model"])
        if m not in by_model:
            models_order.append(m)
            by_model[m] = []
        by_model[m].append(r)
        by_run.setdefault((m, str(r["run"])), []).append(r)

    model_best_p1_keys: set[tuple[str, str, str]] = set()
    model_best_p1_runs: set[tuple[str, str]] = set()
    model_best_any_keys: set[tuple[str, str, str]] = set()
    run_best_p1_keys: set[tuple[str, str, str]] = set()
    per_model: list[dict[str, Any]] = []

    for m in models_order:
        done = [r for r in by_model[m] if _is_done(r)]
        p1_vals = [float(r["resolved_rate"]) for r in done if r.get("resolved_rate") is not None]
        any_vals = [float(r["pass_any_rate"]) for r in done if r.get("pass_any_rate") is not None]

        best_p1 = max(p1_vals) if p1_vals else None
        best_p1_recs: list[dict[str, Any]] = []
        if best_p1 is not None:
            best_p1_recs = [
                r
                for r in done
                if r.get("resolved_rate") is not None and abs(float(r["resolved_rate"]) - best_p1) <= eps
            ]
            best_p1_recs.sort(
                key=lambda r: (
                    float(r["pass_at_1_std"]) if r.get("pass_at_1_std") is not None else 9e9,
                    -(float(r["pass_any_rate"]) if r.get("pass_any_rate") is not None else -1.0),
                    -(float(r["reward_mean"]) if r.get("reward_mean") is not None else -1.0),
                    str(r["run"]),
                    _ckpt_sort_key(str(r["ckpt"])),
                )
            )
            for r in best_p1_recs:
                model_best_p1_keys.add((m, str(r["run"]), str(r["ckpt"])))
                model_best_p1_runs.add((m, str(r["run"])))

        best_any = max(any_vals) if any_vals else None
        best_any_recs: list[dict[str, Any]] = []
        if best_any is not None:
            best_any_recs = [
                r
                for r in done
                if r.get("pass_any_rate") is not None and abs(float(r["pass_any_rate"]) - best_any) <= eps
            ]
            best_any_recs.sort(
                key=lambda r: (
                    -(float(r["resolved_rate"]) if r.get("resolved_rate") is not None else -1.0),
                    str(r["run"]),
                    _ckpt_sort_key(str(r["ckpt"])),
                )
            )
            for r in best_any_recs:
                model_best_any_keys.add((m, str(r["run"]), str(r["ckpt"])))

        per_model.append(
            {
                "model": m,
                "base": resolved_base.get(m),
                "best_p1": best_p1,
                "best_p1_recs": best_p1_recs,
                "best_any": best_any,
                "best_any_recs": best_any_recs,
            }
        )

    for (m, run), rlist in by_run.items():
        done_p1 = [r for r in rlist if _is_done(r) and r.get("resolved_rate") is not None]
        if len(done_p1) < 2:
            continue
        rb = max(float(r["resolved_rate"]) for r in done_p1)
        for r in done_p1:
            if abs(float(r["resolved_rate"]) - rb) <= eps:
                run_best_p1_keys.add((m, run, str(r["ckpt"])))

    train_running: list[str] = []
    train_starting: list[str] = []
    train_queued: list[str] = []
    train_stopped: list[str] = []
    train_unknown: list[str] = []
    seen_runs: set[tuple[str, str]] = set()
    for r in records:
        rk = (str(r["model"]), str(r["run"]))
        if rk in seen_runs:
            continue
        seen_runs.add(rk)
        ts = str(r.get("train_state") or "-")
        if ts == "RUNNING":
            train_running.append(str(r["run"]))
        elif ts == "STARTING":
            train_starting.append(str(r["run"]))
        elif ts == "QUEUED":
            train_queued.append(str(r["run"]))
        elif ts == "STOPPED":
            train_stopped.append(str(r["run"]))
        elif ts == "?":
            train_unknown.append(str(r["run"]))

    return {
        "base_by_model": resolved_base,
        "model_best_p1_keys": model_best_p1_keys,
        "model_best_p1_runs": model_best_p1_runs,
        "model_best_any_keys": model_best_any_keys,
        "run_best_p1_keys": run_best_p1_keys,
        "per_model": per_model,
        "train_running": train_running,
        "train_starting": train_starting,
        "train_queued": train_queued,
        "train_stopped": train_stopped,
        "train_unknown": train_unknown,
        "active": [r for r in records if _is_active(r)],
        "failed": [r for r in records if _is_failed(r)],
        "pending": [r for r in records if _is_pending(r)],
    }


def _fmt_ts(ts: float | None) -> str:
    if ts is None or ts <= 0:
        return "-"
    return dt.datetime.fromtimestamp(ts).strftime("%m-%d %H:%M")


def _safe_mtime(path: Path, now: float) -> float | None:
    try:
        m = path.stat().st_mtime
    except OSError:
        return None
    # Some cluster nodes write NFS timestamps +8h ahead (UTC treated as CST).
    if m > now + 3600:
        shifted = m - 8 * 3600
        if shifted <= now + 3600:
            return shifted
    return m


def _load_watch_active(status_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    active: dict[tuple[str, str], dict[str, Any]] = {}
    snap = _read_json(status_path)
    for r in snap.get("runs") or []:
        rname = r.get("name") or Path(str(r.get("run", ""))).name
        for j in r.get("active_jobs") or []:
            ckpt = str(j.get("ckpt") or "")
            if rname and ckpt:
                active[(rname, ckpt)] = j
    return active


def _load_published_ckpts(run_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    p = run_dir / "train" / "checkpoints.jsonl"
    if not p.is_file():
        return out
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            name = str(rec.get("name") or "")
            if name:
                out[name] = rec
    except OSError:
        pass
    return out


def _load_run_metrics(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Read async_eval/metrics.jsonl; keep latest row per checkpoint."""
    rows: dict[str, dict[str, Any]] = {}
    p = run_dir / "async_eval" / "metrics.jsonl"
    if not p.is_file():
        return rows
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            ckpt = str(rec.get("checkpoint") or "")
            if ckpt:
                rows[ckpt] = rec
    except OSError:
        pass
    return rows


def _run_model_name(
    run_dir: Path,
    spec: dict[str, Any],
    metrics_by_ckpt: dict[str, dict[str, Any]] | None = None,
) -> str:
    raw = (
        (spec.get("launch_args") or {}).get("model")
        or ((spec.get("baseline") or {}).get("models") or {}).get("policy", {}).get("name")
        or _read_json(run_dir / "train" / "experiment.json").get("model", {}).get("name")
    )
    if not raw and metrics_by_ckpt:
        base_row = metrics_by_ckpt.get("base")
        if base_row and base_row.get("weights"):
            raw = base_row["weights"]
    if raw:
        return _short_model(str(raw))
    return _infer_model_from_name(run_dir.name)


def _load_daemon_done_times(daemon_log: Path) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    if not daemon_log.is_file():
        return out
    pat = re.compile(r"^>>> \[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] ([^\s/]+)/([^\s/]+) (?:done|finalized)\b")
    try:
        for line in daemon_log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat.match(line)
            if m:
                ts = _parse_ts_str(m.group(1))
                if ts is not None:
                    out[(m.group(2), m.group(3))] = ts
    except OSError:
        pass
    return out


def _collect_from_runs(
    runs_dir: Path,
    active_jobs: dict[tuple[str, str], dict[str, Any]],
    done_times: dict[tuple[str, str], float],
    active_train_jobs: dict[str, dict[str, Any]] | None = None,
    local_train_runs: set[str] | None = None,
    *,
    ns_ok: bool = False,
    include_empty: bool = False,
) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    now = time.time()
    records: list[dict[str, Any]] = []
    train_jobs_map = active_train_jobs or {}
    local_runs = local_train_runs or set()

    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        ae_dir = run_dir / "async_eval"
        spec = _read_json(ae_dir / "spec.json")
        metrics_by_ckpt = _load_run_metrics(run_dir)
        model = _run_model_name(run_dir, spec, metrics_by_ckpt)
        pub_ckpts = _load_published_ckpts(run_dir)
        skipped = {p.name for p in (ae_dir / "skipped").iterdir()} if (ae_dir / "skipped").is_dir() else set()
        failed_dir = ae_dir / "failed"
        failed: dict[str, str] = {}
        if failed_dir.is_dir():
            for fp in failed_dir.iterdir():
                if fp.is_file():
                    try:
                        failed[fp.name] = fp.read_text(encoding="utf-8").strip() or "1"
                    except OSError:
                        failed[fp.name] = "?"

        progress_dir = ae_dir / "progress"
        progress_by_ckpt: dict[str, tuple[dict[str, Any], float | None]] = {}
        if progress_dir.is_dir():
            for pf in progress_dir.glob("*.json"):
                progress_by_ckpt[pf.stem] = (_read_json(pf), _safe_mtime(pf, now))

        # Determine checkpoints to display for this run.
        ckpts: set[str] = set(metrics_by_ckpt) | set(pub_ckpts)
        for (rname, ckpt) in active_jobs:
            if rname == run_dir.name:
                ckpts.add(ckpt)
        for ckpt, (pr, _) in progress_by_ckpt.items():
            if pr and not pr.get("finished"):
                ckpts.add(ckpt)

        train_state, train_job_id = _resolve_run_train_state(
            run_dir.name, run_dir, ckpts, train_jobs_map, local_runs, ns_ok
        )

        if not ckpts:
            if include_empty and (ae_dir.is_dir() or (run_dir / "train").is_dir()):
                records.append(
                    {
                        "model": model,
                        "run": run_dir.name,
                        "train_state": train_state,
                        "train_job_id": train_job_id,
                        "ckpt": "-",
                        "step": None,
                        "status": "NO_CKPT",
                        "scored": None,
                        "total": None,
                        "dropped": None,
                        "infra_errors": None,
                        "resolved_rate": None,
                        "pass_at_1_std": None,
                        "pass_any_rate": None,
                        "reward_mean": None,
                        "time_eval": None,
                        "updated_ts": _safe_mtime(run_dir / "train" / "metrics.jsonl", now)
                        or _safe_mtime(run_dir, now),
                        "source": str(run_dir),
                    }
                )
            continue

        for ckpt in sorted(ckpts, key=_ckpt_sort_key):
            if ckpt in metrics_by_ckpt:
                row = metrics_by_ckpt[ckpt]
                done_file = ae_dir / "done" / ckpt
                ts = (
                    done_times.get((run_dir.name, ckpt))
                    or _safe_mtime(done_file, now)
                    or _safe_mtime(ae_dir / "metrics.jsonl", now)
                )
                records.append(
                    {
                        "model": model,
                        "run": run_dir.name,
                        "train_state": train_state,
                        "train_job_id": train_job_id,
                        "ckpt": ckpt,
                        "step": row.get("step"),
                        "status": "DONE",
                        "scored": row.get("eval/trajectories_scored"),
                        "total": (row.get("eval/trajectories_scored") or 0)
                        + (row.get("eval/trajectories_dropped") or 0)
                        if row.get("eval/trajectories_scored") is not None
                        else None,
                        "dropped": row.get("eval/trajectories_dropped"),
                        "infra_errors": row.get("eval/infra_errors"),
                        "resolved_rate": row.get("eval/resolved_rate"),
                        "pass_at_1_std": row.get("eval/pass_at_1_std"),
                        "pass_any_rate": row.get("eval/pass_any_rate"),
                        "reward_mean": row.get("eval/reward_mean"),
                        "time_eval": row.get("time/eval"),
                        "updated_ts": ts,
                        "source_run": row.get("source_run"),
                        "source": str(ae_dir / "metrics.jsonl"),
                    }
                )
                continue

            # Not finalized in metrics.jsonl yet: check active job / progress / failed / skipped / pending.
            job = active_jobs.get((run_dir.name, ckpt))
            pr, pr_ts = progress_by_ckpt.get(ckpt, ({}, None))
            batch = pub_ckpts.get(ckpt, {}).get("batch")
            step = max(0, int(batch) - 1) if batch is not None else (0 if ckpt == "base" else None)

            if job is not None:
                td, tt = pr.get("trajectories_done"), pr.get("trajectories_total")
                state = str(job.get("state") or "RUN")
                jid = job.get("id")
                if td is not None and tt:
                    status = f"RUN#{jid} {td}/{tt}"
                else:
                    status = f"{state}#{jid}"
                t0 = job.get("started_at") or job.get("created_at")
                elapsed = (now - float(t0)) if t0 else None
                records.append(
                    {
                        "model": model,
                        "run": run_dir.name,
                        "train_state": train_state,
                        "train_job_id": train_job_id,
                        "ckpt": ckpt,
                        "step": step,
                        "status": status,
                        "scored": pr.get("trajectories_scored"),
                        "total": tt,
                        "dropped": pr.get("trajectories_dropped"),
                        "infra_errors": None,
                        "resolved_rate": pr.get("resolved_rate"),
                        "pass_at_1_std": None,
                        "pass_any_rate": None,
                        "reward_mean": pr.get("reward_mean"),
                        "time_eval": elapsed,
                        "updated_ts": pr_ts or now,
                        "source": str(progress_dir / f"{ckpt}.json"),
                    }
                )
            elif ckpt in skipped:
                if include_empty:
                    records.append(
                        {
                            "model": model,
                            "run": run_dir.name,
                            "train_state": train_state,
                            "train_job_id": train_job_id,
                            "ckpt": ckpt,
                            "step": step,
                            "status": "SKIPPED",
                            "scored": None,
                            "total": None,
                            "dropped": None,
                            "infra_errors": None,
                            "resolved_rate": None,
                            "pass_at_1_std": None,
                            "pass_any_rate": None,
                            "reward_mean": None,
                            "time_eval": None,
                            "updated_ts": _safe_mtime(ae_dir / "skipped" / ckpt, now),
                            "source": str(ae_dir / "skipped" / ckpt),
                        }
                    )
            else:
                st = f"FAILEDx{failed[ckpt]}" if ckpt in failed else "PENDING"
                records.append(
                    {
                        "model": model,
                        "run": run_dir.name,
                        "train_state": train_state,
                        "train_job_id": train_job_id,
                        "ckpt": ckpt,
                        "step": step,
                        "status": st,
                        "scored": pr.get("trajectories_scored") if pr else None,
                        "total": pr.get("trajectories_total") if pr else None,
                        "dropped": pr.get("trajectories_dropped") if pr else None,
                        "infra_errors": None,
                        "resolved_rate": pr.get("resolved_rate") if pr else None,
                        "pass_at_1_std": None,
                        "pass_any_rate": None,
                        "reward_mean": pr.get("reward_mean") if pr else None,
                        "time_eval": None,
                        "updated_ts": pr_ts or _safe_mtime(run_dir / "train" / "checkpoints.jsonl", now),
                        "source": str(run_dir / "train" / "checkpoints.jsonl"),
                    }
                )

    return records


_RE_NS_START = re.compile(r"^\[nodesched (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) .+?\] starting job=(\d+)", re.MULTILINE)
_RE_NS_END = re.compile(r"^\[nodesched (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) .+?\] finished rc=(\d+)", re.MULTILINE)
_RE_RUN_CKPT = re.compile(r"\[nodesched-eval\] run_dir=(\S+)\s+ckpt=(\S+)")
_RE_WB_KV = re.compile(r"^wandb:\s+(\S+)\s+([-+]?\d+(?:\.\d+)?|\S+)\s*$")
_RE_MODEL_JSON = re.compile(r'"model_name"\s*:\s*"([^"]+)"')


def _parse_ts_str(s: str) -> float | None:
    try:
        return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        return None


def _model_from_train_ns_log(ns_logs_dir: Path, run_name: str) -> str:
    tdir = ns_logs_dir / run_name
    if tdir.is_dir():
        for lf in sorted(tdir.glob("attempt*.rank0.log"), reverse=True):
            try:
                with lf.open("r", encoding="utf-8", errors="replace") as f:
                    head = f.read(200000)
                m = _RE_MODEL_JSON.search(head)
                if m:
                    return _short_model(m.group(1))
            except OSError:
                continue
    return _infer_model_from_name(run_name)


def _collect_from_ns_logs(
    ns_logs_dir: Path,
    existing_keys: set[tuple[str, str]],
    active_train_jobs: dict[str, dict[str, Any]] | None = None,
    local_train_runs: set[str] | None = None,
    *,
    ns_ok: bool = False,
) -> list[dict[str, Any]]:
    if not ns_logs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set(existing_keys)
    train_jobs_map = active_train_jobs or {}
    local_runs = local_train_runs or set()

    for job_dir in sorted(ns_logs_dir.glob("eval_*")):
        if not job_dir.is_dir():
            continue
        logs = sorted(job_dir.glob("attempt*.rank0.log"), reverse=True)
        for lf in logs:
            rc_file = Path(str(lf) + ".rc")
            if rc_file.is_file():
                try:
                    if rc_file.read_text(encoding="utf-8").strip() != "0":
                        continue
                except OSError:
                    pass
            try:
                size = lf.stat().st_size
                with lf.open("r", encoding="utf-8", errors="replace") as f:
                    head = f.read(4096)
                    if size > 16384:
                        f.seek(size - 16384)
                    tail = f.read()
            except OSError:
                continue

            m_end = None
            for m in _RE_NS_END.finditer(tail):
                m_end = m
            if m_end is None or m_end.group(2) != "0":
                continue

            m_rc = _RE_RUN_CKPT.search(head)
            if not m_rc:
                continue
            run_name = Path(m_rc.group(1)).name
            ckpt = m_rc.group(2)
            if (run_name, ckpt) in seen:
                continue

            # Parse W&B Run summary section in tail.
            idx = tail.rfind("wandb: Run summary:")
            if idx < 0:
                continue
            summary: dict[str, str] = {}
            for line in tail[idx:].splitlines()[1:]:
                if not line.startswith("wandb:"):
                    break
                if line.strip() == "wandb:":
                    break
                mk = _RE_WB_KV.match(line)
                if mk:
                    summary[mk.group(1)] = mk.group(2)

            if "eval/resolved_rate" not in summary:
                continue

            def _f(k: str) -> float | None:
                v = summary.get(k)
                if v is None:
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None

            def _i(k: str) -> int | None:
                v = _f(k)
                return int(round(v)) if v is not None else None

            m_start = _RE_NS_START.search(head)
            t_start = _parse_ts_str(m_start.group(1)) if m_start else None
            t_end = _parse_ts_str(m_end.group(1))
            dur = (t_end - t_start) if (t_start and t_end and t_end >= t_start) else None
            batch = _i("batch")
            step = max(0, batch - 1) if batch is not None else (0 if ckpt == "base" else None)

            train_state, train_job_id = _resolve_run_train_state(
                run_name, None, {ckpt}, train_jobs_map, local_runs, ns_ok
            )
            seen.add((run_name, ckpt))
            out.append(
                {
                    "model": _model_from_train_ns_log(ns_logs_dir, run_name),
                    "run": run_name,
                    "train_state": train_state,
                    "train_job_id": train_job_id,
                    "ckpt": ckpt,
                    "step": step,
                    "status": "DONE(log)",
                    "scored": _i("eval/trajectories_scored"),
                    "total": None,
                    "dropped": _i("eval/trajectories_dropped"),
                    "infra_errors": _i("eval/infra_errors"),
                    "resolved_rate": _f("eval/resolved_rate"),
                    "pass_at_1_std": _f("eval/pass_at_1_std"),
                    "pass_any_rate": _f("eval/pass_any_rate"),
                    "reward_mean": _f("eval/reward_mean"),
                    "time_eval": dur,
                    "updated_ts": t_end,
                    "source": str(lf),
                }
            )
            break

    return out


def _fmt_scored(rec: dict[str, Any]) -> str:
    sc = rec.get("scored")
    dr = rec.get("dropped")
    tot = rec.get("total")
    if sc is None:
        if dr is not None:
            return f"drop={dr}"
        return "-"
    if tot and tot != sc:
        base = f"{sc}/{tot}"
    else:
        base = str(sc)
    if dr:
        return f"{base} (-{dr})"
    return base


def _sort_records(records: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode == "time":
        return sorted(records, key=lambda r: (r.get("updated_ts") or 0.0), reverse=True)
    if mode == "score":
        return sorted(
            records,
            key=lambda r: (r.get("resolved_rate") is not None, r.get("resolved_rate") or -1.0),
            reverse=True,
        )
    if mode == "run":
        return sorted(records, key=lambda r: (r["run"], _ckpt_sort_key(r["ckpt"])))
    # Default: group by model, then base first, then run, then checkpoint order.
    return sorted(
        records,
        key=lambda r: (
            r["model"],
            0 if r["ckpt"] == "base" else 1,
            r["run"],
            _ckpt_sort_key(r["ckpt"]),
        ),
    )


def _normalize_run_pattern(raw: str) -> str:
    s = raw.strip().rstrip("/")
    if not s:
        return ""
    if "/" in s:
        return Path(s).name
    return s


def _load_ignore_list(path: Path) -> list[str]:
    if not path.is_file():
        return []
    out: list[str] = []
    seen: set[str] = set()
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            pat = _normalize_run_pattern(line)
            if pat and pat not in seen:
                out.append(pat)
                seen.add(pat)
    except OSError:
        pass
    return out


def _save_ignore_list(path: Path, entries: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    text = ("\n".join(entries) + "\n") if entries else ""
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _matches_ignore(run_name: str, patterns: list[str]) -> bool:
    low = run_name.lower()
    for pat in patterns:
        pl = pat.lower()
        if low == pl or fnmatch.fnmatchcase(low, pl):
            return True
    return False


def _fmt_bytes(nbytes: int) -> str:
    val = float(max(0, nbytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TiB"


def _path_size_bytes(path: Path) -> int:
    try:
        st = path.lstat()
    except OSError:
        return 0
    if path.is_symlink() or not path.is_dir():
        return st.st_size
    total = 0
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _remove_entry(entry: Path) -> None:
    if entry.is_symlink() or not entry.is_dir():
        entry.unlink()
    else:
        shutil.rmtree(entry)


def _is_safe_checkpoints_dir(resolved_root: Path) -> bool:
    if not resolved_root.is_dir():
        return False
    if resolved_root.name != "checkpoints":
        return False
    parent = resolved_root.parent
    if parent == resolved_root or parent.name in ("", "runs", "root", "workspace"):
        return False
    return True


def _cleanup_run_checkpoints(run_dir: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Delete on-disk checkpoint contents for ``run_dir`` while keeping logs/metrics.

    Handles both local ``<run>/train/checkpoints`` directories and symlinked
    checkpoint directories (e.g. pointing into another workspace's run dir), as
    well as any stray checkpoint directories referenced by ``checkpoints.jsonl``
    belonging to this run.
    """
    removed: list[str] = []
    freed_bytes = 0
    errors: list[str] = []
    visited_roots: set[Path] = set()
    handled_paths: set[Path] = set()

    for ckpt_root in (run_dir / "train" / "checkpoints", run_dir / "checkpoints"):
        is_link = ckpt_root.is_symlink()
        if not is_link and not ckpt_root.is_dir():
            continue
        try:
            resolved_root = ckpt_root.resolve()
        except OSError:
            continue
        if not _is_safe_checkpoints_dir(resolved_root):
            continue
        if resolved_root in visited_roots:
            continue
        visited_roots.add(resolved_root)

        root_had_error = False
        try:
            entries = sorted(resolved_root.iterdir(), key=lambda p: _ckpt_sort_key(p.name))
        except OSError as exc:
            errors.append(f"{resolved_root}: {exc}")
            continue

        for entry in entries:
            sz = _path_size_bytes(entry)
            if not dry_run:
                try:
                    _remove_entry(entry)
                except OSError as exc:
                    errors.append(f"{entry}: {exc}")
                    root_had_error = True
                    continue
            removed.append(entry.name)
            freed_bytes += sz
            try:
                handled_paths.add(entry if entry.is_symlink() else entry.resolve())
            except OSError:
                handled_paths.add(entry)

        if not is_link and not dry_run and not root_had_error:
            try:
                ckpt_root.rmdir()
            except OSError:
                pass

    # Fallback: clean any remaining checkpoint directories referenced by checkpoints.jsonl
    # that still exist on disk and belong to this run.
    allowed_run_names = {k.lower() for k in _run_lookup_keys(run_dir.name, run_dir)}
    for idx_path in (run_dir / "train" / "checkpoints.jsonl", run_dir / "checkpoints.jsonl"):
        if not idx_path.is_file():
            continue
        try:
            lines = idx_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            candidates: list[Path] = []
            sampler_path = str(rec.get("sampler_path") or "").strip()
            if sampler_path:
                sp = Path(sampler_path)
                if sp.name == "policy":
                    candidates.append(sp.parent)
            state_path = str(rec.get("state_path") or "").strip()
            if state_path:
                candidates.append(Path(state_path))

            for cand in candidates:
                if cand.is_symlink() or not cand.exists():
                    continue
                try:
                    rp = cand.resolve()
                except OSError:
                    continue
                if rp in handled_paths or rp.parent in visited_roots:
                    continue
                if not _is_safe_checkpoints_dir(rp.parent):
                    continue
                owner = rp.parent.parent
                if owner.name == "train":
                    owner = owner.parent
                if owner.name.lower() not in allowed_run_names:
                    continue

                sz = _path_size_bytes(rp)
                if not dry_run:
                    try:
                        _remove_entry(rp)
                    except OSError as exc:
                        errors.append(f"{rp}: {exc}")
                        continue
                removed.append(rp.name)
                freed_bytes += sz
                handled_paths.add(rp)

    return {
        "run": run_dir.name,
        "removed": removed,
        "freed_bytes": freed_bytes,
        "errors": errors,
    }


def _active_run_reasons(
    run_dir: Path,
    active_train_jobs: dict[str, dict[str, Any]],
    local_train_runs: set[str],
    active_eval_jobs: dict[tuple[str, str], dict[str, Any]],
    *,
    ns_ok: bool,
) -> list[str]:
    reasons: list[str] = []
    train_state, train_job_id = _resolve_run_train_state(
        run_dir.name, run_dir, set(), active_train_jobs, local_train_runs, ns_ok
    )
    if train_state in ("RUNNING", "STARTING", "QUEUED"):
        jid_part = f"#{train_job_id}" if train_job_id is not None else ""
        reasons.append(f"train={train_state}{jid_part}")
    eval_ckpts = sorted(
        (ckpt for (rname, ckpt) in active_eval_jobs if rname == run_dir.name),
        key=_ckpt_sort_key,
    )
    if eval_ckpts:
        reasons.append(f"eval={','.join(eval_ckpts)}")
    return reasons


def _handle_rm_runs(args: argparse.Namespace) -> int:
    patterns: list[str] = []
    for raw in args.rm_runs:
        pat = _normalize_run_pattern(raw)
        if pat and pat not in patterns:
            patterns.append(pat)
    if not patterns:
        print("no valid run pattern specified", file=sys.stderr)
        return 1

    entries = _load_ignore_list(args.ignore_file)
    added: list[str] = []
    for pat in patterns:
        if pat not in entries:
            entries.append(pat)
            added.append(pat)

    prefix = "[dry-run] " if args.dry_run else ""
    if added:
        if not args.dry_run:
            _save_ignore_list(args.ignore_file, entries)
        verb = "would hide" if args.dry_run else "hidden"
        print(f"{prefix}{verb} from eval_summary: {', '.join(added)}")
    else:
        print(f"{prefix}already hidden in eval_summary: {', '.join(patterns)}")

    matched_runs: list[Path] = []
    if args.runs_dir.is_dir():
        matched_runs = [
            p
            for p in sorted(args.runs_dir.iterdir())
            if p.is_dir() and _matches_ignore(p.name, patterns)
        ]

    if not matched_runs:
        print(f"{prefix}no matching run directories found under {args.runs_dir}")
        return 0

    active_train_jobs: dict[str, dict[str, Any]] = {}
    local_train_runs: set[str] = set()
    active_eval_jobs: dict[tuple[str, str], dict[str, Any]] = {}
    ns_ok = False
    if not args.force:
        active_train_jobs, ns_ok, _ = _load_active_train_jobs(enabled=not args.no_ns)
        local_train_runs = _load_local_train_runs()
        active_eval_jobs = _load_watch_active(args.watch_status)

    total_freed = 0
    cleaned_runs = 0
    no_ckpt_runs: list[str] = []
    had_errors = False

    for run_dir in matched_runs:
        if not args.force:
            reasons = _active_run_reasons(
                run_dir,
                active_train_jobs,
                local_train_runs,
                active_eval_jobs,
                ns_ok=ns_ok,
            )
            if reasons:
                print(
                    f"{prefix}skipped ckpt cleanup for {run_dir.name} "
                    f"(active: {', '.join(reasons)}; pass --force to delete anyway)",
                    file=sys.stderr,
                )
                continue

        res = _cleanup_run_checkpoints(run_dir, dry_run=args.dry_run)
        if res["removed"]:
            cleaned_runs += 1
            total_freed += res["freed_bytes"]
            ckpts_str = ", ".join(res["removed"])
            size_str = _fmt_bytes(res["freed_bytes"])
            if args.dry_run:
                print(f"{prefix}would clean ckpts for {run_dir.name}: {ckpts_str} ({size_str})")
            else:
                print(f"cleaned ckpts for {run_dir.name}: {ckpts_str} ({size_str} freed)")
        elif not res["errors"]:
            no_ckpt_runs.append(run_dir.name)

        for err in res["errors"]:
            had_errors = True
            print(f"error cleaning {run_dir.name}: {err}", file=sys.stderr)

    if no_ckpt_runs:
        print(f"{prefix}no checkpoints on disk for: {', '.join(no_ckpt_runs)}")
    if cleaned_runs > 1:
        action = "would free" if args.dry_run else "total freed"
        print(f"{prefix}{action}: {_fmt_bytes(total_freed)} across {cleaned_runs} run(s)")

    return 1 if had_errors else 0


def _render_table(
    records: list[dict[str, Any]],
    *,
    markdown: bool = False,
    group_by_model: bool = True,
    group_by_run: bool = True,
    color: bool = False,
    highlights: dict[str, Any] | None = None,
) -> str:
    headers = [
        "MODEL",
        "RUN",
        "TRAIN",
        "CKPT",
        "STEP",
        "STATUS",
        "SCORED",
        "PASS@1 (±STD)",
        "ΔBASE",
        "PASS_ANY",
        "REWARD",
        "TIME",
        "UPDATED",
    ]
    if not records:
        return "(no matching evaluation records)"

    hl = highlights if highlights is not None else _compute_highlights(records)
    base_by_model: dict[str, dict[str, Any]] = hl["base_by_model"]
    model_best_p1: set[tuple[str, str, str]] = hl["model_best_p1_keys"]
    model_best_p1_runs: set[tuple[str, str]] = hl["model_best_p1_runs"]
    model_best_any: set[tuple[str, str, str]] = hl["model_best_any_keys"]
    run_best_p1: set[tuple[str, str, str]] = hl["run_best_p1_keys"]

    rows: list[list[str]] = []
    metas: list[dict[str, Any]] = []
    for r in records:
        model = str(r["model"])
        run = str(r["run"])
        ckpt = str(r["ckpt"])
        key = (model, run, ckpt)
        done = _is_done(r)
        is_base = ckpt == "base" and done
        is_mb_p1 = key in model_best_p1
        is_mb_any = key in model_best_any
        is_rb_p1 = key in run_best_p1

        base_rec = base_by_model.get(model)
        base_p1 = float(base_rec["resolved_rate"]) if (base_rec and base_rec.get("resolved_rate") is not None) else None
        p1_val = float(r["resolved_rate"]) if r.get("resolved_rate") is not None else None
        delta_val = (p1_val - base_p1) if (done and not is_base and p1_val is not None and base_p1 is not None) else None

        p1_str = _fmt_pass1(r.get("resolved_rate"), r.get("pass_at_1_std"))
        any_str = _fmt_pct(r.get("pass_any_rate"))
        delta_str = _fmt_delta(p1_val if done else None, base_p1, is_base=is_base)

        if markdown:
            if is_mb_p1 and p1_str != "-":
                p1_str = f"**★ {p1_str}**"
            elif is_rb_p1 and p1_str != "-":
                p1_str = f"**{p1_str}**"
            if is_mb_any and any_str != "-":
                any_str = f"**{any_str}**"
            if is_mb_p1 and delta_str not in ("-", "base"):
                delta_str = f"**{delta_str}**"
        else:
            if is_mb_p1 and p1_str != "-":
                p1_str = f"*{p1_str}"
            if is_mb_any and any_str != "-":
                any_str = f"*{any_str}"

        train_state = str(r.get("train_state") or "-")
        rows.append(
            [
                model,
                run,
                train_state,
                ckpt,
                "-" if r["step"] is None else str(r["step"]),
                str(r["status"]),
                _fmt_scored(r),
                p1_str,
                delta_str,
                any_str,
                _fmt_float(r.get("reward_mean")),
                _fmt_dur(r.get("time_eval")),
                _fmt_ts(r.get("updated_ts")),
            ]
        )
        metas.append(
            {
                "rec": r,
                "train_state": train_state,
                "done": done,
                "active": _is_active(r),
                "failed": _is_failed(r),
                "pending": _is_pending(r),
                "is_base": is_base,
                "is_mb_p1": is_mb_p1,
                "is_mb_any": is_mb_any,
                "is_rb_p1": is_rb_p1,
                "is_mb_run": (model, run) in model_best_p1_runs,
                "delta": delta_val,
            }
        )

    if markdown:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---", "---", "---", "---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---"]) + " |",
        ]
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    right_cols = {4, 6, 7, 8, 9, 10, 11}
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]

    def _pad(val: str, col: int) -> str:
        return val.rjust(widths[col]) if col in right_cols else val.ljust(widths[col])

    def _style_cell(val: str, col: int, meta: dict[str, Any]) -> str:
        padded = _pad(val, col)
        if not color or not val:
            return padded

        r = meta["rec"]
        if col == 0:  # MODEL
            return _style(padded, _Ansi.BOLD, _Ansi.CYAN, color=True)
        if col == 1:  # RUN
            if meta["is_base"]:
                return _style(padded, _Ansi.CYAN, color=True)
            if meta["is_mb_run"]:
                return _style(padded, _Ansi.BOLD, color=True)
            return padded
        if col == 2:  # TRAIN
            ts = meta["train_state"]
            if ts == "RUNNING":
                return _style(padded, _Ansi.BOLD, _Ansi.GREEN, color=True)
            if ts == "STARTING":
                return _style(padded, _Ansi.BOLD, _Ansi.YELLOW, color=True)
            if ts == "QUEUED":
                return _style(padded, _Ansi.YELLOW, color=True)
            if ts == "?":
                return _style(padded, _Ansi.DIM, _Ansi.YELLOW, color=True)
            return _style(padded, _Ansi.DIM, color=True)
        if col == 3:  # CKPT
            if meta["is_base"]:
                return _style(padded, _Ansi.BOLD, _Ansi.CYAN, color=True)
            if meta["is_mb_p1"]:
                return _style(padded, _Ansi.BOLD, _Ansi.GREEN, color=True)
            if meta["is_rb_p1"]:
                return _style(padded, _Ansi.BOLD, color=True)
            if meta["active"]:
                return _style(padded, _Ansi.BOLD, _Ansi.MAGENTA, color=True)
            if meta["failed"]:
                return _style(padded, _Ansi.BOLD, _Ansi.RED, color=True)
            return padded
        if col == 4:  # STEP
            return _style(padded, _Ansi.DIM, color=True)
        if col == 5:  # STATUS
            if meta["done"]:
                return _style(padded, _Ansi.DIM, _Ansi.GREEN, color=True)
            if meta["active"]:
                return _style(padded, _Ansi.BOLD, _Ansi.MAGENTA, color=True)
            if meta["failed"]:
                return _style(padded, _Ansi.BOLD, _Ansi.RED, color=True)
            if meta["pending"]:
                return _style(padded, _Ansi.MAGENTA, color=True)
            return _style(padded, _Ansi.DIM, color=True)
        if col == 6:  # SCORED
            if (r.get("dropped") or 0) > 0 or (r.get("infra_errors") or 0) > 0:
                return _style(padded, _Ansi.BOLD, _Ansi.MAGENTA, color=True)
            if meta["active"]:
                return _style(padded, _Ansi.MAGENTA, color=True)
            return _style(padded, _Ansi.DIM, color=True)
        if col == 7:  # PASS@1 (±STD)
            if val == "-":
                return _style(padded, _Ansi.DIM, color=True)
            if not meta["done"]:
                return _style(padded, _Ansi.DIM, _Ansi.MAGENTA, color=True)
            pad_prefix = " " * (widths[col] - len(val))
            if " ±" in val:
                main_part, std_part = val.split(" ±", 1)
                std_part = " ±" + std_part
            else:
                main_part, std_part = val, ""
            if meta["is_mb_p1"]:
                styled_main = _style(main_part, _Ansi.BOLD, _Ansi.GREEN, color=True)
                styled_std = _style(std_part, _Ansi.GREEN, color=True)
            elif meta["is_base"]:
                styled_main = _style(main_part, _Ansi.BOLD, _Ansi.CYAN, color=True)
                styled_std = _style(std_part, _Ansi.DIM, color=True)
            elif meta["delta"] is not None and meta["delta"] < -1e-9:
                styled_main = _style(main_part, _Ansi.RED, color=True)
                styled_std = _style(std_part, _Ansi.DIM, color=True)
            elif meta["is_rb_p1"]:
                styled_main = _style(main_part, _Ansi.BOLD, color=True)
                styled_std = _style(std_part, _Ansi.DIM, color=True)
            else:
                styled_main = main_part
                styled_std = _style(std_part, _Ansi.DIM, color=True)
            return pad_prefix + styled_main + styled_std
        if col == 8:  # ΔBASE
            if meta["is_base"]:
                return _style(padded, _Ansi.CYAN, color=True)
            delta = meta["delta"]
            if delta is None or abs(delta) < 5e-5:
                return _style(padded, _Ansi.DIM, color=True)
            if meta["is_mb_p1"] and delta > 0:
                return _style(padded, _Ansi.BOLD, _Ansi.GREEN, color=True)
            if delta > 0:
                return _style(padded, _Ansi.GREEN, color=True)
            return _style(padded, _Ansi.RED, color=True)
        if col == 9:  # PASS_ANY
            if val == "-":
                return _style(padded, _Ansi.DIM, color=True)
            if meta["is_mb_any"]:
                return _style(padded, _Ansi.BOLD, _Ansi.CYAN, color=True)
            if meta["is_base"]:
                return _style(padded, _Ansi.CYAN, color=True)
            if meta["is_mb_p1"]:
                return _style(padded, _Ansi.GREEN, color=True)
            return padded
        # REWARD, TIME, UPDATED
        return _style(padded, _Ansi.DIM, color=True)

    header_line = "  ".join(
        _style(_pad(h, i), _Ansi.BOLD, color=color) for i, h in enumerate(headers)
    )
    header_sep = "  ".join("-" * w for w in widths)
    total_width = len(header_sep)
    run_sep = ("- " * ((total_width + 1) // 2))[:total_width].rstrip()

    lines = [header_line, _style(header_sep, _Ansi.DIM, color=color)]
    prev_model = None
    prev_run = None
    for row, meta in zip(rows, metas):
        same_model = prev_model is not None and row[0] == prev_model
        same_run = same_model and prev_run is not None and row[1] == prev_run
        if prev_model is not None:
            if group_by_model and not same_model:
                lines.append("")
            elif group_by_run and not same_run:
                lines.append(_style(run_sep, _Ansi.DIM, color=color))
        display_row = list(row)
        if group_by_model and same_model:
            display_row[0] = ""
        if group_by_run and same_run:
            display_row[1] = ""
            display_row[2] = ""
        prev_model = row[0]
        prev_run = row[1]
        lines.append("  ".join(_style_cell(val, i, meta) for i, val in enumerate(display_row)))
    return "\n".join(lines)


def _render_highlights(
    highlights: dict[str, Any],
    *,
    markdown: bool = False,
    color: bool = False,
) -> str:
    per_model: list[dict[str, Any]] = highlights["per_model"]
    train_running: list[str] = highlights.get("train_running", [])
    train_starting: list[str] = highlights.get("train_starting", [])
    train_queued: list[str] = highlights.get("train_queued", [])
    train_stopped: list[str] = highlights.get("train_stopped", [])
    train_unknown: list[str] = highlights.get("train_unknown", [])
    active: list[dict[str, Any]] = highlights["active"]
    failed: list[dict[str, Any]] = highlights["failed"]
    pending: list[dict[str, Any]] = highlights["pending"]

    has_train_info = bool(train_running or train_starting or train_queued or train_stopped or train_unknown)
    has_any_best = any(m["best_p1"] is not None or m["best_any"] is not None for m in per_model)
    if not has_any_best and not has_train_info and not active and not failed and not pending:
        return ""

    def _rec_ref(r: dict[str, Any]) -> str:
        return f"{r['run']} / {r['ckpt']}"

    if markdown:
        lines = ["**Highlights:**"]
        for m in per_model:
            if m["best_p1"] is None and m["best_any"] is None:
                continue
            base = m["base"]
            base_p1 = float(base["resolved_rate"]) if (base and base.get("resolved_rate") is not None) else None
            base_any = float(base["pass_any_rate"]) if (base and base.get("pass_any_rate") is not None) else None
            base_desc = ""
            if base_p1 is not None:
                base_desc = f" (base `{_fmt_pct(base_p1)}`"
                if base_any is not None:
                    base_desc += f" / any `{_fmt_pct(base_any)}`"
                base_desc += ")"
            parts: list[str] = []
            if m["best_p1_recs"]:
                top = m["best_p1_recs"][0]
                p1_txt = _fmt_pass1(top.get("resolved_rate"), top.get("pass_at_1_std"))
                d = _fmt_delta(top.get("resolved_rate"), base_p1, is_base=(top.get("ckpt") == "base"))
                d_txt = f" (`{d}`)" if d not in ("-", "base") else ""
                tied = ""
                if len(m["best_p1_recs"]) > 1:
                    others = ", ".join(f"`{r['run']}/{r['ckpt']}`" for r in m["best_p1_recs"][1:])
                    tied = f" (tied: {others})"
                parts.append(f"best pass@1 **`{p1_txt}`**{d_txt} @ `{top['run']}/{top['ckpt']}`{tied}")
            if m["best_any_recs"]:
                top = m["best_any_recs"][0]
                any_txt = _fmt_pct(top.get("pass_any_rate"))
                d = _fmt_delta(top.get("pass_any_rate"), base_any, is_base=(top.get("ckpt") == "base"))
                d_txt = f" (`{d}`)" if d not in ("-", "base") else ""
                tied = ""
                if len(m["best_any_recs"]) > 1:
                    others = ", ".join(f"`{r['run']}/{r['ckpt']}`" for r in m["best_any_recs"][1:])
                    tied = f" (tied: {others})"
                parts.append(f"best pass_any **`{any_txt}`**{d_txt} @ `{top['run']}/{top['ckpt']}`{tied}")
            lines.append(f"- **{m['model']}**{base_desc}: " + "; ".join(parts))
        if has_train_info:
            tparts: list[str] = []
            if train_running:
                tparts.append(f"{len(train_running)} running")
            if train_starting:
                tparts.append(f"{len(train_starting)} starting")
            if train_queued:
                tparts.append(f"{len(train_queued)} queued")
            if train_stopped:
                tparts.append(f"{len(train_stopped)} stopped")
            if train_unknown:
                tparts.append(f"{len(train_unknown)} unknown")
            lines.append(f"- **Training runs:** {', '.join(tparts)}")
        if active:
            items = ", ".join(
                f"`{r['run']}/{r['ckpt']}` ({r['status']}, {_fmt_dur(r.get('time_eval'))})" for r in active
            )
            lines.append(f"- **Eval running ({len(active)}):** {items}")
        if failed:
            items = ", ".join(f"`{r['run']}/{r['ckpt']}` ({r['status']})" for r in failed)
            lines.append(f"- **Failed ({len(failed)}):** {items}")
        if pending:
            items = ", ".join(f"`{r['run']}/{r['ckpt']}`" for r in pending[:8])
            more = f" +{len(pending) - 8} more" if len(pending) > 8 else ""
            lines.append(f"- **Pending ({len(pending)}):** {items}{more}")
        return "\n".join(lines)

    legend = "(* = model-best, bold = run-best)" if color else "(* = model-best)"
    lines = [
        _style("Highlights", _Ansi.BOLD, color=color)
        + "  "
        + _style(legend, _Ansi.DIM, color=color)
    ]

    for m in per_model:
        if m["best_p1"] is None and m["best_any"] is None:
            continue
        base = m["base"]
        base_p1 = float(base["resolved_rate"]) if (base and base.get("resolved_rate") is not None) else None
        base_any = float(base["pass_any_rate"]) if (base and base.get("pass_any_rate") is not None) else None
        model_hdr = "  " + _style(m["model"], _Ansi.BOLD, _Ansi.CYAN, color=color)
        if base_p1 is not None:
            base_info = f"base {_fmt_pct(base_p1)}"
            if base_any is not None:
                base_info += f" / any {_fmt_pct(base_any)}"
            model_hdr += "  " + _style(f"({base_info})", _Ansi.CYAN, color=color)
        lines.append(model_hdr)

        if m["best_p1_recs"]:
            top = m["best_p1_recs"][0]
            p1_txt = _fmt_pass1(top.get("resolved_rate"), top.get("pass_at_1_std"))
            d = _fmt_delta(top.get("resolved_rate"), base_p1, is_base=(top.get("ckpt") == "base"))
            d_part = ""
            if d not in ("-", "base"):
                d_color = _Ansi.GREEN if d.startswith("+") else (_Ansi.RED if d.startswith("-") else _Ansi.DIM)
                d_part = " " + _style(f"({d})", _Ansi.BOLD, d_color, color=color)
            elif d == "base":
                d_part = " " + _style("(base)", _Ansi.CYAN, color=color)
            tied_part = ""
            if len(m["best_p1_recs"]) > 1:
                others = ", ".join(_rec_ref(r) for r in m["best_p1_recs"][1:])
                tied_part = "  " + _style(f"(+{len(m['best_p1_recs']) - 1} tied: {others})", _Ansi.DIM, color=color)
            lines.append(
                "    "
                + _style("* Best PASS@1  :", _Ansi.BOLD, _Ansi.GREEN, color=color)
                + " "
                + _style(p1_txt, _Ansi.BOLD, _Ansi.GREEN, color=color)
                + d_part
                + "  "
                + _style("@", _Ansi.DIM, color=color)
                + " "
                + _style(_rec_ref(top), _Ansi.BOLD, color=color)
                + tied_part
            )

        if m["best_any_recs"]:
            top = m["best_any_recs"][0]
            any_txt = _fmt_pct(top.get("pass_any_rate"))
            d = _fmt_delta(top.get("pass_any_rate"), base_any, is_base=(top.get("ckpt") == "base"))
            d_part = ""
            if d not in ("-", "base"):
                d_color = _Ansi.CYAN if d.startswith("+") else (_Ansi.RED if d.startswith("-") else _Ansi.DIM)
                d_part = " " + _style(f"({d})", d_color, color=color)
            elif d == "base":
                d_part = " " + _style("(base)", _Ansi.CYAN, color=color)
            tied_part = ""
            if len(m["best_any_recs"]) > 1:
                others = ", ".join(_rec_ref(r) for r in m["best_any_recs"][1:])
                tied_part = "  " + _style(f"(+{len(m['best_any_recs']) - 1} tied: {others})", _Ansi.DIM, color=color)
            lines.append(
                "    "
                + _style("* Best PASS_ANY:", _Ansi.BOLD, _Ansi.CYAN, color=color)
                + " "
                + _style(any_txt, _Ansi.BOLD, _Ansi.CYAN, color=color)
                + d_part
                + "  "
                + _style("@", _Ansi.DIM, color=color)
                + " "
                + _rec_ref(top)
                + tied_part
            )

    if has_train_info:
        tparts_styled: list[str] = []
        if train_running:
            tparts_styled.append(_style(f"{len(train_running)} running", _Ansi.BOLD, _Ansi.GREEN, color=color))
        if train_starting:
            tparts_styled.append(_style(f"{len(train_starting)} starting", _Ansi.BOLD, _Ansi.YELLOW, color=color))
        if train_queued:
            tparts_styled.append(_style(f"{len(train_queued)} queued", _Ansi.YELLOW, color=color))
        if train_stopped:
            tparts_styled.append(_style(f"{len(train_stopped)} stopped", _Ansi.DIM, color=color))
        if train_unknown:
            tparts_styled.append(_style(f"{len(train_unknown)} unknown", _Ansi.DIM, _Ansi.YELLOW, color=color))
        lines.append(
            "  "
            + _style("Training runs:", _Ansi.BOLD, color=color)
            + " "
            + ", ".join(tparts_styled)
        )

    if active:
        lines.append("  " + _style(f"Eval running ({len(active)}):", _Ansi.BOLD, _Ansi.MAGENTA, color=color))
        for r in active:
            dur = _fmt_dur(r.get("time_eval"))
            detail = f"[{r['status']}, {dur}]" if dur != "-" else f"[{r['status']}]"
            lines.append(
                "    "
                + _style(">", _Ansi.BOLD, _Ansi.MAGENTA, color=color)
                + f" {_rec_ref(r)}  "
                + _style(detail, _Ansi.MAGENTA, color=color)
            )

    if failed:
        lines.append("  " + _style(f"Failed ({len(failed)}):", _Ansi.BOLD, _Ansi.RED, color=color))
        for r in failed:
            lines.append(
                "    "
                + _style("!", _Ansi.BOLD, _Ansi.RED, color=color)
                + f" {_rec_ref(r)}  "
                + _style(f"[{r['status']}]", _Ansi.RED, color=color)
            )

    if pending:
        preview = ", ".join(f"{r['run']}/{r['ckpt']}" for r in pending[:8])
        more = f" (+{len(pending) - 8} more)" if len(pending) > 8 else ""
        lines.append(
            "  "
            + _style(f"Pending ({len(pending)}):", _Ansi.MAGENTA, color=color)
            + " "
            + _style(preview + more, _Ansi.DIM, color=color)
        )

    return "\n".join(lines)


def _render_csv(records: list[dict[str, Any]]) -> str:
    fields = [
        "model",
        "run",
        "train_state",
        "train_job_id",
        "ckpt",
        "step",
        "status",
        "scored",
        "dropped",
        "infra_errors",
        "resolved_rate",
        "pass_at_1_std",
        "pass_any_rate",
        "reward_mean",
        "time_eval",
        "updated",
        "source",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for r in records:
        row = {k: r.get(k) for k in fields if k != "updated"}
        row["updated"] = _fmt_ts(r.get("updated_ts"))
        writer.writerow(row)
    return buf.getvalue().rstrip("\n")


def collect_records(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[str], dict[str, dict[str, Any]], str | None]:
    active_jobs = _load_watch_active(args.watch_status)
    done_times = _load_daemon_done_times(DEFAULT_DAEMON_LOG)
    active_train_jobs, ns_ok, ns_error = _load_active_train_jobs(enabled=not args.no_ns)
    local_train_runs = _load_local_train_runs()
    records = _collect_from_runs(
        args.runs_dir,
        active_jobs,
        done_times,
        active_train_jobs,
        local_train_runs,
        ns_ok=ns_ok,
        include_empty=args.all,
    )

    if args.with_ns_logs:
        existing: set[tuple[str, str]] = set()
        for r in records:
            if r["status"] == "DONE":
                existing.add((r["run"], r["ckpt"]))
                if r.get("source_run"):
                    existing.add((str(r["source_run"]), r["ckpt"]))
        records.extend(
            _collect_from_ns_logs(
                args.ns_logs_dir,
                existing,
                active_train_jobs,
                local_train_runs,
                ns_ok=ns_ok,
            )
        )

    if args.done_only:
        records = [r for r in records if str(r["status"]).startswith("DONE")]

    if not args.include_backfill:
        records = [r for r in records if "backfill" not in r["run"].lower()]

    exclude_patterns: list[str] = []
    if not args.include_hidden:
        exclude_patterns.extend(_load_ignore_list(args.ignore_file))
    if args.exclude:
        exclude_patterns.extend(_normalize_run_pattern(p) for p in args.exclude if _normalize_run_pattern(p))

    hidden_runs: list[str] = []
    if exclude_patterns:
        kept = []
        hidden_set: set[str] = set()
        for r in records:
            if _matches_ignore(r["run"], exclude_patterns):
                if r["run"] not in hidden_set:
                    hidden_runs.append(r["run"])
                    hidden_set.add(r["run"])
            else:
                kept.append(r)
        records = kept

    # Capture per-model base checkpoints before substring/state filtering so ΔBASE works on filtered views.
    base_by_model = _extract_base_by_model(records)

    if args.running:
        records = [r for r in records if _is_train_running(r)]
    elif args.stopped:
        records = [r for r in records if _is_train_stopped(r)]

    if args.filters:
        needles = [f.lower() for f in args.filters]
        records = [
            r
            for r in records
            if any(
                n in r["run"].lower() or n in r["model"].lower() or n in r["ckpt"].lower()
                for n in needles
            )
        ]

    return _sort_records(records, args.sort), hidden_runs, base_by_model, ns_error


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  ./script/eval_summary.py                  # all evaluated/active/pending checkpoints\n"
            "  ./script/eval_summary.py 38fn             # filter by run/model substring\n"
            "  ./script/eval_summary.py --running        # only runs currently training\n"
            "  ./script/eval_summary.py --stopped        # only runs whose training has stopped\n"
            "  ./script/eval_summary.py --rm <run> ...   # hide run(s) from summary and delete their ckpts\n"
            "  ./script/eval_summary.py --hide <run> ... # hide unwanted run(s) from summary (keeps files)\n"
            "  ./script/eval_summary.py --unhide <run>   # restore hidden run(s) (or `--unhide all`)\n"
            "  ./script/eval_summary.py --hidden         # list hidden runs\n"
            "  ./script/eval_summary.py --include-hidden # show hidden runs temporarily\n"
            "  ./script/eval_summary.py -x <run>         # exclude run(s) for this call only\n"
            "  ./script/eval_summary.py --sort score     # rank by pass@1 descending\n"
            "  ./script/eval_summary.py --md             # markdown table\n"
            "  ./script/eval_summary.py --watch 30       # refresh every 30s\n"
        ),
    )
    ap.add_argument("filters", nargs="*", help="Optional case-insensitive substrings matching run, model, or ckpt")
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help=f"Runs directory (default: {DEFAULT_RUNS_DIR})")
    ap.add_argument("--ns-logs-dir", type=Path, default=_default_ns_logs_dir(), help="NodeSched logs directory for deleted runs")
    ap.add_argument("--watch-status", type=Path, default=DEFAULT_WATCH_STATUS, help="eval_ns_watch status.json path")
    ap.add_argument("--ignore-file", type=Path, default=DEFAULT_IGNORE_FILE, help=f"Hidden runs file (default: {DEFAULT_IGNORE_FILE})")
    ap.add_argument("--rm", dest="rm_runs", nargs="+", metavar="RUN", help="Persistently hide run name(s) or glob pattern(s) from summary AND delete their on-disk checkpoints")
    ap.add_argument("--hide", dest="hide_runs", nargs="+", metavar="RUN", help="Persistently hide run name(s) or glob pattern(s) from summary (keeps all files)")
    ap.add_argument("--force", action="store_true", help="With --rm, also delete checkpoints of runs that currently have an active training or eval job")
    ap.add_argument("--dry-run", action="store_true", help="With --rm, preview which runs and checkpoints would be hidden/deleted without modifying anything")
    ap.add_argument("--unhide", "--restore", dest="unhide_runs", nargs="+", metavar="RUN", help="Restore hidden run name(s) (use 'all' to clear all)")
    ap.add_argument("--hidden", action="store_true", help="List persistently hidden runs and exit")
    ap.add_argument("--include-hidden", action="store_true", help="Include hidden runs in output")
    ap.add_argument("-x", "--exclude", action="append", default=[], metavar="PATTERN", help="Exclude run name/glob for this invocation only (repeatable)")
    ap.add_argument("--with-ns-logs", action="store_true", help="Also scan NodeSched logs for deleted runs (default: off)")
    ap.add_argument("--done-only", action="store_true", help="Only show completed evaluations")
    run_flt = ap.add_mutually_exclusive_group()
    run_flt.add_argument("--running", action="store_true", help="Only show runs whose training job is currently running/queued")
    run_flt.add_argument("--stopped", action="store_true", help="Only show runs whose training job has stopped")
    ap.add_argument("--no-ns", action="store_true", help="Skip querying NodeSched for training run status")
    ap.add_argument("--all", action="store_true", help="Also list runs with no checkpoints yet and skipped checkpoints")
    ap.add_argument("--include-backfill", action="store_true", help="Include backfill runs in output")
    ap.add_argument("--sort", choices=["model", "time", "run", "score"], default="model", help="Sort order (default: model)")
    ap.add_argument("--color", choices=["auto", "always", "never"], default="auto", help="ANSI color output (default: auto)")
    ap.add_argument("--no-highlights", action="store_true", help="Omit the highlights summary block below the table")
    fmt = ap.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="Print JSON")
    fmt.add_argument("--csv", action="store_true", help="Print CSV")
    fmt.add_argument("--md", action="store_true", help="Print Markdown table")
    ap.add_argument("--watch", type=float, metavar="SECONDS", help="Refresh every SECONDS")
    args = ap.parse_args(argv)

    if args.rm_runs:
        rc = _handle_rm_runs(args)
        if rc != 0:
            sys.exit(rc)
        return

    if args.hide_runs:
        entries = _load_ignore_list(args.ignore_file)
        added: list[str] = []
        for raw in args.hide_runs:
            pat = _normalize_run_pattern(raw)
            if pat and pat not in entries:
                entries.append(pat)
                added.append(pat)
        _save_ignore_list(args.ignore_file, entries)
        if added:
            print(f"hidden from eval_summary (files kept): {', '.join(added)}")
        else:
            print("already hidden (no change)")
        return

    if args.unhide_runs:
        entries = _load_ignore_list(args.ignore_file)
        if any(x.strip().lower() == "all" for x in args.unhide_runs):
            _save_ignore_list(args.ignore_file, [])
            print(f"cleared all {len(entries)} hidden run(s)")
            return
        targets = {_normalize_run_pattern(raw).lower() for raw in args.unhide_runs if _normalize_run_pattern(raw)}
        kept = [e for e in entries if e.lower() not in targets]
        removed = [e for e in entries if e.lower() in targets]
        _save_ignore_list(args.ignore_file, kept)
        if removed:
            print(f"restored to eval_summary: {', '.join(removed)}")
        else:
            print("no matching hidden run found")
        return

    if args.hidden:
        entries = _load_ignore_list(args.ignore_file)
        if not entries:
            print(f"(no hidden runs; ignore file: {args.ignore_file})")
        else:
            print(f"Hidden runs ({len(entries)}, file: {args.ignore_file}):")
            for e in entries:
                print(f"  - {e}")
        return

    if args.watch is not None and args.watch <= 0:
        ap.error("--watch must be positive")

    color = _use_color(args.color) and not args.md

    try:
        while True:
            records, hidden_runs, base_by_model, ns_error = collect_records(args)
            if args.watch is not None and sys.stdout.isatty():
                sys.stdout.write("\033[2J\033[H")
            if args.watch is not None:
                title = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] SWE Async Eval Summary ({len(records)} rows)"
                print(_style(title, _Ansi.BOLD, color=color) + "\n")
            if args.json:
                print(json.dumps(records, ensure_ascii=False, indent=2), flush=True)
            elif args.csv:
                print(_render_csv(records), flush=True)
            else:
                highlights = _compute_highlights(records, base_by_model)
                print(
                    _render_table(
                        records,
                        markdown=args.md,
                        group_by_model=(args.sort == "model"),
                        group_by_run=(args.sort in ("model", "run")),
                        color=color,
                        highlights=highlights,
                    ),
                    flush=True,
                )
                if not args.no_highlights:
                    hl_text = _render_highlights(highlights, markdown=args.md, color=color)
                    if hl_text:
                        print("\n" + hl_text, flush=True)
                if ns_error and not args.md:
                    ns_msg = f"(note: NodeSched query failed ({ns_error}); training states shown as ?)"
                    print("\n" + _style(ns_msg, _Ansi.DIM, color=color), flush=True)
                if hidden_runs and not args.md:
                    hidden_msg = (
                        f"({len(hidden_runs)} hidden run(s): {', '.join(hidden_runs)}; "
                        f"--include-hidden to show, --unhide <run> to restore)"
                    )
                    print("\n" + _style(hidden_msg, _Ansi.DIM, color=color), flush=True)
            if args.watch is None:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
