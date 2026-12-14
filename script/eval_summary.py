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
import sys
import time
from typing import Any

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
    *,
    include_empty: bool = False,
) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    now = time.time()
    records: list[dict[str, Any]] = []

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

        if not ckpts:
            if include_empty and (ae_dir.is_dir() or (run_dir / "train").is_dir()):
                records.append(
                    {
                        "model": model,
                        "run": run_dir.name,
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
) -> list[dict[str, Any]]:
    if not ns_logs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set(existing_keys)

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

            seen.add((run_name, ckpt))
            out.append(
                {
                    "model": _model_from_train_ns_log(ns_logs_dir, run_name),
                    "run": run_name,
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


def _render_table(
    records: list[dict[str, Any]],
    *,
    markdown: bool = False,
    group_by_model: bool = True,
    group_by_run: bool = True,
) -> str:
    headers = ["MODEL", "RUN", "CKPT", "STEP", "STATUS", "SCORED", "PASS@1 (±STD)", "PASS_ANY", "REWARD", "TIME", "UPDATED"]
    rows: list[list[str]] = []
    for r in records:
        rows.append(
            [
                str(r["model"]),
                str(r["run"]),
                str(r["ckpt"]),
                "-" if r["step"] is None else str(r["step"]),
                str(r["status"]),
                _fmt_scored(r),
                _fmt_pass1(r.get("resolved_rate"), r.get("pass_at_1_std")),
                _fmt_pct(r.get("pass_any_rate")),
                _fmt_float(r.get("reward_mean")),
                _fmt_dur(r.get("time_eval")),
                _fmt_ts(r.get("updated_ts")),
            ]
        )

    if not rows:
        return "(no matching evaluation records)"

    if markdown:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---", "---", "---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---"]) + " |",
        ]
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    right_cols = {3, 5, 6, 7, 8, 9}
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]

    def fmt_row(cols: list[str]) -> str:
        parts = []
        for i, val in enumerate(cols):
            parts.append(val.rjust(widths[i]) if i in right_cols else val.ljust(widths[i]))
        return "  ".join(parts)

    header_sep = "  ".join("-" * w for w in widths)
    total_width = len(header_sep)
    run_sep = ("- " * ((total_width + 1) // 2))[:total_width].rstrip()

    lines = [fmt_row(headers), header_sep]
    prev_model = None
    prev_run = None
    for row in rows:
        same_model = prev_model is not None and row[0] == prev_model
        same_run = same_model and prev_run is not None and row[1] == prev_run
        if prev_model is not None:
            if group_by_model and not same_model:
                lines.append("")
            elif group_by_run and not same_run:
                lines.append(run_sep)
        display_row = list(row)
        if group_by_model and same_model:
            display_row[0] = ""
        if group_by_run and same_run:
            display_row[1] = ""
        prev_model = row[0]
        prev_run = row[1]
        lines.append(fmt_row(display_row))
    return "\n".join(lines)


def _render_csv(records: list[dict[str, Any]]) -> str:
    fields = [
        "model",
        "run",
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


def collect_records(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    active_jobs = _load_watch_active(args.watch_status)
    done_times = _load_daemon_done_times(DEFAULT_DAEMON_LOG)
    records = _collect_from_runs(args.runs_dir, active_jobs, done_times, include_empty=args.all)

    if args.with_ns_logs:
        existing: set[tuple[str, str]] = set()
        for r in records:
            if r["status"] == "DONE":
                existing.add((r["run"], r["ckpt"]))
                if r.get("source_run"):
                    existing.add((str(r["source_run"]), r["ckpt"]))
        records.extend(_collect_from_ns_logs(args.ns_logs_dir, existing))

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

    return _sort_records(records, args.sort), hidden_runs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  ./script/eval_summary.py                  # all evaluated/active/pending checkpoints\n"
            "  ./script/eval_summary.py 38fn             # filter by run/model substring\n"
            "  ./script/eval_summary.py --rm <run> ...   # hide unwanted run(s) from summary (keeps files)\n"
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
    ap.add_argument("--rm", "--hide", dest="hide_runs", nargs="+", metavar="RUN", help="Persistently hide run name(s) or glob pattern(s) from summary (does not delete files)")
    ap.add_argument("--unhide", "--restore", dest="unhide_runs", nargs="+", metavar="RUN", help="Restore hidden run name(s) (use 'all' to clear all)")
    ap.add_argument("--hidden", action="store_true", help="List persistently hidden runs and exit")
    ap.add_argument("--include-hidden", action="store_true", help="Include hidden runs in output")
    ap.add_argument("-x", "--exclude", action="append", default=[], metavar="PATTERN", help="Exclude run name/glob for this invocation only (repeatable)")
    ap.add_argument("--with-ns-logs", action="store_true", help="Also scan NodeSched logs for deleted runs (default: off)")
    ap.add_argument("--done-only", action="store_true", help="Only show completed evaluations")
    ap.add_argument("--all", action="store_true", help="Also list runs with no checkpoints yet and skipped checkpoints")
    ap.add_argument("--include-backfill", action="store_true", help="Include backfill runs in output")
    ap.add_argument("--sort", choices=["model", "time", "run", "score"], default="model", help="Sort order (default: model)")
    fmt = ap.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="Print JSON")
    fmt.add_argument("--csv", action="store_true", help="Print CSV")
    fmt.add_argument("--md", action="store_true", help="Print Markdown table")
    ap.add_argument("--watch", type=float, metavar="SECONDS", help="Refresh every SECONDS")
    args = ap.parse_args(argv)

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

    try:
        while True:
            records, hidden_runs = collect_records(args)
            if args.watch is not None and sys.stdout.isatty():
                sys.stdout.write("\033[2J\033[H")
            if args.watch is not None:
                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] SWE Async Eval Summary ({len(records)} rows)\n")
            if args.json:
                print(json.dumps(records, ensure_ascii=False, indent=2), flush=True)
            elif args.csv:
                print(_render_csv(records), flush=True)
            else:
                print(
                    _render_table(
                        records,
                        markdown=args.md,
                        group_by_model=(args.sort == "model"),
                        group_by_run=(args.sort in ("model", "run")),
                    ),
                    flush=True,
                )
                if hidden_runs and not args.md:
                    print(
                        f"\n({len(hidden_runs)} hidden run(s): {', '.join(hidden_runs)}; "
                        f"--include-hidden to show, --unhide <run> to restore)",
                        flush=True,
                    )
            if args.watch is None:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
