#!/usr/bin/env python3
"""Zero-GPU NodeSched (`ns`) asynchronous SWE evaluation watcher & dispatcher.

Runs in the user's personal container on CPU (0 GPUs). Periodically polls queued
training runs' `train/checkpoints.jsonl` and `async_eval/` state, and submits an
on-demand `ns submit` single-checkpoint evaluation job ONLY when a new
checkpoint is ready. GPUs are released automatically by NodeSched as soon as
each checkpoint finishes.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import glob
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from arl.experiments import eval_defaults, eval_service
from arl.utils.eval_io import published_checkpoints, storage_error

REPO = Path(__file__).resolve().parents[2]
WORKER_SCRIPT = REPO / "script" / "eval_async_ns.sh"
DEFAULT_STATE = REPO / "logs" / "eval_ns_watch"
RETRY_COOLDOWN_S = 60.0
REPORT_EVERY_S = 600.0


def state_dir() -> Path:
    return Path(os.environ.get("ARL_EVAL_WATCH_DIR") or DEFAULT_STATE)


def log(msg: str) -> None:
    try:
        print(f">>> [{time.strftime('%F %T')}] {msg}", flush=True)
    except (BrokenPipeError, OSError):
        pass


def _atomic_write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


def _fmt_dur(s: float | None) -> str:
    if s is None or s < 0:
        return "-"
    s_int = int(s)
    if s_int >= 3600:
        return f"{s_int // 3600}h{s_int % 3600 // 60:02d}m"
    return f"{s_int // 60}m{s_int % 60:02d}s"


def _detect_nodesched_host() -> str:
    url = os.environ.get("NODESCHED_URL", "").strip()
    if not url:
        user = os.environ.get("NODESCHED_USER") or os.environ.get("RGT_USER") or os.environ.get("USER") or "root"
        for candidate in (Path(f"/root/{user}/.nodesched/url"), Path("/root/share/script/.nodesched_url")):
            with contextlib.suppress(OSError):
                text = candidate.read_text().strip()
                if text:
                    url = text
                    break
    url = url or "http://10.0.134.70:9800"
    host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    return host


def _ns_env() -> dict[str, str]:
    env = dict(os.environ)
    host = _detect_nodesched_host()
    if host:
        cur = env.get("no_proxy") or env.get("NO_PROXY") or "localhost,127.0.0.1"
        parts = [p.strip() for p in cur.split(",") if p.strip()]
        if host not in parts:
            parts.append(host)
        joined = ",".join(parts)
        env["no_proxy"] = joined
        env["NO_PROXY"] = joined
    return env


def _run_ns(args: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["ns", *args],
        cwd=str(REPO),
        env=_ns_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def ns_list_jobs(*, include_all: bool = False) -> list[dict]:
    args = ["ls", "--mine", "--json"]
    if include_all:
        args.insert(1, "-a")
    proc = _run_ns(args, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ns {' '.join(args)} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}")
    text = proc.stdout.strip()
    if not text:
        return []
    data = json.loads(text)
    return data if isinstance(data, list) else []


def ns_cancel(job_ref: str | int) -> tuple[bool, str]:
    proc = _run_ns(["cancel", str(job_ref)], timeout=30)
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, out


def _sanitize_job_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_.-")
    return (cleaned or "swe_eval")[:60]


def make_job_name(run_name: str, ckpt: str, attempt: int = 1) -> str:
    suffix = f"_a{attempt}" if attempt > 1 else ""
    max_run_len = 60 - len("eval_") - len("_") - len(ckpt) - len(suffix)
    short_run = run_name[: max(8, max_run_len)]
    return _sanitize_job_name(f"eval_{short_run}_{ckpt}{suffix}")


# ── Queue management ─────────────────────────────────────────────────────────


@contextlib.contextmanager
def _queue_locked(st: Path):
    st.mkdir(parents=True, exist_ok=True)
    with open(st / "queue.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        yield


def read_queue(st: Path | None = None) -> list[str]:
    st = st or state_dir()
    try:
        return [x.strip() for x in (st / "queue").read_text().splitlines() if x.strip()]
    except FileNotFoundError:
        return []


def _write_queue(lines: list[str], st: Path | None = None) -> None:
    st = st or state_dir()
    _atomic_write(st / "queue", "".join(x + "\n" for x in lines))


def _resolve_input(raw: str) -> str:
    if glob.has_magic(raw):
        return os.path.abspath(raw)
    p = Path(raw)
    if p.is_dir():
        return str(p.resolve())
    in_runs = REPO / "runs" / raw
    if in_runs.is_dir():
        return str(in_runs.resolve())
    # Allow pre-registering a run name/path before training creates its directory.
    if "/" not in raw:
        return str((REPO / "runs" / raw).resolve())
    return os.path.abspath(raw)


def expand_queue(lines: list[str]) -> tuple[list[Path], list[Path]]:
    """Expand queue lines into (existing_dirs, pending_dirs_not_created_yet)."""
    excl = {str(Path(x[1:]).resolve()) for x in lines if x.startswith("!")}
    existing: dict[Path, None] = {}
    pending: dict[Path, None] = {}
    for x in lines:
        if x.startswith("!"):
            continue
        if glob.has_magic(x):
            for h in sorted(glob.glob(x)):
                p = Path(h).resolve()
                if p.is_dir() and str(p) not in excl:
                    existing[p] = None
        else:
            p = Path(x).resolve()
            if str(p) in excl:
                continue
            if p.is_dir():
                existing[p] = None
            else:
                pending[p] = None
    return list(existing), list(pending)


def queue_add(items: list[str], st: Path | None = None) -> list[str]:
    st = st or state_dir()
    msgs = []
    with _queue_locked(st):
        q = read_queue(st)
        existing, pending = expand_queue(q)
        known = set(existing) | set(pending)
        for raw in items:
            it = _resolve_input(raw)
            if f"!{it}" in q:
                q.remove(f"!{it}")
                msgs.append(f"un-excluded {it}")
            if it in q or (not glob.has_magic(it) and Path(it).resolve() in known):
                msgs.append(f"already queued: {it}")
                continue
            q.append(it)
            if not glob.has_magic(it) and not Path(it).is_dir():
                msgs.append(f"queued {it} (not created yet; watcher will pick it up once training creates async_eval/spec.json)")
            else:
                msgs.append(f"queued {it}")
        _write_queue(q, st)
    return msgs


def queue_rm(items: list[str], st: Path | None = None) -> list[str]:
    st = st or state_dir()
    msgs = []
    with _queue_locked(st):
        q = read_queue(st)
        existing, pending = expand_queue(q)
        all_runs = existing + pending
        for raw in items:
            a = _resolve_input(raw)
            if a in q:
                q.remove(a)
                msgs.append(f"removed {a}")
                continue
            if raw in q:
                q.remove(raw)
                msgs.append(f"removed {raw}")
                continue
            hit = [p for p in all_runs if str(p) == a or p.name == raw]
            if not hit:
                msgs.append(f"!!! not in the queue: {raw}")
                continue
            for p in hit:
                if str(p) in q:
                    q.remove(str(p))
                ex2, _ = expand_queue(q)
                if p in ex2:
                    q.append(f"!{p}")
                msgs.append(f"removed {p}")
        _write_queue(q, st)
    return msgs


# ── Dispatched job tracking ──────────────────────────────────────────────────


def _dispatched_path(st: Path) -> Path:
    return st / "dispatched.json"


def load_dispatched(st: Path) -> dict[str, dict]:
    try:
        data = json.loads(_dispatched_path(st).read_text())
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def save_dispatched(st: Path, data: dict[str, dict]) -> None:
    _atomic_write(_dispatched_path(st), json.dumps(data, indent=1, ensure_ascii=False))


def _disp_key(run_path: Path, ckpt: str) -> str:
    return f"{run_path.resolve()}::{ckpt}"


def clear_dispatched_for(run_path: Path, ckpts: list[str], st: Path | None = None) -> None:
    st = st or state_dir()
    data = load_dispatched(st)
    changed = False
    for name in ckpts:
        key = _disp_key(run_path, name)
        if key in data:
            del data[key]
            changed = True
    if changed:
        save_dispatched(st, data)


# ── Run state ────────────────────────────────────────────────────────────────


@dataclass
class WatchedRun:
    path: Path
    run: eval_service.Run
    ngpus: int
    tp: int
    dp: int
    giveup_streak: int = 0
    stopped: str = ""
    finished: bool = False
    unreachable: bool = False
    state: str = "idle"
    cooldown_until: dict[str, float] = field(default_factory=dict)
    pending_since: dict[str, float] = field(default_factory=dict)


def load_watched_run(
    path: Path,
    *,
    ngpus_override: int | None,
    sampler_tp: int | None,
    sampler_dp: int | None,
) -> WatchedRun | str:
    spec_p = path / "async_eval" / "spec.json"
    try:
        spec = json.loads(spec_p.read_text())
    except FileNotFoundError:
        return "waiting for async_eval/spec.json"
    except (OSError, ValueError) as exc:
        return f"cannot load {spec_p}: {exc}"

    spec_tp = spec.get("sampler_tp", eval_defaults.SAMPLER_TP)
    effective_tp = sampler_tp if sampler_tp is not None else spec_tp
    if isinstance(effective_tp, bool) or not isinstance(effective_tp, int) or effective_tp < 1:
        return f"invalid sampler_tp={effective_tp}"

    ngpus = ngpus_override if ngpus_override is not None else effective_tp
    if ngpus < 1:
        return f"invalid ngpus={ngpus}"

    loaded = eval_service.load_run(path, sampler_dp, ngpus, sampler_tp)
    if isinstance(loaded, str):
        return loaded
    dp = loaded.dp
    tp = ngpus // dp
    return WatchedRun(path=path, run=loaded, ngpus=ngpus, tp=tp, dp=dp)


def _eval_job_identity(job: dict) -> tuple[str, str] | None:
    env = job.get("env") or {}
    r = env.get("ARL_EVAL_RUN")
    c = env.get("ARL_EVAL_CKPT")
    if r and c:
        return str(Path(r).resolve()), str(c)
    return None


def _is_eval_job(job: dict) -> bool:
    if _eval_job_identity(job) is not None:
        return True
    cmd = str(job.get("command") or "")
    return "--worker-once" in cmd or "arl.experiments.async_swe_eval" in cmd


def _pending_ckpts(run: eval_service.Run, retries: int, active_ckpts: set[str]) -> list[str]:
    done = eval_service._done_set(run) | eval_service.skipped_checkpoints(run)
    pts = eval_service.eval_points(run)
    return [
        n
        for n in pts
        if n not in done and n not in active_ckpts and not eval_service.gave_up(run, n, retries)
    ]


def _increment_failed(run: eval_service.Run, name: str, *, set_to: int | None = None) -> int:
    fp = run.out / "failed" / name
    fp.parent.mkdir(parents=True, exist_ok=True)
    if set_to is not None:
        n = set_to
    else:
        try:
            n = int(fp.read_text().strip() or 0) + 1
        except (FileNotFoundError, ValueError):
            n = 1
    _atomic_write(fp, str(n))
    return n


# ── Watcher daemon ───────────────────────────────────────────────────────────


class Watcher:
    def __init__(self, a: argparse.Namespace, st: Path | None = None):
        self.a = a
        self.st = st or state_dir()
        self.runs: dict[Path, WatchedRun] = {}
        self.waiting_dirs: dict[Path, str] = {}
        self.dispatched: dict[str, dict] = load_dispatched(self.st)
        self.t_start = time.time()
        self.last_report = 0.0
        self.last_ns_error = ""

    def sync_queue(self, *, dry_run: bool = False) -> None:
        with _queue_locked(self.st):
            existing, pending = expand_queue(read_queue(self.st))
        want = set(existing)
        for p in list(self.runs):
            if p not in want or not p.is_dir():
                self.runs.pop(p)
                log(f"- {p.name}: removed from watch queue")
        self.waiting_dirs = {p: "waiting for run directory" for p in pending}
        for p in existing:
            if p in self.runs:
                continue
            wr = load_watched_run(
                p,
                ngpus_override=self.a.ngpus,
                sampler_tp=self.a.sampler_tp,
                sampler_dp=self.a.sampler_dp,
            )
            if isinstance(wr, str):
                if self.waiting_dirs.get(p) != wr:
                    self.waiting_dirs[p] = wr
                    if not dry_run:
                        log(f"... {p.name}: {wr}")
                continue
            self.waiting_dirs.pop(p, None)
            if not dry_run:
                (wr.run.out / "done").mkdir(parents=True, exist_ok=True)
                (wr.run.out / "failed").mkdir(parents=True, exist_ok=True)
            self.runs[p] = wr
            log(
                f"+ watching {p}  eval_every={wr.run.every} eval_at_start={wr.run.at_start}  "
                f"ngpus={wr.ngpus} ({wr.dp} x TP={wr.tp})"
            )

    def build_submit_cmd(self, wr: WatchedRun, ckpt: str, job_name: str) -> list[str]:
        cmd = [
            "ns",
            "submit",
            "-n",
            job_name,
            "-N",
            "1",
            "-g",
            str(wr.ngpus),
            "-w",
            str(REPO),
            "-e",
            f"ARL_ROOT={REPO}",
            "-e",
            f"ARL_EVAL_RUN={wr.path.resolve()}",
            "-e",
            f"ARL_EVAL_CKPT={ckpt}",
            "-e",
            f"EVAL_UTIL={self.a.util}",
        ]
        if self.a.sampler_tp is not None:
            cmd += ["-e", f"EVAL_TP={self.a.sampler_tp}"]
        if self.a.sampler_dp is not None:
            cmd += ["-e", f"SAMPLER_DP={self.a.sampler_dp}"]
        for opt_env in (
            "WANDB_API_KEY",
            "WANDB_MODE",
            "KERNEL_RL_WANDB_PROXY",
            "SWE_EVAL_TOKEN_FILE",
            "ARL_EVAL_INFRA_RETRY_PERCENT",
            "ARL_EVAL_TRAJ_RETRIES",
            "KERNEL_RL_ENGRAM_CONFIG",
            "KERNEL_RL_SPECULATIVE_CONFIG",
            "KERNEL_RL_MTP_TOKENS",
            "EFS_COMPILE_CACHE_ENABLE",
            "EFS_COMPILE_CACHE_DIR",
            "EFS_COMPILE_CACHE_TAG",
            "EFS_COMPILE_CACHE_SAVE",
        ):
            val = os.environ.get(opt_env)
            if val:
                cmd += ["-e", f"{opt_env}={val}"]
        if self.a.priority is not None:
            cmd += ["-p", str(self.a.priority)]
        if self.a.max_time is not None:
            cmd += ["--max-time", str(self.a.max_time)]
        if self.a.exclude:
            cmd += ["--exclude", self.a.exclude]
        if self.a.log_dir:
            cmd += ["--log-dir", self.a.log_dir]
        if self.a.ns_retries and self.a.ns_retries > 0:
            cmd += ["--retries", str(self.a.ns_retries)]
        if self.a.stall_timeout and self.a.stall_timeout > 0:
            cmd += ["--stall-timeout", str(self.a.stall_timeout)]
        cmd += [
            "--",
            "bash",
            str(WORKER_SCRIPT),
            "--worker-once",
            shlex.quote(str(wr.path.resolve())),
            shlex.quote(ckpt),
        ]
        return cmd

    def _reconcile_dispatched(self, active_jobs: list[dict], *, dry_run: bool = False) -> None:
        active_by_id = {j.get("id"): j for j in active_jobs if j.get("id") is not None}
        active_by_name = {j.get("name"): j for j in active_jobs if j.get("name")}
        active_by_key = {
            _disp_key(Path(ident[0]), ident[1]): j
            for j in active_jobs
            if (ident := _eval_job_identity(j)) is not None
        }

        missing_keys = [
            key
            for key, info in list(self.dispatched.items())
            if key not in active_by_key
            and info.get("job_id") not in active_by_id
            and info.get("job_name") not in active_by_name
        ]
        if not missing_keys:
            return

        history_by_id: dict[int, dict] = {}
        history_by_name: dict[str, dict] = {}
        with contextlib.suppress(Exception):
            hist = ns_list_jobs(include_all=True)
            for j in hist:
                if j.get("id") is not None:
                    history_by_id[j["id"]] = j
                if j.get("name") and j["name"] not in history_by_name:
                    history_by_name[j["name"]] = j

        changed = False
        for key in missing_keys:
            info = self.dispatched.pop(key)
            changed = True
            run_path = Path(info["run"]).resolve()
            ckpt = info["ckpt"]
            wr = self.runs.get(run_path)
            if wr is None:
                continue

            if ckpt in eval_service._done_set(wr.run):
                wr.giveup_streak = 0
                log(f"{wr.path.name}/{ckpt} done (ns job {info.get('job_name')})")
                continue

            if ckpt in eval_service.skipped_checkpoints(wr.run):
                log(f"{wr.path.name}/{ckpt} skipped (ns job {info.get('job_name')} ended)")
                continue

            hist_job = history_by_id.get(info.get("job_id")) or history_by_name.get(info.get("job_name"))
            state = (hist_job or {}).get("state", "UNKNOWN")
            rc = (hist_job or {}).get("exit_code")
            msg = (hist_job or {}).get("message", "")

            if state == "CANCELLED":
                if not dry_run:
                    _increment_failed(wr.run, ckpt, set_to=self.a.retries)
                log(
                    f"!!! {wr.path.name}/{ckpt}: ns job {info.get('job_name')} was CANCELLED ({msg}); "
                    f"not auto-resubmitting (run `redo {wr.path.name} {ckpt}` to re-evaluate)"
                )
                continue

            if not dry_run:
                from arl.experiments import async_swe_eval

                started_at = (hist_job or {}).get("started_at") or info.get("submitted_at") or 0.0
                finished_at = (hist_job or {}).get("finished_at") or time.time()
                elapsed = max(0.0, float(finished_at) - float(started_at)) if started_at else 0.0
                salvaged = async_swe_eval.finalize_latest_attempt(
                    wr.path,
                    ckpt,
                    min_mtime=float(info.get("submitted_at") or 0.0),
                    elapsed=elapsed,
                )
                if salvaged is not None:
                    wr.giveup_streak = 0
                    log(
                        f"{wr.path.name}/{ckpt} finalized from completed attempt "
                        f"(ns job {info.get('job_name')}, resolved={salvaged.get('eval/resolved_rate')}, "
                        f"scored={salvaged.get('eval/trajectories_scored')}, "
                        f"infra_errors={salvaged.get('eval/infra_errors')})"
                    )
                    continue

            if rc == os.EX_TEMPFAIL:
                wr.cooldown_until[ckpt] = time.monotonic() + max(RETRY_COOLDOWN_S, self.a.poll)
                log(
                    f"WARNING: {wr.path.name}/{ckpt} deferred (storage unavailable, rc={rc}); "
                    f"retry budget preserved"
                )
                continue

            n = _increment_failed(wr.run, ckpt) if not dry_run else 1
            log(
                f"!!! {wr.path.name}/{ckpt} failed (ns job={info.get('job_name')}, state={state}, "
                f"rc={rc}, attempt {n}/{self.a.retries}; check `ns logs {info.get('job_name')}`)"
            )
            if n >= self.a.retries:
                wr.giveup_streak += 1
                if wr.giveup_streak >= 2:
                    wr.stopped = "two checkpoints in a row gave up -- environment or weights likely broken"
                    log(f"!!! stopping {wr.path.name}: {wr.stopped}. Fix it, then `redo` or `rm` + `add`.")
                else:
                    log(f"!!! giving up on {wr.path.name}/{ckpt}, moving on")
            else:
                wr.cooldown_until[ckpt] = time.monotonic() + RETRY_COOLDOWN_S

        if changed and not dry_run:
            save_dispatched(self.st, self.dispatched)

    def _cancel_skipped_active(self, active_jobs: list[dict], *, dry_run: bool = False) -> None:
        for job in active_jobs:
            ident = _eval_job_identity(job)
            if ident is None:
                continue
            wr = self.runs.get(Path(ident[0]))
            if wr is None:
                continue
            ckpt = ident[1]
            if ckpt in eval_service.skipped_checkpoints(wr.run):
                jref = job.get("id") or job.get("name")
                if dry_run:
                    log(f"[dry-run] would cancel skipped active ns job {jref} ({wr.path.name}/{ckpt})")
                else:
                    ok, out = ns_cancel(jref)
                    log(f"cancelled skipped checkpoint {wr.path.name}/{ckpt} (ns job {jref}, ok={ok}): {out}")

    def tick(self, *, dry_run: bool = False) -> list[tuple[str, str, list[str]]]:
        """Run one poll/dispatch cycle. Returns list of (run_name, ckpt, ns_cmd) submitted."""
        self.sync_queue(dry_run=dry_run)
        try:
            active_jobs = ns_list_jobs(include_all=False)
            if self.last_ns_error:
                log("ns controller reachable again")
                self.last_ns_error = ""
        except Exception as exc:  # noqa: BLE001
            err = str(exc)
            if err != self.last_ns_error:
                log(f"WARNING: cannot query ns jobs: {err}")
                self.last_ns_error = err
            if not dry_run:
                self.write_status([])
            return []

        self._cancel_skipped_active(active_jobs, dry_run=dry_run)
        self._reconcile_dispatched(active_jobs, dry_run=dry_run)

        active_eval_jobs = [j for j in active_jobs if _is_eval_job(j)]
        active_by_run: dict[Path, dict[str, dict]] = {}
        active_names = {j.get("name") for j in active_jobs if j.get("name")}
        for j in active_eval_jobs:
            ident = _eval_job_identity(j)
            if ident is not None:
                active_by_run.setdefault(Path(ident[0]), {})[ident[1]] = j

        now_mono = time.monotonic()
        now_wall = time.time()
        candidates: list[tuple[float, WatchedRun, str]] = []

        for wr in self.runs.values():
            run_active = active_by_run.get(wr.path, {})
            pts = eval_service.eval_points(wr.run)
            done = eval_service._done_set(wr.run) | eval_service.skipped_checkpoints(wr.run)
            if wr.stopped:
                gave_up_now = [
                    p for p in pts if p not in done and eval_service.gave_up(wr.run, p, self.a.retries)
                ]
                if len(gave_up_now) >= 2:
                    wr.state = f"stopped: {wr.stopped}"
                    continue
                # User cleared failed attempts via `redo`; automatically resume watching.
                wr.stopped = ""
                wr.giveup_streak = 0
                log(f"{wr.path.name}: resuming watch after failed checkpoints were cleared")

            if "final" in pts and all(p in done for p in pts):
                if not wr.finished:
                    log(f"{wr.path.name}: all evaluation checkpoints completed or skipped")
                wr.finished = True
                wr.state = "finished"
                continue
            wr.finished = False

            pending = _pending_ckpts(wr.run, self.a.retries, set(run_active))
            if not pending:
                if run_active:
                    names = ", ".join(f"{c}({j.get('state', '?')})" for c, j in run_active.items())
                    wr.state = f"active in ns: {names}"
                else:
                    failed = [
                        p
                        for p in pts
                        if p not in done and eval_service.gave_up(wr.run, p, self.a.retries)
                    ]
                    if failed:
                        wr.state = f"retry limit reached for {', '.join(failed)} (use redo to retry)"
                    else:
                        wr.state = "idle (0 GPUs; waiting for new checkpoint)"
                continue

            if len(run_active) >= self.a.max_per_run:
                names = ", ".join(f"{c}({j.get('state', '?')})" for c, j in run_active.items())
                wr.state = f"active in ns: {names} ({len(pending)} more waiting)"
                continue

            next_name = pending[0]
            cool = wr.cooldown_until.get(next_name, 0.0)
            if cool > now_mono:
                wr.state = f"cooldown before retrying {next_name} ({int(cool - now_mono)}s left)"
                continue

            wr.state = f"ready to submit {next_name}"
            candidates.append((wr.pending_since.setdefault(next_name, now_wall), wr, next_name))

        candidates.sort(key=lambda x: x[0])
        active_count = len(active_eval_jobs)
        submitted: list[tuple[str, str, list[str]]] = []

        for _, wr, ckpt in candidates:
            if active_count >= self.a.max_concurrent:
                wr.state = f"waiting for eval slot ({active_count}/{self.a.max_concurrent} active in ns; next: {ckpt})"
                continue

            cfg = wr.run.spec["baseline" if ckpt == "base" else "evaluation"]
            endpoint = cfg["evaluate"].get("options", {}).get("swe_endpoint") or ""
            if not eval_service.eval_reachable(endpoint):
                if not wr.unreachable:
                    log(f"!!! {wr.path.name}: SWE service unreachable ({endpoint}); deferring ns submit")
                wr.unreachable = True
                wr.state = f"waiting for SWE service ({endpoint}) before submitting {ckpt}"
                continue
            if wr.unreachable:
                log(f"{wr.path.name}: SWE service reachable again")
                wr.unreachable = False

            # Pick a collision-free job name.
            try:
                prev_fails = int((wr.run.out / "failed" / ckpt).read_text().strip() or 0)
            except (FileNotFoundError, ValueError):
                prev_fails = 0
            attempt = prev_fails + 1
            job_name = make_job_name(wr.path.name, ckpt, attempt=attempt)
            while job_name in active_names:
                attempt += 1
                job_name = make_job_name(wr.path.name, ckpt, attempt=attempt)

            cmd = self.build_submit_cmd(wr, ckpt, job_name)
            if dry_run:
                submitted.append((wr.path.name, ckpt, cmd))
                active_count += 1
                active_names.add(job_name)
                continue

            proc = subprocess.run(cmd, cwd=str(REPO), env=_ns_env(), capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip()
                log(f"!!! failed to submit {wr.path.name}/{ckpt} ({job_name}): {err}")
                wr.cooldown_until[ckpt] = time.monotonic() + RETRY_COOLDOWN_S
                wr.state = f"submit error for {ckpt}: {err[:120]}"
                continue

            out_text = (proc.stdout + proc.stderr).strip()
            m = re.search(r"#(\d+)|\bid[=:\s]+(\d+)", out_text, re.IGNORECASE)
            job_id = int(m.group(1) or m.group(2)) if m else None
            key = _disp_key(wr.path, ckpt)
            self.dispatched[key] = {
                "run": str(wr.path.resolve()),
                "ckpt": ckpt,
                "job_name": job_name,
                "job_id": job_id,
                "ngpus": wr.ngpus,
                "submitted_at": time.time(),
            }
            save_dispatched(self.st, self.dispatched)
            wr.pending_since.pop(ckpt, None)
            wr.state = f"submitted {ckpt} as ns job {job_name}"
            active_count += 1
            active_names.add(job_name)
            submitted.append((wr.path.name, ckpt, cmd))
            log(
                f"submitted {wr.path.name}/{ckpt} -> ns job {job_name}"
                + (f" (#{job_id})" if job_id is not None else "")
                + f" ({wr.ngpus} GPUs, {wr.dp}xTP={wr.tp})"
            )

        if not dry_run:
            waiting = [(t, wr, n) for t, wr, n in candidates if not wr.state.startswith("submitted")]
            if waiting and now_wall - self.last_report >= REPORT_EVERY_S:
                self.last_report = now_wall
                log(
                    "waiting to submit: "
                    + ", ".join(f"{wr.path.name}/{n} ({_fmt_dur(now_wall - t)})" for t, wr, n in waiting)
                    + f"  | active ns eval jobs: {active_count}/{self.a.max_concurrent}"
                )
            self.write_status(active_eval_jobs)
        return submitted

    def write_status(self, active_eval_jobs: list[dict]) -> None:
        now = time.time()
        active_by_run: dict[Path, list[dict]] = {}
        for j in active_eval_jobs:
            ident = _eval_job_identity(j)
            if ident is not None:
                active_by_run.setdefault(Path(ident[0]), []).append(
                    {
                        "id": j.get("id"),
                        "name": j.get("name"),
                        "ckpt": ident[1],
                        "state": j.get("state"),
                        "ngpus": j.get("ngpus"),
                        "created_at": j.get("created_at"),
                        "started_at": j.get("started_at"),
                    }
                )

        runs_out = []
        for wr in self.runs.values():
            r = wr.run
            pts = eval_service.eval_points(r)
            done = eval_service._done_set(r)
            durs = eval_service.past_durations(r)
            failed = {}
            for p in pts:
                with contextlib.suppress(FileNotFoundError):
                    failed[p] = (r.out / "failed" / p).read_text().strip()
            ent = {
                "run": str(r.path),
                "name": r.path.name,
                "state": wr.state,
                "ngpus": wr.ngpus,
                "tp": wr.tp,
                "dp": wr.dp,
                "done": sum(p in done for p in pts),
                "points": len(pts),
                "failed": failed,
                "skipped_checkpoints": sorted(eval_service.skipped_checkpoints(r)),
                "avg_eval_s": sum(durs) / len(durs) if durs else None,
                "active_jobs": active_by_run.get(wr.path, []),
                "last": {
                    k: v
                    for k, v in eval_service.last_metrics(r).items()
                    if k
                    in (
                        "checkpoint",
                        "step",
                        "eval/reward_mean",
                        "eval/resolved_rate",
                        "eval/mean_pass_at_1",
                        "eval/pass_at_1_std",
                        "eval/pass_any_rate",
                        "time/eval",
                    )
                },
            }
            runs_out.append(ent)

        st = {
            "pid": os.getpid(),
            "updated": now,
            "uptime_s": now - self.t_start,
            "poll": self.a.poll,
            "max_concurrent": self.a.max_concurrent,
            "active_eval_count": len(active_eval_jobs),
            "last_ns_error": self.last_ns_error,
            "runs": runs_out,
            "waiting_dirs": {str(p): why for p, why in self.waiting_dirs.items()},
        }
        with contextlib.suppress(OSError):
            _atomic_write(self.st / "status.json", json.dumps(st, indent=1, ensure_ascii=False))

    def serve(self) -> None:
        stop_flag = False

        def _handle_sig(*_):
            nonlocal stop_flag
            stop_flag = True

        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)
        log(
            f"zero-GPU ns eval watcher up: pid={os.getpid()}  poll={self.a.poll}s  "
            f"max_concurrent={self.a.max_concurrent}  queue={self.st / 'queue'}"
        )
        while not stop_flag:
            try:
                self.tick(dry_run=False)
            except OSError as exc:
                if not storage_error(exc):
                    raise
                log(f"WARNING: storage unavailable; retrying next poll: {exc}")
            except Exception as exc:  # noqa: BLE001
                log(f"WARNING: watcher tick error (will retry): {exc}")
            for _ in range(max(1, int(self.a.poll * 5))):
                if stop_flag:
                    break
                time.sleep(0.2)
        log("watcher stopped (any already-submitted ns jobs continue running independently)")


# ── Daemon start / stop / status ─────────────────────────────────────────────


def daemon_pid(st: Path | None = None) -> int | None:
    st = st or state_dir()
    lk = st / "daemon.lock"
    if not lk.exists():
        return None
    with open(lk) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                return int(json.loads((st / "daemon.json").read_text())["pid"])
            except Exception:  # noqa: BLE001
                return -1
        fcntl.flock(f, fcntl.LOCK_UN)
    return None


def _daemon_opts(a: argparse.Namespace) -> list[str]:
    opts = [
        "--poll",
        str(a.poll),
        "--util",
        str(a.util),
        "--retries",
        str(a.retries),
        "--max-concurrent",
        str(a.max_concurrent),
        "--max-per-run",
        str(a.max_per_run),
        "--ns-retries",
        str(a.ns_retries),
        "--stall-timeout",
        str(a.stall_timeout),
    ]
    if a.ngpus is not None:
        opts += ["--ngpus", str(a.ngpus)]
    if a.sampler_tp is not None:
        opts += ["--sampler-tp", str(a.sampler_tp)]
    if a.sampler_dp is not None:
        opts += ["--sampler-dp", str(a.sampler_dp)]
    if a.priority is not None:
        opts += ["--priority", str(a.priority)]
    if a.max_time is not None:
        opts += ["--max-time", str(a.max_time)]
    if a.exclude:
        opts += ["--exclude", a.exclude]
    if a.log_dir:
        opts += ["--log-dir", a.log_dir]
    return opts


def start_daemon(a: argparse.Namespace) -> None:
    st = state_dir()
    pid = daemon_pid(st)
    if pid is not None:
        print(f"watcher already running (pid {pid}, 0 GPUs); log: {st / 'daemon.log'} (`restart` to apply new options)")
        return
    st.mkdir(parents=True, exist_ok=True)
    with open(st / "daemon.log", "ab", buffering=0) as logf:
        p = subprocess.Popen(
            [sys.executable, "-u", "-m", "arl.experiments.eval_ns_watch", "_serve", *_daemon_opts(a)],
            cwd=str(REPO),
            stdout=logf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env={
                **os.environ,
                "ARL_EVAL_WATCH_DIR": str(st),
                "PYTHONPATH": ":".join(filter(None, (str(REPO), os.environ.get("PYTHONPATH", "")))),
            },
        )
    for _ in range(40):
        time.sleep(0.15)
        if daemon_pid(st) is not None:
            print(f"zero-GPU watcher started (pid {p.pid}); log: {st / 'daemon.log'}")
            return
        if p.poll() is not None:
            break
    print(f"!!! watcher failed to start; see {st / 'daemon.log'}:")
    if (st / "daemon.log").is_file():
        print("".join((st / "daemon.log").read_text().splitlines(keepends=True)[-15:]))
    sys.exit(1)


def stop_daemon() -> bool:
    st = state_dir()
    pid = daemon_pid(st)
    if pid is None:
        print("watcher is not running")
        return False
    if pid <= 0:
        raise SystemExit("watcher lock held by unknown PID; check daemon.json")
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        if daemon_pid(st) is None:
            print(f"watcher stopped (pid {pid}); queue kept: {st / 'queue'}")
            return True
        time.sleep(0.15)
    print(f"!!! watcher pid {pid} still alive")
    return False


def serve_foreground(a: argparse.Namespace) -> None:
    st = state_dir()
    st.mkdir(parents=True, exist_ok=True)
    lk = open(st / "daemon.lock", "w")
    try:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another eval_ns_watch daemon is already running (use `status` or `stop`)")
    _atomic_write(
        st / "daemon.json",
        json.dumps({"pid": os.getpid(), "argv": sys.argv[2:], "start": time.strftime("%F %T")}),
    )
    Watcher(a, st).serve()


def print_status() -> None:
    st = state_dir()
    pid = daemon_pid(st)
    try:
        snap = json.loads((st / "status.json").read_text())
    except (FileNotFoundError, ValueError):
        snap = None
    q = read_queue(st)
    if pid is None:
        print("watcher: NOT running (0 GPUs)" + ("  (start: ./script/eval_async_ns.sh start)" if q else ""))
    else:
        age = time.time() - snap["updated"] if snap else None
        extra = f", active ns eval jobs: {snap['active_eval_count']}/{snap['max_concurrent']}" if snap else ""
        print(
            f"watcher: running (pid {pid}, 0 GPUs locally), up {_fmt_dur(snap and snap['uptime_s'])}, "
            f"snapshot {_fmt_dur(age)} old{extra}"
        )
    if not q:
        print("queue: empty  (watch: ./script/eval_async_ns.sh <RUN>)")
        return
    print("queue: " + "  ".join(q))
    if snap is None:
        return
    if pid is None:
        print("(last snapshot before watcher stopped:)")
    if snap.get("last_ns_error"):
        print(f"ns warning: {snap['last_ns_error']}")

    for r in snap.get("runs", []):
        last = r.get("last") or {}
        res = ""
        if last:
            res = f"  last {last.get('checkpoint')}"
            for label, key in (
                ("resolved", "eval/resolved_rate"),
                ("Mean Pass@1", "eval/mean_pass_at_1"),
                ("Pass@1 Std", "eval/pass_at_1_std"),
                ("pass_any", "eval/pass_any_rate"),
            ):
                val = last.get(key)
                res += f" {label} {val:.3f}" if val is not None else f" {label} n/a"
        print(
            f"\n  {r['name']}   {r['done']}/{r['points']} evaluated "
            f"(on-demand {r['ngpus']}g: {r['dp']}xTP={r['tp']}), avg {_fmt_dur(r['avg_eval_s'])}/ckpt{res}"
        )
        if r.get("skipped_checkpoints"):
            print("    skipped checkpoints: " + ", ".join(r["skipped_checkpoints"]))
        active = r.get("active_jobs") or []
        if active:
            for j in active:
                t0 = j.get("started_at") or j.get("created_at")
                el = time.time() - t0 if t0 else None
                prog = ""
                try:
                    pr = json.loads((Path(r["run"]) / "async_eval" / "progress" / f"{j['ckpt']}.json").read_text())
                    td, tt = pr.get("trajectories_done"), pr.get("trajectories_total")
                    if td is not None and tt:
                        prog = f", {td}/{tt} trajectories ({min(td / tt, 1.0):.0%})"
                        if pr.get("reward_mean") is not None:
                            prog += f", mean reward {pr['reward_mean']:.4f}"
                except (OSError, ValueError):
                    pass
                print(
                    f"    ▶ {j['ckpt']} -> ns job #{j.get('id')} {j.get('name')} "
                    f"[{j.get('state')}, {j.get('ngpus')}g, {_fmt_dur(el)}{prog}]"
                )
        else:
            print(f"    {r['state']}")
        if r.get("failed"):
            print("    failed attempts: " + ", ".join(f"{k}×{v}" for k, v in r["failed"].items()))

    for p, why in (snap.get("waiting_dirs") or {}).items():
        print(f"\n  {Path(p).name}   {why}")


def _resolve_for_eval_service(raw: str) -> str:
    p = Path(_resolve_input(raw))
    return str(p) if p.is_dir() else raw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "cmd",
        choices=["watch", "add", "rm", "skip", "unskip", "redo", "status", "log", "start", "stop", "restart", "_serve"],
    )
    ap.add_argument("items", nargs="*")
    ap.add_argument("--fg", action="store_true", help="Run watcher in foreground instead of backgrounding")
    ap.add_argument("--dry-run", action="store_true", help="Preview one poll/dispatch cycle without submitting")
    ap.add_argument("--no-start", action="store_true", help="Add to queue without starting background watcher")
    ap.add_argument("--ngpus", type=int, default=None, help="Override GPUs per eval ns job (default: spec.sampler_tp)")
    ap.add_argument("--sampler-tp", type=int, default=None)
    ap.add_argument("--sampler-dp", type=int, default=None)
    ap.add_argument("--util", type=float, default=eval_defaults.GPU_MEMORY_UTILIZATION)
    ap.add_argument("--poll", type=int, default=20)
    ap.add_argument("--retries", type=int, default=2, help="Max eval attempts per checkpoint (default: 2)")
    ap.add_argument("--max-concurrent", type=int, default=2, help="Max concurrent ns eval jobs across all runs (default: 2)")
    ap.add_argument("--max-per-run", type=int, default=1, help="Max concurrent ns eval jobs per run (default: 1)")
    ap.add_argument("--priority", type=int, default=None)
    ap.add_argument("--max-time", type=int, default=None)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--ns-retries", type=int, default=0)
    ap.add_argument("--stall-timeout", type=int, default=0)
    a = ap.parse_intermixed_args()

    if a.sampler_dp is not None and a.sampler_tp is not None:
        ap.error("specify either --sampler-tp or --sampler-dp, not both")
    if a.ngpus is not None and a.ngpus < 1:
        raise SystemExit("--ngpus must be positive")
    if a.max_concurrent < 1 or a.max_per_run < 1:
        raise SystemExit("--max-concurrent and --max-per-run must be >= 1")

    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    if a.cmd == "_serve":
        serve_foreground(a)
        return

    if a.cmd in ("watch", "add"):
        if a.dry_run:
            # Preview without mutating the persistent queue or starting a daemon.
            st = state_dir()
            w = Watcher(a, st)
            if a.items:
                # Temporarily evaluate the given items directly.
                lines = [_resolve_input(it) for it in a.items]
                existing, pending = expand_queue(lines)
                for p in pending:
                    print(f"[dry-run] {p.name}: waiting for run directory ({p})")
                for p in existing:
                    wr = load_watched_run(
                        p,
                        ngpus_override=a.ngpus,
                        sampler_tp=a.sampler_tp,
                        sampler_dp=a.sampler_dp,
                    )
                    if isinstance(wr, str):
                        print(f"[dry-run] {p.name}: {wr}")
                    else:
                        w.runs[p] = wr
                # Bypass sync_queue overwrite during dry-run with explicit items.
                w.sync_queue = lambda *, dry_run=False: None  # type: ignore[method-assign]
            submitted = w.tick(dry_run=True)
            if submitted:
                for rname, ckpt, cmd in submitted:
                    print(f"[dry-run] WOULD SUBMIT {rname}/{ckpt}:")
                    print("  " + " ".join(cmd))
            else:
                for wr in w.runs.values():
                    print(f"[dry-run] {wr.path.name}: {wr.state}")
                for p, why in w.waiting_dirs.items():
                    print(f"[dry-run] {p.name}: {why}")
            return

        if a.items:
            print("\n".join(queue_add(a.items)))
        elif not read_queue():
            raise SystemExit(f"{a.cmd}: give at least one run directory, run name, or quoted glob")

        if a.fg:
            serve_foreground(a)
        elif not a.no_start:
            start_daemon(a)
        return

    if a.cmd == "rm":
        if not a.items:
            raise SystemExit("rm: give at least one run (directory, name, or queued glob)")
        print("\n".join(queue_rm(a.items)))
        return

    if a.cmd in ("skip", "unskip"):
        if len(a.items) < 2:
            raise SystemExit(f"{a.cmd}: RUN CHECKPOINT [CHECKPOINT ...]")
        items = [_resolve_for_eval_service(a.items[0]), *a.items[1:]]
        print("\n".join(eval_service.set_checkpoint_skip(items, skip=a.cmd == "skip")))
        return

    if a.cmd == "redo":
        if len(a.items) < 2:
            raise SystemExit("redo: RUN base|CHECKPOINT|final|all")
        resolved = _resolve_for_eval_service(a.items[0])
        out = eval_service.redo([resolved, *a.items[1:]])
        run_path = eval_service.resolve_run(resolved)
        run_obj = eval_service.load_run(run_path, 1, 1)
        if not isinstance(run_obj, str):
            pts = eval_service.eval_points(run_obj)
            names = pts if a.items[1:] == ["all"] else [n.zfill(6) if n.isdigit() else n for n in a.items[1:]]
            clear_dispatched_for(run_path, names)
        print("\n".join(out))
        return

    if a.cmd == "status":
        print_status()
        return

    if a.cmd == "log":
        log_file = state_dir() / "daemon.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.touch(exist_ok=True)
        os.execvp("tail", ["tail", "-n", "40", "-F", str(log_file)])

    if a.cmd == "start":
        if a.fg:
            serve_foreground(a)
        else:
            start_daemon(a)
        return

    if a.cmd == "stop":
        stop_daemon()
        return

    if a.cmd == "restart":
        stop_daemon()
        if a.fg:
            serve_foreground(a)
        else:
            start_daemon(a)
        return


if __name__ == "__main__":
    main()
