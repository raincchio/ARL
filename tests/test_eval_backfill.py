import json
from pathlib import Path
import pytest

from arl.experiments.eval_backfill import (
    inspect_missing,
    merge_backfill_outcomes,
    plan_backfill_buckets,
    scan_runs,
)


def _make_fake_run(tmp_path: Path, *, eval_ids: list[str], samples: int = 3, rows: list[dict], ckpt: str = "000020"):
    run = tmp_path / "demo_run"
    ae = run / "async_eval"
    attempt = ae / "results" / ckpt / "attempt_abc"
    attempt.mkdir(parents=True)

    # Fake checkpoint policy so read_checkpoint succeeds.
    policy_dir = run / "train" / "checkpoints" / ckpt / "policy"
    policy_dir.mkdir(parents=True)
    (policy_dir / "config.json").write_text("{}", encoding="utf-8")
    (run / "train" / "checkpoints.jsonl").write_text(
        json.dumps({"name": ckpt, "batch": 20, "sampler_path": str(policy_dir)}) + "\n",
        encoding="utf-8",
    )

    (run / "tasks.json").write_text(
        json.dumps({"instance_ids": eval_ids, "evaluation_instance_ids": eval_ids}),
        encoding="utf-8",
    )
    (run / "tasks.private.jsonl").write_text("", encoding="utf-8")

    spec = {
        "schema": "arl.swe10.async_eval.v1",
        "baseline_requested": False,
        "eval_every": 5,
        "expected_batches": 50,
        "keep_best_checkpoints": 0,
        "sampler_tp": 4,
        "wandb_project": None,
        "wandb_name": "demo_run",
        "launch_args": {"model": "/models/Qwen4-35B-A3B", "harness": "mini_swe_agent", "eval_samples": samples},
        "tasks_sha256": "deadbeef",
        "evaluation_tasks_file": "tasks.private.jsonl",
        "evaluation_tasks_sha256": "deadbeef",
        "baseline": {
            "version": 1,
            "models": {"policy": {"backend": "local", "name": "/models/Qwen4-35B-A3B"}},
            "evaluate": {"env": "coding.swe", "harness": "mini_swe_agent", "model": "policy", "split": "train", "output_dir": "", "options": {"format_reward_weight": 0.05}},
        },
        "evaluation": {
            "version": 1,
            "models": {"policy": {"backend": "local", "name": str(policy_dir)}},
            "evaluate": {"env": "coding.swe", "harness": "mini_swe_agent", "model": "policy", "split": "train", "output_dir": "", "options": {"format_reward_weight": 0.05}},
        },
    }
    (ae / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (attempt / "manifest.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    (attempt / "summary.json").write_text(
        json.dumps({"identity": {"env": "coding.swe"}, "phase": "evaluate", "split": "train", "datums": 0}),
        encoding="utf-8",
    )
    (attempt / "outcomes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows),
        encoding="utf-8",
    )
    (ae / "done").mkdir(exist_ok=True)
    done_row = {
        "checkpoint": ckpt,
        "batch": 20,
        "step": 19,
        "eval/trajectories_scored": sum(1 for r in rows if not r.get("dropped")),
        "eval/trajectories_dropped": sum(1 for r in rows if r.get("dropped")),
        "time/eval": 1000.0,
        "evaluation_dir": str(attempt),
        "weights": str(policy_dir),
    }
    (ae / "done" / ckpt).write_text(json.dumps(done_row), encoding="utf-8")
    (ae / "metrics.jsonl").write_text(json.dumps(done_row) + "\n", encoding="utf-8")
    return run, attempt


def _scored(task: str, tid: int, reward: float, shaped: float | None = None) -> dict:
    return {
        "task": task,
        "batch": 0,
        "tid": tid,
        "reward": reward,
        "shaped_reward": reward if shaped is None else shaped,
        "format_reward": 0.05,
        "think_cost": 0.0,
        "dropped": "",
        "summary": {"infra_error": False},
    }


def _dropped(task: str, tid: int, err: str = "expired") -> dict:
    return {
        "task": task,
        "batch": 0,
        "tid": tid,
        "reward": 0.0,
        "shaped_reward": 0.0,
        "format_reward": 0.0,
        "think_cost": 0.0,
        "dropped": "infra_error",
        "summary": {"infra_error": True, "error": err},
    }


def test_inspect_and_merge_single_dropped_trajectory(tmp_path: Path):
    eval_ids = ["t0", "t1"]
    rows = [
        _scored("t0", 0, 1.0, 1.05),
        _scored("t0", 1, 0.0, 0.05),
        _scored("t0", 2, 0.0, 0.05),
        _dropped("t1", 3, "workspace expired"),
        _scored("t1", 4, 1.0, 1.05),
        _scored("t1", 5, 0.0, 0.05),
    ]
    run, attempt = _make_fake_run(tmp_path, eval_ids=eval_ids, samples=3, rows=rows)

    info = inspect_missing(run, "20")
    assert info["ckpt"] == "000020"
    assert info["scored_count"] == 5
    assert info["expected_total"] == 6
    assert info["missing_count"] == 1
    assert info["missing_by_task"] == {"t1": [3]}

    # Backfill runs with tid=0 (its own local index), merge must remap to original tid=3.
    new_rows = [_scored("t1", 0, 1.0, 1.05)]
    res = merge_backfill_outcomes(run, "000020", new_rows, backfill_elapsed=120.5)
    assert res["filled"] == 1
    assert res["still_dropped"] == 0
    assert Path(res["backup_dir"]).is_dir()

    merged_rows = [json.loads(l) for l in (attempt / "outcomes.jsonl").read_text().splitlines() if l.strip()]
    assert len(merged_rows) == 6
    t1_tid3 = [r for r in merged_rows if r["task"] == "t1" and r["tid"] == 3]
    assert len(t1_tid3) == 1
    assert t1_tid3[0]["reward"] == 1.0
    assert t1_tid3[0]["backfilled"] is True

    done = json.loads((run / "async_eval" / "done" / "000020").read_text())
    assert done["eval/trajectories_scored"] == 6
    assert done["eval/trajectories_dropped"] == 0
    assert done["eval/infra_errors"] == 0
    assert done["eval/resolved_rate"] == pytest.approx(3 / 6)
    assert done["eval/pass_any_rate"] == pytest.approx(1.0)
    assert done["time/eval"] == pytest.approx(1120.5)

    # Round 0: t0(1), t1(1) -> 1.0; Round 1: t0(0), t1(1) -> 0.5; Round 2: t0(0), t1(0) -> 0.0.
    # pstdev([1.0, 0.5, 0.0]) = sqrt(1/6)
    summary = json.loads((attempt / "summary.json").read_text())
    assert summary["trajectories_scored"] == 6
    assert summary["trajectories_dropped"] == 0
    assert summary["pass_at_1_std"] == pytest.approx((1 / 6) ** 0.5)

    # Subsequent inspect must show 0 missing.
    assert inspect_missing(run, "000020")["missing_count"] == 0


def test_merge_preserves_dropped_slot_on_partial_backfill_failure(tmp_path: Path):
    eval_ids = ["t0", "t1", "t2", "t3", "t4", "t5"]
    rows = []
    for i, tid_name in enumerate(eval_ids):
        for s in range(3):
            if i == 1 and s == 0:
                rows.append(_dropped(tid_name, i * 3 + s))
            else:
                rows.append(_scored(tid_name, i * 3 + s, 0.0))
    run, attempt = _make_fake_run(tmp_path, eval_ids=eval_ids, samples=3, rows=rows)

    # Simulate backfill also hitting infra_error.
    res = merge_backfill_outcomes(run, "000020", [_dropped("t1", 0, "still broken")], backfill_elapsed=10.0)
    assert res["filled"] == 0
    assert res["still_dropped"] == 1
    assert inspect_missing(run, "000020")["missing_by_task"] == {"t1": [3]}


def test_plan_backfill_buckets():
    assert plan_backfill_buckets({"a": [0], "b": [3]}) == [(1, ["a", "b"])]
    # Small mixed counts -> single pass to avoid reloading vLLM.
    assert plan_backfill_buckets({"a": [0, 1], "b": [3]}) == [(2, ["a", "b"])]
    # Large waste (>4 extra) -> split into per-k buckets.
    big = {"a": [0, 1, 2], **{f"t{i}": [i * 3] for i in range(1, 5)}}
    assert plan_backfill_buckets(big) == [(3, ["a"]), (1, ["t1", "t2", "t3", "t4"])]


def test_scan_runs_finds_only_incomplete(tmp_path: Path):
    eval_ids = ["t0", "t1"]
    rows = [
        _scored("t0", 0, 1.0),
        _scored("t0", 1, 0.0),
        _scored("t0", 2, 0.0),
        _dropped("t1", 3),
        _scored("t1", 4, 0.0),
        _scored("t1", 5, 0.0),
    ]
    _make_fake_run(tmp_path, eval_ids=eval_ids, samples=3, rows=rows)
    found = scan_runs(tmp_path)
    assert len(found) == 1
    assert found[0]["run"] == "demo_run"
    assert found[0]["ckpt"] == "000020"
    assert found[0]["missing_count"] == 1
