#!/usr/bin/env python3
"""Repack an unfused/oversized HF MoE safetensors checkpoint into fused 3D MoE
weights + small (~4GB) shards matching the base checkpoint layout.

Why: transformers 5.x defaults to ``save_original_format=True`` and
``max_shard_size="50GB"``, which saves Qwen4Exp/Qwen3.5 MoE checkpoints with
74k+ individual per-expert keys across ~47 GiB shards. Reloading such a
checkpoint triggers:
  1. Huge vLLM host RAM peaks under STORAGE eager-load (8 TP workers x 47 GiB).
  2. Host OOM under DeepSpeed ZeRO-3 ``from_pretrained`` because every rank
     independently re-stacks 73k per-expert tensors into ~240 GiB of private
     anonymous RAM.

This script fuses ``mlp.experts.{0..E-1}.{gate,up,down}_proj.weight`` back into
``mlp.experts.gate_up_proj`` and ``mlp.experts.down_proj`` (bit-exact) and
splits weights into <= ``--max-shard-gb`` GB shards while preserving symlinks
(e.g. ``ple_frozen_*.safetensors``) and all config/tokenizer files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_EXPERT_RE = re.compile(r"^(.+\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")

_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_DTYPE_TORCH = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


@dataclass
class OutputTensorSpec:
    name: str
    kind: str  # "copy" | "gate_up" | "down"
    nbytes: int
    dtype: str
    shape: tuple[int, ...]
    # For "copy": (src_file, src_key)
    # For "gate_up": list of (expert_id, gate_file, gate_key, up_file, up_key)
    # For "down": list of (expert_id, down_file, down_key)
    sources: object


def _natural_sort_key(s: str):
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", s)]


def _numel(shape: list[int] | tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _plan_repack(src_dir: Path, max_shard_bytes: int):
    idx_path = src_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path}")
    idx = json.loads(idx_path.read_text())
    wm: dict[str, str] = idx["weight_map"]

    ple_wm: dict[str, str] = {}
    other_wm: dict[str, str] = {}
    exp_groups: dict[str, dict[int, dict[str, tuple[str, str]]]] = {}

    for key, fname in wm.items():
        if fname.startswith("ple_frozen_"):
            ple_wm[key] = fname
            continue
        m = _EXPERT_RE.match(key)
        if m:
            prefix, eid_s, proj = m.group(1), m.group(2), m.group(3)
            exp_groups.setdefault(prefix, {}).setdefault(int(eid_s), {})[proj] = (fname, key)
        else:
            other_wm[key] = fname

    # Read headers only (no tensor data) to compute exact sizes.
    needed_files = sorted(set(wm.values()) - set(ple_wm.values()))
    slice_meta: dict[tuple[str, str], tuple[tuple[int, ...], str]] = {}
    for fname in needed_files:
        with safe_open(str(src_dir / fname), framework="pt") as sf:
            for k in sf.keys():
                sl = sf.get_slice(k)
                slice_meta[(fname, k)] = (tuple(sl.get_shape()), sl.get_dtype())

    specs: list[OutputTensorSpec] = []

    for key in sorted(other_wm.keys(), key=_natural_sort_key):
        fname = other_wm[key]
        shape, dtype = slice_meta[(fname, key)]
        nbytes = _numel(shape) * _DTYPE_BYTES[dtype]
        specs.append(OutputTensorSpec(key, "copy", nbytes, dtype, shape, (fname, key)))

    for prefix in sorted(exp_groups.keys(), key=_natural_sort_key):
        experts = exp_groups[prefix]
        num_experts = len(experts)
        expected_ids = list(range(num_experts))
        if sorted(experts.keys()) != expected_ids:
            raise ValueError(f"{prefix}: non-contiguous expert ids (count={num_experts})")

        g0_f, g0_k = experts[0]["gate_proj"]
        u0_f, u0_k = experts[0]["up_proj"]
        d0_f, d0_k = experts[0]["down_proj"]
        g_shape, g_dtype = slice_meta[(g0_f, g0_k)]
        u_shape, u_dtype = slice_meta[(u0_f, u0_k)]
        d_shape, d_dtype = slice_meta[(d0_f, d0_k)]
        if g_shape != u_shape or g_dtype != u_dtype:
            raise ValueError(f"{prefix}: gate/up mismatch {g_shape}/{g_dtype} vs {u_shape}/{u_dtype}")

        gu_shape = (num_experts, g_shape[0] + u_shape[0], g_shape[1])
        gu_bytes = _numel(gu_shape) * _DTYPE_BYTES[g_dtype]
        gu_sources = [
            (eid, *experts[eid]["gate_proj"], *experts[eid]["up_proj"])
            for eid in expected_ids
        ]
        specs.append(
            OutputTensorSpec(
                f"{prefix}.gate_up_proj", "gate_up", gu_bytes, g_dtype, gu_shape, gu_sources
            )
        )

        dn_shape = (num_experts, d_shape[0], d_shape[1])
        dn_bytes = _numel(dn_shape) * _DTYPE_BYTES[d_dtype]
        dn_sources = [(eid, *experts[eid]["down_proj"]) for eid in expected_ids]
        specs.append(
            OutputTensorSpec(
                f"{prefix}.down_proj", "down", dn_bytes, d_dtype, dn_shape, dn_sources
            )
        )

    # Sort specs deterministically by natural key order so related layer weights stay grouped.
    specs.sort(key=lambda s: _natural_sort_key(s.name))

    # Bin-pack into shards <= max_shard_bytes.
    shards: list[list[OutputTensorSpec]] = []
    cur: list[OutputTensorSpec] = []
    cur_bytes = 0
    for sp in specs:
        if cur and cur_bytes + sp.nbytes > max_shard_bytes:
            shards.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(sp)
        cur_bytes += sp.nbytes
    if cur:
        shards.append(cur)

    return shards, ple_wm, idx.get("metadata", {})


def _write_one_shard(
    shard_idx: int,
    total_shards: int,
    specs: list[OutputTensorSpec],
    src_dir: Path,
    dst_dir: Path,
) -> tuple[str, list[str], int]:
    shard_name = f"model-{shard_idx:05d}-of-{total_shards:05d}.safetensors"
    handles: dict[str, object] = {}

    def get_tensor(fname: str, key: str) -> torch.Tensor:
        sf = handles.get(fname)
        if sf is None:
            sf = safe_open(str(src_dir / fname), framework="pt")
            handles[fname] = sf
        return sf.get_tensor(key)

    out_tensors: dict[str, torch.Tensor] = {}
    total_bytes = 0
    try:
        for sp in specs:
            if sp.kind == "copy":
                fname, key = sp.sources
                out_tensors[sp.name] = get_tensor(fname, key).contiguous()
            elif sp.kind == "gate_up":
                buf = torch.empty(sp.shape, dtype=_DTYPE_TORCH[sp.dtype])
                half = sp.shape[1] // 2
                for eid, gf, gk, uf, uk in sp.sources:
                    buf[eid, :half].copy_(get_tensor(gf, gk))
                    buf[eid, half:].copy_(get_tensor(uf, uk))
                out_tensors[sp.name] = buf
            elif sp.kind == "down":
                buf = torch.empty(sp.shape, dtype=_DTYPE_TORCH[sp.dtype])
                for eid, df, dk in sp.sources:
                    buf[eid].copy_(get_tensor(df, dk))
                out_tensors[sp.name] = buf
            else:
                raise ValueError(f"Unknown spec kind: {sp.kind}")
            total_bytes += sp.nbytes
    finally:
        handles.clear()

    save_file(out_tensors, str(dst_dir / shard_name), metadata={"format": "pt"})
    del out_tensors
    return shard_name, [sp.name for sp in specs], total_bytes


def _verify_repack(src_dir: Path, dst_dir: Path) -> None:
    src_idx = json.loads((src_dir / "model.safetensors.index.json").read_text())
    dst_idx = json.loads((dst_dir / "model.safetensors.index.json").read_text())
    src_wm = src_idx["weight_map"]
    dst_wm = dst_idx["weight_map"]

    # 1) Every referenced file exists in dst_dir.
    dst_files = sorted(set(dst_wm.values()))
    for fname in dst_files:
        p = dst_dir / fname
        if not p.exists():
            raise RuntimeError(f"Verification failed: missing file {p}")

    # 2) Bit-exact spot checks on first, middle, and last MoE layers + embed/lm_head.
    gu_keys = sorted(
        [k for k in dst_wm if k.endswith(".mlp.experts.gate_up_proj")],
        key=_natural_sort_key,
    )
    sample_layers = sorted(set([0, len(gu_keys) // 2, len(gu_keys) - 1])) if gu_keys else []
    for li in sample_layers:
        gu_key = gu_keys[li]
        prefix = gu_key[: -len(".gate_up_proj")]
        dn_key = f"{prefix}.down_proj"
        with safe_open(str(dst_dir / dst_wm[gu_key]), framework="pt") as sf:
            gu = sf.get_tensor(gu_key)
        with safe_open(str(dst_dir / dst_wm[dn_key]), framework="pt") as sf:
            dn = sf.get_tensor(dn_key)
        half = gu.shape[1] // 2
        for eid in (0, gu.shape[0] // 2, gu.shape[0] - 1):
            gk = f"{prefix}.{eid}.gate_proj.weight"
            uk = f"{prefix}.{eid}.up_proj.weight"
            dk = f"{prefix}.{eid}.down_proj.weight"
            with safe_open(str(src_dir / src_wm[gk]), framework="pt") as sf:
                assert torch.equal(gu[eid, :half], sf.get_tensor(gk)), f"Mismatch on {gk}"
            with safe_open(str(src_dir / src_wm[uk]), framework="pt") as sf:
                assert torch.equal(gu[eid, half:], sf.get_tensor(uk)), f"Mismatch on {uk}"
            with safe_open(str(src_dir / src_wm[dk]), framework="pt") as sf:
                assert torch.equal(dn[eid], sf.get_tensor(dk)), f"Mismatch on {dk}"

    for k in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
        if k in dst_wm and k in src_wm:
            with safe_open(str(src_dir / src_wm[k]), framework="pt") as sf1:
                t1 = sf1.get_tensor(k)
            with safe_open(str(dst_dir / dst_wm[k]), framework="pt") as sf2:
                t2 = sf2.get_tensor(k)
            assert torch.equal(t1, t2), f"Mismatch on {k}"


def repack(
    src_dir: Path,
    out_dir: Path | None,
    *,
    in_place: bool,
    max_shard_gb: float,
    workers: int,
    keep_backup: bool,
) -> None:
    src_dir = src_dir.resolve()
    if in_place and out_dir is not None:
        raise ValueError("Cannot specify both --in-place and --out-dir")
    if not in_place and out_dir is None:
        raise ValueError("Specify either --in-place or --out-dir")

    max_shard_bytes = int(max_shard_gb * 1_000_000_000)
    t0 = time.time()
    shards, ple_wm, orig_meta = _plan_repack(src_dir, max_shard_bytes)
    total_shards = len(shards)
    total_tensors = sum(len(s) for s in shards)
    max_planned = max(sum(sp.nbytes for sp in s) for s in shards) if shards else 0
    print(
        f"[repack] {src_dir}: {total_tensors} fused/regular tensors + {len(ple_wm)} PLE keys "
        f"-> {total_shards} shards (max {max_planned / 1024**3:.2f} GiB), workers={workers}",
        flush=True,
    )

    if total_shards == 0:
        raise RuntimeError("No non-PLE tensors found to repack")

    staging_dir = (
        src_dir.parent / f"{src_dir.name}.repack_tmp" if in_place else out_dir.resolve()
    )
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Copy metadata files & recreate ple_frozen_* symlinks.
    for entry in sorted(src_dir.iterdir()):
        name = entry.name
        if name == "model.safetensors.index.json":
            continue
        if name.endswith(".safetensors") and not name.startswith("ple_frozen_"):
            continue
        dst_entry = staging_dir / name
        if entry.is_symlink():
            os.symlink(os.readlink(entry), dst_entry)
        elif entry.is_file():
            shutil.copy2(entry, dst_entry)
        elif entry.is_dir():
            shutil.copytree(entry, dst_entry, symlinks=True)

    weight_map: dict[str, str] = dict(ple_wm)
    written_bytes = 0
    done_count = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [
            pool.submit(_write_one_shard, i + 1, total_shards, specs, src_dir, staging_dir)
            for i, specs in enumerate(shards)
        ]
        for fut in concurrent.futures.as_completed(futs):
            shard_name, names, nbytes = fut.result()
            for k in names:
                weight_map[k] = shard_name
            written_bytes += nbytes
            done_count += 1
            if done_count % 10 == 0 or done_count == total_shards:
                print(
                    f"[repack] progress: {done_count}/{total_shards} shards "
                    f"({written_bytes / 1024**3:.1f} GiB, {time.time() - t0:.1f}s)",
                    flush=True,
                )

    new_meta = dict(orig_meta)
    new_meta["total_size"] = written_bytes
    new_idx = {"metadata": new_meta, "weight_map": dict(sorted(weight_map.items()))}
    (staging_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_idx, indent=2, sort_keys=True)
    )

    print("[repack] running bit-exact verification...", flush=True)
    _verify_repack(src_dir, staging_dir)
    print(f"[repack] verification PASSED ({time.time() - t0:.1f}s total)", flush=True)

    if in_place:
        backup_dir = src_dir.parent / f"{src_dir.name}.unfused_bak"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        os.rename(src_dir, backup_dir)
        try:
            os.rename(staging_dir, src_dir)
        except Exception:
            os.rename(backup_dir, src_dir)
            raise
        if not keep_backup:
            shutil.rmtree(backup_dir)
            print(f"[repack] replaced {src_dir} in-place (removed backup)", flush=True)
        else:
            print(f"[repack] replaced {src_dir} in-place (backup at {backup_dir})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src_dir", type=Path, help="Source HF policy checkpoint directory")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--in-place", action="store_true", help="Atomically replace src_dir")
    parser.add_argument("--max-shard-gb", type=float, default=4.0, help="Max shard size in GB (default: 4.0)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel shard writers (default: 4)")
    parser.add_argument("--keep-backup", action="store_true", help="Keep <src_dir>.unfused_bak when --in-place")
    args = parser.parse_args()
    repack(
        args.src_dir,
        args.out_dir,
        in_place=args.in_place,
        max_shard_gb=args.max_shard_gb,
        workers=args.workers,
        keep_backup=args.keep_backup,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
