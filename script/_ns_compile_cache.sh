#!/usr/bin/env bash
# Shared EFS compile-cache prewarm helper for NodeSched (`ns`) worker scripts.
#
# Why:
#   NodeSched mounts fast per-job node-local storage at /mnt/local_tmp, which is
#   wiped when a job finishes. Without a shared seed, every new job recompiles
#   vLLM torch.compile + TorchInductor + Triton kernels from scratch.
#
# How it works (zero multi-node write races):
#   1. On startup (all nodes): if a version-matched seed tarball exists on EFS,
#      extract it sequentially into local /mnt/local_tmp (~1-2s).
#   2. After warmup (rank 0 only): if no seed exists yet (or local cache grew
#      materially, or EFS_COMPILE_CACHE_SAVE=1), atomically pack local caches
#      under flock to a temp file and `mv` into place on EFS.
#
# Env knobs:
#   EFS_COMPILE_CACHE_ENABLE        1 (default) | 0 (disable EFS seed)
#   EFS_COMPILE_CACHE_DIR           Shared EFS dir (default: $ROOT/.cache/ns_compile_seed)
#   EFS_COMPILE_CACHE_TAG           Override version tag (default: auto from py/torch/vllm/triton)
#   EFS_COMPILE_CACHE_SAVE          auto (default) | 1 | force | 0 (read-only)
#   EFS_COMPILE_CACHE_POLL_SEC      Background watcher poll interval (default: 30)
#   EFS_COMPILE_CACHE_WAIT_MAX_SEC  Max seconds to wait for warmup before exiting (default: 2400)

_ns_compile_cache_tag() {
  if [[ -n "${EFS_COMPILE_CACHE_TAG:-}" ]]; then
    printf '%s' "$EFS_COMPILE_CACHE_TAG"
    return 0
  fi
  python3 - <<'PY'
import re, sys

def ver(mod):
    try:
        m = __import__(mod)
        v = getattr(m, "__version__", "unknown")
    except Exception:
        v = "none"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(v))

py = f"{sys.version_info.major}.{sys.version_info.minor}"
print(f"py{py}_torch{ver('torch')}_vllm{ver('vllm')}_triton{ver('triton')}")
PY
}

_ns_compile_cache_dir_bytes() {
  local base="$1"
  { du -sb "$base/arl_triton_cache" "$base/arl_inductor_cache" "$base/arl_vllm_cache" "$base/arl_tilelang_cache" 2>/dev/null || true; } \
    | awk '{s+=$1} END {print s+0}'
}

_ns_compile_cache_save_once() {
  local base="$1"
  local seed_tar="$2"
  local lock_file="${seed_tar%.tar}.lock"
  local save_mode="${EFS_COMPILE_CACHE_SAVE:-auto}"
  local cur_bytes
  cur_bytes="$(_ns_compile_cache_dir_bytes "$base")"
  local min_bytes=$((5 * 1024 * 1024))
  if (( cur_bytes < min_bytes )); then
    return 1
  fi

  local existing_bytes=0
  if [[ -s "$seed_tar" ]]; then
    existing_bytes="$(stat -c%s "$seed_tar" 2>/dev/null || echo 0)"
  fi

  if [[ "$save_mode" != "1" && "$save_mode" != "force" ]]; then
    # In auto mode, only publish if no seed exists yet or local cache grew by >=20% and >=10 MiB.
    if (( existing_bytes > 0 )); then
      local growth=$((cur_bytes - existing_bytes))
      local min_growth=$((10 * 1024 * 1024))
      if (( growth < min_growth || cur_bytes * 100 < existing_bytes * 120 )); then
        return 0
      fi
    fi
  fi

  mkdir -p "$(dirname "$seed_tar")" 2>/dev/null || return 1
  (
    flock -n 9 || exit 0
    local tmp_tar="${seed_tar}.tmp.$(hostname).$$"
    local t0
    t0="$(date +%s)"
    local rc=0
    # tar returns 1 when a file changes while being read (harmless during live jobs).
    tar --ignore-failed-read --warning=no-file-changed -cf "$tmp_tar" \
      -C "$base" arl_triton_cache arl_inductor_cache arl_vllm_cache arl_tilelang_cache 2>/dev/null || rc=$?
    if (( rc == 0 || rc == 1 )) && [[ -s "$tmp_tar" ]]; then
      mv -f "$tmp_tar" "$seed_tar"
      local dt=$(( $(date +%s) - t0 ))
      local sz
      sz="$(du -sh "$seed_tar" 2>/dev/null | awk '{print $1}')"
      echo "[compile-cache] published EFS seed ${seed_tar} (${sz}, ${dt}s)"
    else
      rm -f "$tmp_tar"
      echo "[compile-cache] warning: failed to pack seed tar (rc=${rc}); ignoring"
    fi
  ) 9>"$lock_file"
  return 0
}

_ns_compile_cache_bg_seeder() {
  # Live JIT directories create/rename temp files; never let a transient du/stat rc kill the seeder.
  set +e
  local base="$1"
  local seed_tar="$2"
  local poll_sec="${EFS_COMPILE_CACHE_POLL_SEC:-30}"
  local max_wait="${EFS_COMPILE_CACHE_WAIT_MAX_SEC:-2400}"
  local post_jit_delay="${EFS_COMPILE_CACHE_POST_JIT_SEC:-180}"
  local deadline=$(( $(date +%s) + max_wait ))
  local prev_bytes=0
  local stable_ticks=0
  local min_bytes=$((5 * 1024 * 1024))

  while (( $(date +%s) < deadline )); do
    sleep "$poll_sec"
    local cur_bytes
    cur_bytes="$(_ns_compile_cache_dir_bytes "$base")"
    local has_vllm_cache=0
    if [[ -d "$base/arl_vllm_cache/torch_compile_cache" ]] \
       && [[ -n "$(ls -A "$base/arl_vllm_cache/torch_compile_cache" 2>/dev/null)" ]]; then
      has_vllm_cache=1
    fi
    if (( cur_bytes >= min_bytes )) && (( has_vllm_cache == 1 || cur_bytes >= 20 * 1024 * 1024 )); then
      if (( cur_bytes == prev_bytes )); then
        stable_ticks=$((stable_ticks + 1))
      else
        stable_ticks=0
      fi
      if (( stable_ticks >= 2 )); then
        _ns_compile_cache_save_once "$base" "$seed_tar" || true
        # Capture any first-turn inference Triton JIT kernels compiled shortly after warmup.
        if (( post_jit_delay > 0 )) && (( $(date +%s) + post_jit_delay < deadline )); then
          sleep "$post_jit_delay"
          _ns_compile_cache_save_once "$base" "$seed_tar" || true
        fi
        return 0
      fi
    fi
    prev_bytes="$cur_bytes"
  done
  # Final best-effort snapshot if we timed out waiting for complete stillness.
  _ns_compile_cache_save_once "$base" "$seed_tar" || true
}

ns_compile_cache_init() {
  local root="${1:-${ROOT:-/root/workspace/ARL}}"
  local cache_base="/tmp"
  if [[ -d /mnt/local_tmp && -w /mnt/local_tmp ]]; then
    cache_base="/mnt/local_tmp"
  fi

  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${cache_base}/arl_triton_cache}"
  export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${cache_base}/arl_inductor_cache}"
  export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${cache_base}/arl_vllm_cache}"
  export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-${cache_base}/arl_tilelang_cache}"
  mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TILELANG_CACHE_DIR"

  if [[ "${EFS_COMPILE_CACHE_ENABLE:-1}" == "0" ]]; then
    echo "[compile-cache] EFS prewarm disabled (local only: ${cache_base})"
    return 0
  fi

  local seed_dir="${EFS_COMPILE_CACHE_DIR:-${root}/.cache/ns_compile_seed}"
  local tag
  tag="$(_ns_compile_cache_tag)"
  local seed_tar="${seed_dir}/${tag}.tar"

  if [[ -s "$seed_tar" ]]; then
    local t0
    t0="$(date +%s)"
    local sz
    sz="$(du -sh "$seed_tar" 2>/dev/null | awk '{print $1}')"
    if tar -xf "$seed_tar" -C "$cache_base" 2>/dev/null; then
      local dt=$(( $(date +%s) - t0 ))
      echo "[compile-cache] hydrated ${sz} from ${seed_tar} -> ${cache_base} (${dt}s)"
    else
      echo "[compile-cache] warning: failed to hydrate ${seed_tar}; continuing with fresh local cache"
    fi
  else
    echo "[compile-cache] no EFS seed yet at ${seed_tar} (will auto-seed from rank 0 after warmup)"
  fi

  local save_mode="${EFS_COMPILE_CACHE_SAVE:-auto}"
  if [[ "${NODE_RANK:-0}" == "0" && "$save_mode" != "0" ]]; then
    _ns_compile_cache_bg_seeder "$cache_base" "$seed_tar" &
  fi
}
