"""Zero-overhead import hook to apply ARL's QSA prefill fast-path in spawned vLLM 0.35 workers."""

import importlib.util
import os
import sys

_PATCH_PATH = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qwen4_qsa_prefill.py")
)


class _QSAPrefillPatchFinder:
    _active = False

    def find_spec(self, fullname, path, target=None):
        if fullname != "vllm.models.qwen4_exp.nvidia.qsa" or self._active:
            return None
        if os.environ.get("KERNEL_RL_QSA_PREFILL_OPT", "1").strip().lower() in (
            "0",
            "false",
            "no",
        ):
            return None
        self._active = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._active = False
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def _patched_exec(module):
            orig_exec(module)
            try:
                pspec = importlib.util.spec_from_file_location(
                    "_arl_qwen4_qsa_prefill", _PATCH_PATH
                )
                if pspec is None or pspec.loader is None:
                    return
                pmod = importlib.util.module_from_spec(pspec)
                pspec.loader.exec_module(pmod)
                pmod.apply_qsa_prefill_patch(module)
            except Exception as exc:
                sys.stderr.write(f"[qwen4_qsa_prefill] patch hook failed: {exc}\n")

        spec.loader.exec_module = _patched_exec
        return spec


sys.meta_path.insert(0, _QSAPrefillPatchFinder())
