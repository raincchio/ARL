"""Tokenizer helpers, vendored from tinker_cookbook.tokenizer_utils.

Backend-agnostic: wraps HuggingFace ``AutoTokenizer`` with a small custom
registry. No Tinker/cloud dependency.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import tempfile
from collections.abc import Callable, Iterator
from functools import cache
from typing import TYPE_CHECKING, Any, TypeAlias

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

    Tokenizer: TypeAlias = PreTrainedTokenizer
else:
    Tokenizer: TypeAlias = Any

_CUSTOM_TOKENIZER_REGISTRY: dict[str, Callable[[], Tokenizer]] = {}


def register_tokenizer(name: str, factory: Callable[[], Tokenizer]) -> None:
    _CUSTOM_TOKENIZER_REGISTRY[name] = factory


def get_registered_tokenizer_names() -> list[str]:
    return list(_CUSTOM_TOKENIZER_REGISTRY.keys())


def is_tokenizer_registered(name: str) -> bool:
    return name in _CUSTOM_TOKENIZER_REGISTRY


def unregister_tokenizer(name: str) -> bool:
    if name in _CUSTOM_TOKENIZER_REGISTRY:
        del _CUSTOM_TOKENIZER_REGISTRY[name]
        return True
    return False


def get_tokenizer(model_name: str) -> Tokenizer:
    """Return a tokenizer, checking the custom registry before HuggingFace."""
    if (tokenizer := _CUSTOM_TOKENIZER_REGISTRY.get(model_name)) is not None:
        return tokenizer()
    return _get_hf_tokenizer(model_name)


@contextlib.contextmanager
def _hf_dynamic_module_lock() -> Iterator[None]:
    """Serialize ``trust_remote_code`` dynamic-module copies across local ranks.

    HuggingFace ``dynamic_module_utils.get_cached_module_file`` copies local
    ``.py`` files into ``HF_MODULES_CACHE`` with non-atomic ``shutil.copyfile``
    and no file lock. When 16 ``torchrun`` ranks start simultaneously on a fresh
    container, one rank can import a partially-written/truncated module file
    while another is copying it, causing ``AttributeError`` on the tokenizer
    class.
    """
    try:
        from transformers.utils.hub import HF_MODULES_CACHE

        lock_dir = str(HF_MODULES_CACHE)
    except Exception:
        lock_dir = tempfile.gettempdir()

    try:
        os.makedirs(lock_dir, exist_ok=True)
        lock_path = os.path.join(lock_dir, ".arl_hf_dynamic_modules.lock")
        lock_fh = open(lock_path, "a+")
    except OSError:
        lock_path = os.path.join(tempfile.gettempdir(), ".arl_hf_dynamic_modules.lock")
        lock_fh = open(lock_path, "a+")

    with lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


@cache
def _get_hf_tokenizer(model_name: str) -> Tokenizer:
    from transformers.models.auto.tokenization_auto import AutoTokenizer

    model_name = model_name.split(":")[0]
    kwargs: dict[str, Any] = {}
    if os.path.isdir(model_name) or os.environ.get("HF_TRUST_REMOTE_CODE", "").lower() in ("1", "true", "yes"):
        kwargs["trust_remote_code"] = True

    if kwargs.get("trust_remote_code"):
        with _hf_dynamic_module_lock():
            return AutoTokenizer.from_pretrained(model_name, **kwargs)
    return AutoTokenizer.from_pretrained(model_name, **kwargs)
