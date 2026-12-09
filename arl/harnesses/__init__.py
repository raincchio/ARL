"""Harness selection is separate from model choice and benchmark scoring."""
from .registry import HarnessPendingError, HarnessSpec, get_harness, list_harnesses, run_harness
from .compatibility import HarnessCompatibilityError, ResolvedPair, resolve_pair
from .meta import (
    MetaHarnessSpec,
    get_meta_harness,
    list_meta_harnesses,
    normalize_meta_harness,
    resolve_meta_harness,
    run_with_meta_harness,
)

__all__ = [
    'HarnessPendingError', 'HarnessSpec', 'get_harness', 'list_harnesses', 'run_harness',
    'HarnessCompatibilityError', 'ResolvedPair', 'resolve_pair',
    'MetaHarnessSpec', 'get_meta_harness', 'list_meta_harnesses',
    'normalize_meta_harness', 'resolve_meta_harness', 'run_with_meta_harness',
]
