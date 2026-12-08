"""baguet-rewind: Git-native lossless differential checkpoints for LLM fine-tuning and LoRA."""

from __future__ import annotations

from .bench import run_benchmark
from .catalog import OFFICIAL_CATALOG, DeltaPackSpec, list_official_deltas, pull_official_delta
from .delta import build_revision_receipt, compress_revision, diff_revisions, restore_revision, verify_revision_receipt
from .errors import (
    BaguetRewindError,
    RewindFormatError,
    RewindIntegrityError,
    RewindNotFoundError,
    RewindSecurityError,
    RewindTierLimitError,
)
from .repo import AsyncRewindSaver, RevisionRecord, RewindRepository, apply_delta_bundle, verify_delta_bundle

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "AsyncRewindSaver",
    "BaguetRewindError",
    "DeltaPackSpec",
    "OFFICIAL_CATALOG",
    "RevisionRecord",
    "RewindFormatError",
    "RewindIntegrityError",
    "RewindNotFoundError",
    "RewindRepository",
    "RewindSecurityError",
    "RewindTierLimitError",
    "apply_delta_bundle",
    "build_revision_receipt",
    "compress_revision",
    "diff_revisions",
    "list_official_deltas",
    "pull_official_delta",
    "restore_revision",
    "run_benchmark",
    "verify_delta_bundle",
    "verify_revision_receipt",
]
