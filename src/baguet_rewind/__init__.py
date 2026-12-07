"""baguet-rewind: Git-native lossless differential checkpoints for LLM fine-tuning and LoRA."""

from __future__ import annotations

from .bench import run_benchmark
from .delta import compress_revision, diff_revisions, restore_revision
from .errors import (
    BaguetRewindError,
    RewindFormatError,
    RewindIntegrityError,
    RewindNotFoundError,
    RewindSecurityError,
)
from .repo import AsyncRewindSaver, RevisionRecord, RewindRepository

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AsyncRewindSaver",
    "BaguetRewindError",
    "RevisionRecord",
    "RewindFormatError",
    "RewindIntegrityError",
    "RewindNotFoundError",
    "RewindRepository",
    "RewindSecurityError",
    "compress_revision",
    "diff_revisions",
    "restore_revision",
    "run_benchmark",
]
