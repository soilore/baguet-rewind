"""Exception hierarchy for baguet-rewind."""

from __future__ import annotations


class BaguetRewindError(Exception):
    """Base exception for all baguet-rewind operations."""


class RewindFormatError(BaguetRewindError):
    """Raised when checkpoint or revision files are malformed or unsupported."""


class RewindSecurityError(BaguetRewindError):
    """Raised on path traversal, symlink, key, or unsafe input violations."""


class RewindIntegrityError(BaguetRewindError):
    """Raised when SHA-256 bit-exact verification or base binding fails."""


class RewindNotFoundError(BaguetRewindError):
    """Raised when a requested revision or checkpoint does not exist."""


class RewindTierLimitError(BaguetRewindError):
    """Raised when a commit exceeds the active tier delta allowance."""
