"""Safe zero-PyTorch SafeTensors and NPZ tensor I/O utilities."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from safetensors.numpy import load_file as safetensors_load_file
from safetensors.numpy import save_file as safetensors_save_file

from .errors import RewindFormatError, RewindSecurityError

MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024


def safe_resolve_path(path: str | Path, *, must_exist: bool = True) -> Path:
    """Resolve a regular non-symlink path, rejecting NUL bytes and symlinks."""
    raw = str(path)
    if "\x00" in raw:
        raise RewindSecurityError("Path contains NUL byte.")
    p = Path(raw).expanduser()
    if p.is_symlink():
        raise RewindSecurityError("Symlinks are not permitted.")
    resolved = p.resolve()
    if must_exist:
        if not resolved.exists() or not resolved.is_file():
            raise RewindFormatError(f"Expected regular file: {p.name}")
    return resolved


def safe_resolve_dir(path: str | Path, *, create: bool = False) -> Path:
    """Resolve a regular non-symlink directory."""
    raw = str(path)
    if "\x00" in raw:
        raise RewindSecurityError("Directory path contains NUL byte.")
    p = Path(raw).expanduser()
    if p.is_symlink():
        raise RewindSecurityError("Symlinked directories are not permitted.")
    if create:
        p.mkdir(parents=True, exist_ok=True)
    resolved = p.resolve()
    if not resolved.is_dir():
        raise RewindFormatError(f"Expected directory: {p.name}")
    return resolved


def tensor_sha256(arr: np.ndarray) -> str:
    """Compute canonical SHA-256 over dtype, shape, and C-contiguous raw bytes."""
    contig = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(contig.dtype.str.encode("ascii"))
    h.update(b":")
    h.update(",".join(str(d) for d in contig.shape).encode("ascii"))
    h.update(b":")
    h.update(contig.view(np.uint8).tobytes())
    return h.hexdigest()


def to_numpy_cpu(tensor: Any) -> np.ndarray:
    """Convert a numpy array or lazy torch Tensor to an immutable C-contiguous CPU ndarray."""
    if isinstance(tensor, np.ndarray):
        return np.ascontiguousarray(tensor.copy())
    # Duck-type torch.Tensor without importing torch
    if hasattr(tensor, "detach") and hasattr(tensor, "cpu") and hasattr(tensor, "numpy"):
        arr = tensor.detach().cpu().numpy()
        return np.ascontiguousarray(arr.copy())
    raise RewindFormatError(f"Unsupported tensor type: {type(tensor).__name__}")


def load_checkpoint_tensors(path: str | Path) -> dict[str, np.ndarray]:
    """Load tensors from .safetensors or .npz with allow_pickle=False."""
    p = safe_resolve_path(path, must_exist=True)
    suffix = p.suffix.lower()
    if suffix == ".safetensors":
        loaded = safetensors_load_file(str(p))
        return {k: np.ascontiguousarray(v) for k, v in loaded.items()}
    if suffix == ".npz":
        with np.load(str(p), allow_pickle=False) as archive:
            return {k: np.ascontiguousarray(archive[k]) for k in archive.files}
    raise RewindFormatError(f"Unsupported checkpoint format '{suffix}'. Expected .safetensors or .npz.")


def save_checkpoint_tensors(
    tensors: Mapping[str, np.ndarray],
    out_path: str | Path,
    *,
    mode: int = 0o644,
) -> Path:
    """Atomically write tensors to .safetensors or .npz."""
    if not tensors:
        raise RewindFormatError("Cannot save an empty tensor mapping.")
    p = safe_resolve_path(out_path, must_exist=False)
    p.parent.mkdir(parents=True, exist_ok=True)
    contig = {str(k): np.ascontiguousarray(v) for k, v in tensors.items()}
    suffix = p.suffix.lower()
    if suffix not in {".safetensors", ".npz"}:
        raise RewindFormatError(f"Unsupported output format '{suffix}'. Expected .safetensors or .npz.")

    fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        if suffix == ".safetensors":
            safetensors_save_file(contig, str(tmp_path))
        else:
            np.savez(str(tmp_path), **contig)
            # np.savez appends .npz if filename doesn't end with .npz
            npz_tmp = tmp_path.with_suffix(".tmp.npz")
            if npz_tmp.is_file():
                os.replace(npz_tmp, tmp_path)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, p)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return p


def inspect_safetensors_header(path: str | Path) -> dict[str, Any]:
    """O(1) SafeTensors header inspection without loading tensor weights."""
    p = safe_resolve_path(path, must_exist=True)
    if p.suffix.lower() != ".safetensors":
        raise RewindFormatError("Header inspection requires a .safetensors file.")
    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise RewindFormatError("Truncated SafeTensors header.")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise RewindSecurityError("SafeTensors header length exceeds safe bound.")
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise RewindFormatError("Truncated SafeTensors JSON header.")
    return json.loads(header_bytes.decode("utf-8"))
