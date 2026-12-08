"""Safe zero-PyTorch SafeTensors and NPZ tensor I/O utilities (native BF16 + lazy selective reads)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import RewindFormatError, RewindSecurityError

MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024

_ST_TO_NP: dict[str, np.dtype[Any]] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "F8_E4M3": np.dtype("|u1"),
    "F8_E8M0": np.dtype("|u1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "U8": np.dtype("|u1"),
    "I8": np.dtype("|i1"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "F64": np.dtype("<f8"),
    "BOOL": np.dtype("|b1"),
}

_NP_TO_ST: dict[str, str] = {
    "float32": "F32",
    "float16": "F16",
    "uint16": "U16",
    "int16": "I16",
    "uint8": "U8",
    "int8": "I8",
    "int32": "I32",
    "uint32": "U32",
    "int64": "I64",
    "uint64": "U64",
    "float64": "F64",
    "bool": "BOOL",
}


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


def infer_st_dtype(arr: np.ndarray, explicit_dtype: str | None = None) -> str:
    """Return canonical SafeTensors dtype string for an ndarray."""
    if explicit_dtype:
        return str(explicit_dtype).upper()
    name = arr.dtype.name
    if name in ("bfloat16", "bfloat16_"):
        return "BF16"
    if name in _NP_TO_ST:
        return _NP_TO_ST[name]
    raise RewindFormatError(f"Unsupported tensor dtype: {arr.dtype}")


def tensor_sha256(arr: np.ndarray, *, dtype_tag: str | None = None) -> str:
    """Compute canonical SHA-256 over dtype, shape, and C-contiguous raw bytes."""
    contig = np.ascontiguousarray(arr)
    tag = dtype_tag.upper() if dtype_tag and dtype_tag.upper() in ("BF16", "F8_E4M3", "F8_E8M0") else contig.dtype.str
    h = hashlib.sha256()
    h.update(tag.encode("ascii"))
    h.update(b":")
    h.update(",".join(str(d) for d in contig.shape).encode("ascii"))
    h.update(b":")
    h.update(contig.view(np.uint8).tobytes())
    return h.hexdigest()


def to_numpy_cpu_with_dtype(tensor: Any) -> tuple[np.ndarray, str]:
    """Convert a numpy array or lazy torch Tensor to (C-contiguous CPU ndarray, SafeTensors dtype)."""
    if isinstance(tensor, np.ndarray):
        arr = np.ascontiguousarray(tensor.copy())
        return arr, infer_st_dtype(arr)
    if hasattr(tensor, "detach") and hasattr(tensor, "cpu"):
        t_cpu = tensor.detach().cpu().contiguous()
        t_dtype = str(getattr(t_cpu, "dtype", "")).removeprefix("torch.")
        if t_dtype == "bfloat16":
            import torch  # local import only when caller passes a torch.bfloat16 Tensor

            arr = np.ascontiguousarray(t_cpu.view(torch.uint16).numpy().copy())
            return arr, "BF16"
        if hasattr(t_cpu, "numpy"):
            arr = np.ascontiguousarray(t_cpu.numpy().copy())
            return arr, infer_st_dtype(arr)
    raise RewindFormatError(f"Unsupported tensor type: {type(tensor).__name__}")


def to_numpy_cpu(tensor: Any) -> np.ndarray:
    """Convert a numpy array or lazy torch Tensor to an immutable C-contiguous CPU ndarray."""
    arr, _ = to_numpy_cpu_with_dtype(tensor)
    return arr


def _read_safetensors_header_and_offset(p: Path) -> tuple[dict[str, Any], int, int]:
    file_size = p.stat().st_size
    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise RewindFormatError("Truncated SafeTensors header.")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise RewindSecurityError("SafeTensors header length exceeds safe bound.")
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise RewindFormatError("Truncated SafeTensors JSON header.")
    hdr = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(hdr, dict):
        raise RewindFormatError("Invalid SafeTensors JSON header.")
    return hdr, 8 + header_len, file_size


def inspect_safetensors_header(path: str | Path) -> dict[str, Any]:
    """O(1) SafeTensors header inspection without loading tensor weights."""
    p = safe_resolve_path(path, must_exist=True)
    if p.suffix.lower() != ".safetensors":
        raise RewindFormatError("Header inspection requires a .safetensors file.")
    hdr, _, _ = _read_safetensors_header_and_offset(p)
    return hdr


def inspect_safetensors_index(path: str | Path) -> tuple[dict[str, dict[str, Any]], int]:
    """Return validated per-tensor SafeTensors offsets/shapes/dtypes and data_start offset."""
    p = safe_resolve_path(path, must_exist=True)
    if p.suffix.lower() != ".safetensors":
        raise RewindFormatError("Index inspection requires a .safetensors file.")
    hdr, data_start, file_size = _read_safetensors_header_and_offset(p)
    index: dict[str, dict[str, Any]] = {}
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise RewindFormatError(f"Malformed SafeTensors entry for '{name}'.")
        st_dtype = str(meta.get("dtype") or "").upper()
        if st_dtype not in _ST_TO_NP:
            raise RewindFormatError(f"Unsupported SafeTensors dtype '{st_dtype}' on '{name}'.")
        shape = [int(d) for d in (meta.get("shape") or [])]
        offsets = meta.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise RewindFormatError(f"Invalid data_offsets for '{name}'.")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or data_start + end > file_size:
            raise RewindSecurityError(f"Out-of-bounds SafeTensors offsets for '{name}'.")
        np_dt = _ST_TO_NP[st_dtype]
        expected_nbytes = math.prod(shape) * np_dt.itemsize if shape else np_dt.itemsize
        if end - start != expected_nbytes:
            raise RewindFormatError(f"Byte-length mismatch for '{name}'.")
        index[name] = {
            "st_dtype": st_dtype,
            "np_dtype": np_dt.str,
            "shape": shape,
            "start": start,
            "end": end,
            "nbytes": end - start,
        }
    return index, data_start


def compute_safetensors_manifest(path: str | Path) -> dict[str, dict[str, Any]]:
    """Stream-hash every tensor in a .safetensors file without keeping the whole model in RAM."""
    p = safe_resolve_path(path, must_exist=True)
    index, data_start = inspect_safetensors_index(p)
    manifest: dict[str, dict[str, Any]] = {}
    with p.open("rb") as fh:
        for name in sorted(index):
            meta = index[name]
            st_dtype = meta["st_dtype"]
            tag = st_dtype if st_dtype in ("BF16", "F8_E4M3", "F8_E8M0") else meta["np_dtype"]
            h = hashlib.sha256()
            h.update(tag.encode("ascii"))
            h.update(b":")
            h.update(",".join(str(d) for d in meta["shape"]).encode("ascii"))
            h.update(b":")
            fh.seek(data_start + meta["start"])
            remaining = int(meta["nbytes"])
            while remaining > 0:
                chunk = fh.read(min(4 * 1024 * 1024, remaining))
                if not chunk:
                    raise RewindFormatError(f"Unexpected EOF reading tensor '{name}'.")
                h.update(chunk)
                remaining -= len(chunk)
            manifest[name] = {
                "sha256": h.hexdigest(),
                "shape": meta["shape"],
                "dtype": meta["np_dtype"],
                "st_dtype": st_dtype,
                "nbytes": meta["nbytes"],
                "start": meta["start"],
                "end": meta["end"],
            }
    return manifest


def load_safetensors_subset(
    path: str | Path,
    tensor_names: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Selectively read only requested tensors from a .safetensors file via byte-range seek."""
    p = safe_resolve_path(path, must_exist=True)
    index, data_start = inspect_safetensors_index(p)
    tensors: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    ordered = sorted((name for name in set(tensor_names) if name in index), key=lambda n: index[n]["start"])
    with p.open("rb") as fh:
        for name in ordered:
            meta = index[name]
            fh.seek(data_start + meta["start"])
            raw = fh.read(meta["nbytes"])
            if len(raw) != meta["nbytes"]:
                raise RewindFormatError(f"Truncated tensor payload for '{name}'.")
            np_dt = np.dtype(meta["np_dtype"])
            arr = np.frombuffer(raw, dtype=np_dt).reshape(tuple(meta["shape"])).copy()
            tensors[name] = np.ascontiguousarray(arr)
            dtypes[name] = meta["st_dtype"]
    return tensors, dtypes


def load_checkpoint_with_dtypes(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load tensors and canonical SafeTensors dtype tags from .safetensors or .npz (native BF16)."""
    p = safe_resolve_path(path, must_exist=True)
    suffix = p.suffix.lower()
    if suffix == ".safetensors":
        index, _ = inspect_safetensors_index(p)
        return load_safetensors_subset(p, list(index.keys()))
    if suffix == ".npz":
        with np.load(str(p), allow_pickle=False) as archive:
            tensors = {k: np.ascontiguousarray(archive[k]) for k in archive.files}
            dtypes = {k: infer_st_dtype(v) for k, v in tensors.items()}
            return tensors, dtypes
    raise RewindFormatError(f"Unsupported checkpoint format '{suffix}'. Expected .safetensors or .npz.")


def load_checkpoint_tensors(path: str | Path) -> dict[str, np.ndarray]:
    """Load tensors from .safetensors or .npz with allow_pickle=False."""
    tensors, _ = load_checkpoint_with_dtypes(path)
    return tensors


def _write_safetensors_file(
    tensors: Mapping[str, np.ndarray],
    dest: Path,
    dtypes: Mapping[str, str] | None = None,
) -> None:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        st_dtype = infer_st_dtype(arr, dtypes.get(name) if dtypes else None)
        raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes(order="C")
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    with dest.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)


def save_checkpoint_tensors(
    tensors: Mapping[str, np.ndarray],
    out_path: str | Path,
    *,
    dtypes: Mapping[str, str] | None = None,
    mode: int = 0o644,
) -> Path:
    """Atomically write tensors to .safetensors (native BF16) or .npz."""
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
            _write_safetensors_file(contig, tmp_path, dtypes=dtypes)
        else:
            np.savez(str(tmp_path), **contig)
            npz_tmp = tmp_path.with_suffix(".tmp.npz")
            if npz_tmp.is_file():
                os.replace(npz_tmp, tmp_path)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, p)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return p
