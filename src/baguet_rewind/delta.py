"""0-byte content-addressed deduplication + lossless algebraic delta compression."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np
from baguet_sdk import ai, core

from .errors import BaguetRewindError, RewindFormatError, RewindIntegrityError, RewindSecurityError
from .io_tensors import tensor_sha256

REVISION_SCHEMA = "baguet.rewind.revision.v1"
DEFAULT_SHARD_MAX_BYTES = 14 * 1024 * 1024


def safe_reduction_pct(raw_bytes: int, compressed_bytes: int) -> float:
    """Compute honest reduction percentage, never reporting 100.0% when compressed_bytes > 0."""
    if raw_bytes <= 0:
        return 0.0
    if compressed_bytes <= 0:
        return 100.0
    if compressed_bytes >= raw_bytes:
        return 0.0
    pct = (1.0 - compressed_bytes / raw_bytes) * 100.0
    return min(99.99, round(pct, 2))


def _sanitize_error(exc: Exception) -> str:
    msg = str(exc) or exc.__class__.__name__
    for marker in ("/Users/", "/home/", "/var/", "BAGUET_"):
        if marker in msg:
            return exc.__class__.__name__
    return msg[:240]


def _group_shards(
    changed_names: Sequence[str],
    target_tensors: Mapping[str, np.ndarray],
    shard_max_bytes: int,
) -> list[list[str]]:
    if shard_max_bytes < 1024:
        raise ValueError("shard_max_bytes must be >= 1024.")
    shards: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    for name in changed_names:
        nbytes = int(target_tensors[name].nbytes)
        if cur and (cur_bytes + nbytes > shard_max_bytes):
            shards.append(cur)
            cur = [name]
            cur_bytes = nbytes
        else:
            cur.append(name)
            cur_bytes += nbytes
    if cur:
        shards.append(cur)
    return shards


def compress_revision(
    target_tensors: Mapping[str, np.ndarray],
    base_tensors: Mapping[str, np.ndarray],
    *,
    rev_id: str = "rev-0001",
    message: str = "",
    step: int | None = None,
    metrics: Mapping[str, float] | None = None,
    encrypt: bool = False,
    passphrase: str | None = None,
    license_key: str | None = None,
    shard_max_bytes: int = DEFAULT_SHARD_MAX_BYTES,
) -> tuple[dict[str, Any], list[bytes]]:
    """Compress a checkpoint against base_tensors using 0-byte dedup + algebraic deltas."""
    if not target_tensors:
        raise RewindFormatError("Cannot compress an empty checkpoint.")
    if encrypt and (not passphrase or len(passphrase) < 12):
        raise RewindSecurityError("Encrypted revisions require a passphrase of at least 12 characters.")

    eng = core.BaguetEngine(license_key=license_key or (passphrase if encrypt else None))
    unchanged: dict[str, dict[str, Any]] = {}
    changed_names: list[str] = []
    target_meta: dict[str, dict[str, Any]] = {}
    raw_bytes = 0
    unchanged_bytes = 0

    for name in sorted(target_tensors):
        t_arr = np.ascontiguousarray(target_tensors[name])
        t_sha = tensor_sha256(t_arr)
        nbytes = int(t_arr.nbytes)
        raw_bytes += nbytes
        entry = {
            "sha256": t_sha,
            "shape": list(t_arr.shape),
            "dtype": t_arr.dtype.str,
            "nbytes": nbytes,
        }
        target_meta[name] = entry

        base_arr = base_tensors.get(name)
        if (
            base_arr is not None
            and base_arr.shape == t_arr.shape
            and base_arr.dtype == t_arr.dtype
            and tensor_sha256(base_arr) == t_sha
        ):
            unchanged[name] = entry
            unchanged_bytes += nbytes
        else:
            changed_names.append(name)

    shard_groups = _group_shards(changed_names, target_tensors, shard_max_bytes)
    shard_blobs: list[bytes] = []
    shard_records: list[dict[str, Any]] = []
    delta_bytes = 0

    for idx, names in enumerate(shard_groups):
        shard_target = {n: np.ascontiguousarray(target_tensors[n]) for n in names}
        shard_base = {
            n: np.ascontiguousarray(base_tensors[n])
            for n in names
            if n in base_tensors
            and base_tensors[n].shape == shard_target[n].shape
            and base_tensors[n].dtype == shard_target[n].dtype
        }
        try:
            pkt, _ = ai.compress_safetensors_delta(
                shard_target,
                shard_base,
                engine=eng,
                use_bgt_ae=bool(encrypt),
            )
        except Exception as exc:
            raise BaguetRewindError(f"Delta compression failed on shard {idx}: {_sanitize_error(exc)}") from exc

        shard_blobs.append(pkt)
        delta_bytes += len(pkt)
        shard_records.append(
            {
                "shard_index": idx,
                "filename": f"{rev_id}.shard{idx:03d}.bgtd",
                "tensors": list(names),
                "raw_bytes": sum(int(shard_target[n].nbytes) for n in names),
                "delta_bytes": len(pkt),
                "sha256": hashlib.sha256(pkt).hexdigest(),
            }
        )

    manifest: dict[str, Any] = {
        "schema": REVISION_SCHEMA,
        "rev_id": rev_id,
        "message": str(message or ""),
        "step": int(step) if step is not None else None,
        "metrics": dict(metrics) if metrics else {},
        "encrypted": bool(encrypt),
        "tensor_count": len(target_meta),
        "unchanged_count": len(unchanged),
        "changed_count": len(changed_names),
        "raw_bytes": raw_bytes,
        "unchanged_bytes": unchanged_bytes,
        "delta_bytes": delta_bytes,
        "reduction_pct": safe_reduction_pct(raw_bytes, delta_bytes),
        "unchanged": unchanged,
        "changed_shards": shard_records,
        "tensors": target_meta,
    }
    return manifest, shard_blobs


def restore_revision(
    manifest: Mapping[str, Any],
    shard_blobs: Sequence[bytes],
    base_tensors: Mapping[str, np.ndarray],
    *,
    passphrase: str | None = None,
    license_key: str | None = None,
) -> dict[str, np.ndarray]:
    """Reconstruct a full checkpoint from a revision manifest + shards + base_tensors with SHA-256 verification."""
    if manifest.get("schema") != REVISION_SCHEMA:
        raise RewindFormatError("Unsupported revision manifest schema.")
    encrypted = bool(manifest.get("encrypted", False))
    shard_records = manifest.get("changed_shards") or []
    if len(shard_blobs) != len(shard_records):
        raise RewindIntegrityError("Shard count does not match revision manifest.")

    eng = core.BaguetEngine(license_key=license_key or passphrase)
    restored: dict[str, np.ndarray] = {}

    # 1. Restore 0-byte deduplicated unchanged tensors from base_tensors with SHA-256 verification
    unchanged = manifest.get("unchanged") or {}
    for name, info in unchanged.items():
        if name not in base_tensors:
            raise RewindIntegrityError(f"Missing base tensor for deduplicated layer '{name}'.")
        arr = np.ascontiguousarray(base_tensors[name])
        if tensor_sha256(arr) != info.get("sha256"):
            raise RewindIntegrityError(f"Base model SHA-256 mismatch on deduplicated layer '{name}'.")
        restored[name] = arr

    # 2. Decompress algebraic delta shards and verify every tensor SHA-256
    target_meta = manifest.get("tensors") or {}
    for rec, blob in zip(shard_records, shard_blobs, strict=True):
        if hashlib.sha256(blob).hexdigest() != rec.get("sha256"):
            raise RewindIntegrityError(f"Corrupted delta shard '{rec.get('filename')}': SHA-256 mismatch.")
        names = rec.get("tensors") or []
        shard_base = {
            n: np.ascontiguousarray(base_tensors[n])
            for n in names
            if n in base_tensors
        }
        try:
            shard_out = ai.decompress_safetensors_delta(
                blob,
                shard_base,
                device="cpu",
                engine=eng,
                require_bgt_ae=True if encrypted else None,
            )
        except Exception as exc:
            raise RewindIntegrityError(f"Failed to restore shard '{rec.get('filename')}': {_sanitize_error(exc)}") from exc

        for n in names:
            if n not in shard_out:
                raise RewindIntegrityError(f"Missing tensor '{n}' in restored shard.")
            arr = np.ascontiguousarray(shard_out[n])
            expected_sha = (target_meta.get(n) or {}).get("sha256")
            if not expected_sha or tensor_sha256(arr) != expected_sha:
                raise RewindIntegrityError(f"Restored tensor '{n}' failed SHA-256 bit-exact check.")
            restored[n] = arr

    if set(restored) != set(target_meta):
        raise RewindIntegrityError("Restored tensor set does not match revision manifest.")
    return restored


def diff_revisions(rev_a: Mapping[str, Any], rev_b: Mapping[str, Any]) -> dict[str, Any]:
    """Zero-unpack structural & SHA-256 diff between two revision manifests."""
    ta = rev_a.get("tensors") or {}
    tb = rev_b.get("tensors") or {}
    keys_a = set(ta)
    keys_b = set(tb)

    added = sorted(keys_b - keys_a)
    removed = sorted(keys_a - keys_b)
    modified = sorted(k for k in (keys_a & keys_b) if ta[k].get("sha256") != tb[k].get("sha256"))
    unchanged = sorted(k for k in (keys_a & keys_b) if ta[k].get("sha256") == tb[k].get("sha256"))

    return {
        "from_rev": rev_a.get("rev_id"),
        "to_rev": rev_b.get("rev_id"),
        "added": added,
        "removed": removed,
        "modified": modified,
        "unchanged_count": len(unchanged),
        "raw_bytes_delta": int(rev_b.get("raw_bytes", 0)) - int(rev_a.get("raw_bytes", 0)),
        "delta_bytes_a": int(rev_a.get("delta_bytes", 0)),
        "delta_bytes_b": int(rev_b.get("delta_bytes", 0)),
    }
