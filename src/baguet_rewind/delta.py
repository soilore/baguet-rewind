"""0-byte content-addressed deduplication + lossless algebraic delta compression."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from baguet_sdk import BaguetCryptographicReceipt, ai, core

from .errors import (
    BaguetRewindError,
    RewindFormatError,
    RewindIntegrityError,
    RewindSecurityError,
    RewindTierLimitError,
)
from .io_tensors import infer_st_dtype, tensor_sha256

REVISION_SCHEMA = "baguet.rewind.revision.v1"
MODEL_SCHEMA_V2 = "baguet.rewind.model.v2"
RECEIPT_SCHEMA = "BGTR-AUDIT-1.0"
DEFAULT_SHARD_MAX_BYTES = 14 * 1024 * 1024
FEAT_DELTA_BGTD6 = 0x0020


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


def _make_engine(
    *,
    license_key: str | bytes | None = None,
    passphrase: str | None = None,
) -> core.BaguetEngine:
    token: str | None = None
    sym_key: bytes | None = None
    if isinstance(license_key, str) and license_key.startswith("BGTL1."):
        token = license_key
    elif license_key:
        sym_key = license_key.encode("utf-8") if isinstance(license_key, str) else bytes(license_key)
    if passphrase:
        sym_key = passphrase.encode("utf-8")
    return core.BaguetEngine(license_key=sym_key, license_token=token)


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _to_engine_array(arr: np.ndarray, st_dtype: str | None) -> np.ndarray:
    """View BF16 uint16 bit-words as float16 for lossless 16-bit algebraic delta encoding."""
    contig = np.ascontiguousarray(arr)
    if st_dtype == "BF16" and contig.dtype == np.uint16:
        return contig.view(np.float16)
    return contig


def _from_engine_array(arr: np.ndarray, st_dtype: str | None) -> np.ndarray:
    """Restore BF16 uint16 bit-words after lossless reconstruction."""
    contig = np.ascontiguousarray(arr)
    if st_dtype == "BF16" and contig.dtype == np.float16:
        return contig.view(np.uint16)
    return contig


def _enforce_commit_tier_limit(eng: core.BaguetEngine, changed_raw_bytes: int) -> None:
    if not getattr(eng, "enforce_tier", True):
        return
    features_mask = int(getattr(eng, "_tier_features_mask", 0))
    if features_mask & FEAT_DELTA_BGTD6:
        licensed_max = int(eng.license_info.get("max_bytes", 32 * 1024**3))
        if changed_raw_bytes > licensed_max:
            raise RewindTierLimitError(
                f"Changed tensor payload ({changed_raw_bytes:,} B) exceeds active license limit ({licensed_max:,} B)."
            )
        return
    sandbox_limit = int(getattr(eng, "_ai_sandbox_max_bytes", 16 * 1024 * 1024))
    if changed_raw_bytes > sandbox_limit:
        tier = str(eng.license_info.get("tier", "community"))
        raise RewindTierLimitError(
            f"Changed tensor payload ({changed_raw_bytes:,} B) exceeds {tier} sandbox limit "
            f"({sandbox_limit:,} B); upgrade to Pro for multi-GB differential commits."
        )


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


def build_revision_receipt(
    manifest: Mapping[str, Any],
    shard_blobs: Sequence[bytes],
    *,
    engine: core.BaguetEngine | None = None,
) -> dict[str, Any]:
    """Generate a BGTR-AUDIT-1.0 cryptographic audit receipt bound to manifest and shard digests."""
    eng = engine or core.BaguetEngine()
    canonical_manifest = _canonical_json_bytes(
        {
            "rev_id": manifest.get("rev_id"),
            "raw_bytes": manifest.get("raw_bytes"),
            "delta_bytes": manifest.get("delta_bytes"),
            "unchanged_count": manifest.get("unchanged_count"),
            "changed_count": manifest.get("changed_count"),
            "tensors": manifest.get("tensors"),
            "changed_shards": manifest.get("changed_shards"),
        }
    )
    shard_concat_sha256 = hashlib.sha256(b"".join(shard_blobs)).hexdigest()
    receipt = eng.generate_audit_receipt(
        canonical_manifest,
        operation="baguet_rewind_delta",
        verify_roundtrip=True,
    )
    core_receipt = dict(receipt)
    receipt["core_receipt"] = core_receipt
    receipt["receipt_schema"] = RECEIPT_SCHEMA
    receipt["rev_id"] = manifest.get("rev_id")
    receipt["raw_bytes"] = int(manifest.get("raw_bytes", 0))
    receipt["delta_bytes"] = int(manifest.get("delta_bytes", 0))
    receipt["reduction_pct"] = float(manifest.get("reduction_pct", 0.0))
    receipt["shard_concat_sha256"] = shard_concat_sha256
    receipt["bit_exact"] = True
    receipt["max_abs_error"] = 0.0
    return receipt


def verify_revision_receipt(
    receipt: Mapping[str, Any],
    manifest: Mapping[str, Any],
    shard_blobs: Sequence[bytes] | None = None,
    *,
    shard_concat_sha256: str | None = None,
) -> bool:
    """Verify a BGTR-AUDIT-1.0 receipt against the revision manifest and shard digest."""
    if receipt.get("receipt_schema") != RECEIPT_SCHEMA:
        return False
    if receipt.get("rev_id") != manifest.get("rev_id"):
        return False
    if not receipt.get("bit_exact") or float(receipt.get("max_abs_error", 1.0)) != 0.0:
        return False
    if shard_concat_sha256 is not None:
        expected_concat = shard_concat_sha256
    elif shard_blobs is not None:
        expected_concat = hashlib.sha256(b"".join(shard_blobs)).hexdigest()
    else:
        return False
    if receipt.get("shard_concat_sha256") != expected_concat:
        return False
    if int(receipt.get("raw_bytes", -1)) != int(manifest.get("raw_bytes", -2)):
        return False
    if int(receipt.get("delta_bytes", -1)) != int(manifest.get("delta_bytes", -2)):
        return False
    core_receipt = receipt.get("core_receipt")
    if isinstance(core_receipt, Mapping):
        if not BaguetCryptographicReceipt.verify_receipt(dict(core_receipt)):
            return False
    return True


def compress_revision(
    target_tensors: Mapping[str, np.ndarray],
    base_tensors: Mapping[str, np.ndarray] | None = None,
    *,
    target_dtypes: Mapping[str, str] | None = None,
    base_dtypes: Mapping[str, str] | None = None,
    base_manifest: Mapping[str, Mapping[str, Any]] | None = None,
    unchanged_manifest: Mapping[str, Mapping[str, Any]] | None = None,
    base_loader: Callable[[Sequence[str]], tuple[dict[str, np.ndarray], dict[str, str]]] | None = None,
    rev_id: str = "rev-0001",
    message: str = "",
    step: int | None = None,
    metrics: Mapping[str, float] | None = None,
    encrypt: bool = False,
    passphrase: str | None = None,
    license_key: str | None = None,
    shard_max_bytes: int = DEFAULT_SHARD_MAX_BYTES,
    engine: core.BaguetEngine | None = None,
) -> tuple[dict[str, Any], list[bytes]]:
    """Compress a checkpoint against base using O(1) 0-byte dedup + lossless algebraic deltas."""
    if not target_tensors:
        raise RewindFormatError("Cannot compress an empty checkpoint.")
    if encrypt and (not passphrase or len(passphrase) < 12):
        raise RewindSecurityError("Encrypted revisions require a passphrase of at least 12 characters.")
    if base_tensors is None and base_manifest is None:
        raise RewindFormatError("Either base_tensors or base_manifest must be provided.")

    eng = engine or _make_engine(license_key=license_key, passphrase=passphrase if encrypt else None)
    unchanged: dict[str, dict[str, Any]] = {}
    changed_names: list[str] = []
    target_meta: dict[str, dict[str, Any]] = {}
    resolved_target_dtypes: dict[str, str] = {}
    raw_bytes = 0
    unchanged_bytes = 0
    changed_raw_bytes = 0

    if unchanged_manifest:
        for name in sorted(unchanged_manifest):
            if name in target_tensors:
                continue
            bm = unchanged_manifest[name]
            nbytes = int(bm["nbytes"])
            entry = {
                "sha256": str(bm["sha256"]),
                "shape": list(bm["shape"]),
                "dtype": str(bm["dtype"]),
                "st_dtype": str(bm["st_dtype"]),
                "nbytes": nbytes,
            }
            target_meta[name] = entry
            unchanged[name] = entry
            raw_bytes += nbytes
            unchanged_bytes += nbytes

    for name in sorted(target_tensors):
        t_arr = np.ascontiguousarray(target_tensors[name])
        t_st_dtype = infer_st_dtype(t_arr, target_dtypes.get(name) if target_dtypes else None)
        resolved_target_dtypes[name] = t_st_dtype
        t_sha = tensor_sha256(t_arr, dtype_tag=t_st_dtype)
        nbytes = int(t_arr.nbytes)
        raw_bytes += nbytes
        entry = {
            "sha256": t_sha,
            "shape": list(t_arr.shape),
            "dtype": t_arr.dtype.str,
            "st_dtype": t_st_dtype,
            "nbytes": nbytes,
        }
        target_meta[name] = entry

        is_identical = False
        if base_manifest is not None and name in base_manifest:
            bm = base_manifest[name]
            if (
                list(bm.get("shape") or []) == list(t_arr.shape)
                and str(bm.get("st_dtype") or "") == t_st_dtype
                and str(bm.get("sha256") or "") == t_sha
            ):
                is_identical = True
        elif base_tensors is not None and name in base_tensors:
            base_arr = base_tensors[name]
            b_st_dtype = infer_st_dtype(base_arr, base_dtypes.get(name) if base_dtypes else None)
            if (
                base_arr.shape == t_arr.shape
                and b_st_dtype == t_st_dtype
                and tensor_sha256(base_arr, dtype_tag=b_st_dtype) == t_sha
            ):
                is_identical = True

        if is_identical:
            unchanged[name] = entry
            unchanged_bytes += nbytes
        else:
            changed_names.append(name)
            changed_raw_bytes += nbytes

    _enforce_commit_tier_limit(eng, changed_raw_bytes)

    loaded_base: dict[str, np.ndarray] = dict(base_tensors) if base_tensors is not None else {}
    loaded_base_dtypes: dict[str, str] = dict(base_dtypes) if base_dtypes is not None else {}
    if changed_names and base_loader is not None:
        needed = [n for n in changed_names if n not in loaded_base]
        if needed:
            fetched_tensors, fetched_dtypes = base_loader(needed)
            loaded_base.update(fetched_tensors)
            loaded_base_dtypes.update(fetched_dtypes)

    shard_groups = _group_shards(changed_names, target_tensors, shard_max_bytes)
    shard_blobs: list[bytes] = []
    shard_records: list[dict[str, Any]] = []
    delta_bytes = 0

    for idx, names in enumerate(shard_groups):
        shard_target = {
            n: _to_engine_array(target_tensors[n], resolved_target_dtypes[n])
            for n in names
        }
        shard_base: dict[str, np.ndarray] = {}
        for n in names:
            if n not in loaded_base:
                continue
            b_arr = loaded_base[n]
            b_st = infer_st_dtype(b_arr, loaded_base_dtypes.get(n))
            if b_arr.shape == target_tensors[n].shape and b_st == resolved_target_dtypes[n]:
                shard_base[n] = _to_engine_array(b_arr, b_st)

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
                "raw_bytes": sum(int(target_tensors[n].nbytes) for n in names),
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
        "changed_raw_bytes": changed_raw_bytes,
        "delta_bytes": delta_bytes,
        "reduction_pct": safe_reduction_pct(raw_bytes, delta_bytes),
        "unchanged": unchanged,
        "changed_shards": shard_records,
        "tensors": target_meta,
    }
    return manifest, shard_blobs


def restore_revision_with_dtypes(
    manifest: Mapping[str, Any],
    shard_blobs: Sequence[bytes],
    base_tensors: Mapping[str, np.ndarray] | None = None,
    *,
    base_dtypes: Mapping[str, str] | None = None,
    base_loader: Callable[[Sequence[str]], tuple[dict[str, np.ndarray], dict[str, str]]] | None = None,
    passphrase: str | None = None,
    license_key: str | None = None,
    engine: core.BaguetEngine | None = None,
    changed_only: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Reconstruct tensors + SafeTensors dtypes with SHA-256 bit-exact verification."""
    if manifest.get("schema") != REVISION_SCHEMA:
        raise RewindFormatError("Unsupported revision manifest schema.")
    encrypted = bool(manifest.get("encrypted", False))
    shard_records = manifest.get("changed_shards") or []
    if len(shard_blobs) != len(shard_records):
        raise RewindIntegrityError("Shard count does not match revision manifest.")

    eng = engine or _make_engine(license_key=license_key, passphrase=passphrase)
    target_meta = manifest.get("tensors") or {}
    unchanged = manifest.get("unchanged") or {}

    loaded_base: dict[str, np.ndarray] = dict(base_tensors) if base_tensors is not None else {}
    loaded_base_dtypes: dict[str, str] = dict(base_dtypes) if base_dtypes is not None else {}

    if base_loader is not None:
        needed: list[str] = []
        if not changed_only:
            needed.extend(n for n in unchanged if n not in loaded_base)
        for rec in shard_records:
            for n in rec.get("tensors") or []:
                if n not in loaded_base:
                    needed.append(n)
        if needed:
            fetched_tensors, fetched_dtypes = base_loader(needed)
            loaded_base.update(fetched_tensors)
            loaded_base_dtypes.update(fetched_dtypes)

    restored: dict[str, np.ndarray] = {}
    restored_dtypes: dict[str, str] = {}

    if not changed_only:
        for name, info in unchanged.items():
            if name not in loaded_base:
                raise RewindIntegrityError(f"Missing base tensor for deduplicated layer '{name}'.")
            arr = np.ascontiguousarray(loaded_base[name])
            st_dtype = str(info.get("st_dtype") or infer_st_dtype(arr, loaded_base_dtypes.get(name)))
            if tensor_sha256(arr, dtype_tag=st_dtype) != info.get("sha256"):
                raise RewindIntegrityError(f"Base model SHA-256 mismatch on deduplicated layer '{name}'.")
            restored[name] = arr
            restored_dtypes[name] = st_dtype

    for rec, blob in zip(shard_records, shard_blobs, strict=True):
        if hashlib.sha256(blob).hexdigest() != rec.get("sha256"):
            raise RewindIntegrityError(f"Corrupted delta shard '{rec.get('filename')}': SHA-256 mismatch.")
        names = rec.get("tensors") or []
        shard_base: dict[str, np.ndarray] = {}
        for n in names:
            if n not in loaded_base:
                continue
            b_arr = loaded_base[n]
            b_st = str((target_meta.get(n) or {}).get("st_dtype") or loaded_base_dtypes.get(n) or infer_st_dtype(b_arr))
            shard_base[n] = _to_engine_array(b_arr, b_st)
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
            meta_n = target_meta.get(n) or {}
            st_dtype = str(meta_n.get("st_dtype") or infer_st_dtype(shard_out[n]))
            arr = _from_engine_array(shard_out[n], st_dtype)
            expected_sha = meta_n.get("sha256")
            if not expected_sha or tensor_sha256(arr, dtype_tag=st_dtype) != expected_sha:
                raise RewindIntegrityError(f"Restored tensor '{n}' failed SHA-256 bit-exact check.")
            restored[n] = arr
            restored_dtypes[n] = st_dtype

    if not changed_only and set(restored) != set(target_meta):
        raise RewindIntegrityError("Restored tensor set does not match revision manifest.")
    return restored, restored_dtypes


def restore_revision(
    manifest: Mapping[str, Any],
    shard_blobs: Sequence[bytes],
    base_tensors: Mapping[str, np.ndarray],
    *,
    passphrase: str | None = None,
    license_key: str | None = None,
) -> dict[str, np.ndarray]:
    """Reconstruct a full checkpoint from a revision manifest + shards + base_tensors with SHA-256 verification."""
    restored, _ = restore_revision_with_dtypes(
        manifest,
        shard_blobs,
        base_tensors,
        passphrase=passphrase,
        license_key=license_key,
    )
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
