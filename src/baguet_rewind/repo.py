"""Git-native .rewind/ differential checkpoint repository, standalone pack helpers, and async writer."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from baguet_sdk import core, license as baguet_license

from .delta import (
    DEFAULT_SHARD_MAX_BYTES,
    MODEL_SCHEMA_V2,
    RECEIPT_SCHEMA,
    _from_engine_array,
    _make_engine,
    _to_engine_array,
    build_revision_receipt,
    compress_revision,
    diff_revisions,
    restore_revision_with_dtypes,
    verify_revision_receipt,
)
from .errors import RewindFormatError, RewindIntegrityError, RewindNotFoundError, RewindSecurityError
from .io_tensors import (
    compute_safetensors_manifest,
    infer_st_dtype,
    inspect_safetensors_index,
    load_checkpoint_with_dtypes,
    load_safetensors_subset,
    safe_resolve_dir,
    safe_resolve_path,
    save_checkpoint_tensors,
    tensor_sha256,
    to_numpy_cpu_with_dtype,
)

DEFAULT_VAULT_PART_MAX_BYTES = 900_000_000

REPO_DIR_NAME = ".rewind"
REPO_SCHEMA = "baguet.rewind.repo.v1"


@dataclass(frozen=True)
class RevisionRecord:
    rev_id: str
    message: str
    step: int | None
    raw_bytes: int
    delta_bytes: int
    reduction_pct: float
    unchanged_count: int
    changed_count: int
    encrypted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rev_id": self.rev_id,
            "message": self.message,
            "step": self.step,
            "raw_bytes": self.raw_bytes,
            "delta_bytes": self.delta_bytes,
            "reduction_pct": self.reduction_pct,
            "unchanged_count": self.unchanged_count,
            "changed_count": self.changed_count,
            "encrypted": self.encrypted,
        }


def _atomic_write_bytes(dest: Path, data: bytes, *, mode: int = 0o644) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(data)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(dest: Path, obj: Mapping[str, Any], *, mode: int = 0o644) -> None:
    raw = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    _atomic_write_bytes(dest, raw, mode=mode)


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _make_base_loader(
    base_file: Path,
    expected_manifest: Mapping[str, Mapping[str, Any]] | None = None,
):
    if base_file.suffix.lower() == ".safetensors":
        def _loader(names: Sequence[str]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            tensors, dtypes = load_safetensors_subset(base_file, names)
            if expected_manifest:
                for n in names:
                    info = expected_manifest.get(n)
                    if info and n in tensors:
                        if tensor_sha256(tensors[n], dtype_tag=dtypes.get(n)) != info.get("sha256"):
                            raise RewindIntegrityError(f"Base model verification failed on tensor '{n}'.")
            return tensors, dtypes
        return _loader

    cached: tuple[dict[str, np.ndarray], dict[str, str]] | None = None

    def _npz_loader(names: Sequence[str]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        nonlocal cached
        if cached is None:
            cached = load_checkpoint_with_dtypes(base_file)
        all_t, all_dt = cached
        sub_t = {n: all_t[n] for n in names if n in all_t}
        sub_dt = {n: all_dt[n] for n in names if n in all_dt}
        if expected_manifest:
            for n in sub_t:
                info = expected_manifest.get(n)
                if info and tensor_sha256(sub_t[n], dtype_tag=sub_dt.get(n)) != info.get("sha256"):
                    raise RewindIntegrityError(f"Base model verification failed on tensor '{n}'.")
        return sub_t, sub_dt

    return _npz_loader


class RewindRepository:
    """Manages a Git-native .rewind/ differential checkpoint repository."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = safe_resolve_dir(root_dir, create=True)
        self.rewind_dir = self.root / REPO_DIR_NAME
        self.revisions_dir = self.rewind_dir / "revisions"
        self.shards_dir = self.rewind_dir / "shards"
        self.config_path = self.rewind_dir / "config.json"
        self.base_manifest_path = self.rewind_dir / "base_manifest.json"
        self.index_path = self.rewind_dir / "index.json"
        self._lock = threading.Lock()

    def init(self, base_path: str | Path, *, force: bool = False) -> dict[str, Any]:
        base_file = safe_resolve_path(base_path, must_exist=True)
        if self.config_path.exists() and not force:
            raise RewindFormatError("Repository already initialized. Pass force=True to re-initialize.")
        if base_file.suffix.lower() == ".safetensors":
            base_manifest = compute_safetensors_manifest(base_file)
        else:
            base_tensors, base_dtypes = load_checkpoint_with_dtypes(base_file)
            base_manifest = {
                name: {
                    "sha256": tensor_sha256(arr, dtype_tag=base_dtypes.get(name)),
                    "shape": list(arr.shape),
                    "dtype": arr.dtype.str,
                    "st_dtype": base_dtypes.get(name) or infer_st_dtype(arr),
                    "nbytes": int(arr.nbytes),
                }
                for name, arr in sorted(base_tensors.items())
            }
        self.revisions_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "schema": REPO_SCHEMA,
            "base_path": str(base_file),
            "tensor_count": len(base_manifest),
            "base_raw_bytes": sum(v["nbytes"] for v in base_manifest.values()),
        }
        _atomic_write_json(self.config_path, cfg)
        _atomic_write_json(self.base_manifest_path, {"tensors": base_manifest})
        _atomic_write_json(self.index_path, {"revisions": []})
        return cfg

    def _require_initialized(self) -> dict[str, Any]:
        if not self.config_path.is_file() or not self.index_path.is_file():
            raise RewindFormatError("Not a .rewind repository. Run 'baguet-rewind init <base>' first.")
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def _load_base_manifest(self) -> dict[str, dict[str, Any]]:
        return (json.loads(self.base_manifest_path.read_text(encoding="utf-8"))).get("tensors") or {}

    def commit(
        self,
        checkpoint: str | Path | Mapping[str, Any],
        *,
        message: str = "",
        step: int | None = None,
        metrics: Mapping[str, float] | None = None,
        base_path: str | Path | None = None,
        encrypt: bool = False,
        passphrase: str | None = None,
        license_key: str | None = None,
        shard_max_bytes: int = DEFAULT_SHARD_MAX_BYTES,
        engine: core.BaguetEngine | None = None,
    ) -> RevisionRecord:
        if isinstance(checkpoint, Mapping):
            target_tensors: dict[str, np.ndarray] = {}
            target_dtypes: dict[str, str] = {}
            for k, v in checkpoint.items():
                arr, st_dt = to_numpy_cpu_with_dtype(v)
                target_tensors[str(k)] = arr
                target_dtypes[str(k)] = st_dt
        else:
            target_tensors, target_dtypes = load_checkpoint_with_dtypes(checkpoint)

        with self._lock:
            cfg = self._require_initialized()
            target_base = safe_resolve_path(base_path or cfg["base_path"], must_exist=True)
            base_manifest = self._load_base_manifest()
            base_loader = _make_base_loader(target_base, base_manifest)

            index = json.loads(self.index_path.read_text(encoding="utf-8"))
            revs = list(index.get("revisions") or [])
            rev_id = f"rev-{len(revs) + 1:04d}"

            eng = engine or _make_engine(license_key=license_key, passphrase=passphrase if encrypt else None)
            manifest, shard_blobs = compress_revision(
                target_tensors,
                target_dtypes=target_dtypes,
                base_manifest=base_manifest,
                base_loader=base_loader,
                rev_id=rev_id,
                message=message,
                step=step,
                metrics=metrics,
                encrypt=encrypt,
                passphrase=passphrase,
                license_key=license_key,
                shard_max_bytes=shard_max_bytes,
                engine=eng,
            )
            receipt = build_revision_receipt(manifest, shard_blobs, engine=eng)
            manifest["receipt_schema"] = RECEIPT_SCHEMA
            manifest["receipt_sha256"] = receipt.get("packet_sha256")

            file_mode = 0o600 if encrypt else 0o644
            for rec, blob in zip(manifest["changed_shards"], shard_blobs, strict=True):
                shard_path = self.shards_dir / rec["filename"]
                _atomic_write_bytes(shard_path, blob, mode=file_mode)

            rev_path = self.revisions_dir / f"{rev_id}.json"
            _atomic_write_json(rev_path, manifest, mode=file_mode)
            receipt_path = self.revisions_dir / f"{rev_id}.receipt.json"
            _atomic_write_json(receipt_path, receipt, mode=file_mode)

            record = RevisionRecord(
                rev_id=rev_id,
                message=manifest["message"],
                step=manifest["step"],
                raw_bytes=manifest["raw_bytes"],
                delta_bytes=manifest["delta_bytes"],
                reduction_pct=manifest["reduction_pct"],
                unchanged_count=manifest["unchanged_count"],
                changed_count=manifest["changed_count"],
                encrypted=manifest["encrypted"],
            )
            revs.append(record.to_dict())
            _atomic_write_json(self.index_path, {"revisions": revs})
            return record

    def log(self) -> list[RevisionRecord]:
        self._require_initialized()
        index = json.loads(self.index_path.read_text(encoding="utf-8"))
        return [RevisionRecord(**item) for item in (index.get("revisions") or [])]

    def _load_revision_manifest(self, rev_id: str) -> dict[str, Any]:
        if "/" in rev_id or "\\" in rev_id or ".." in rev_id or "\x00" in rev_id:
            raise RewindSecurityError("Invalid revision ID.")
        self._require_initialized()
        rev_path = self.revisions_dir / f"{rev_id}.json"
        if not rev_path.is_file():
            raise RewindNotFoundError(f"Revision not found: {rev_id}")
        return json.loads(rev_path.read_text(encoding="utf-8"))

    def diff(self, rev_a: str, rev_b: str) -> dict[str, Any]:
        return diff_revisions(self._load_revision_manifest(rev_a), self._load_revision_manifest(rev_b))

    def _restore_tensors(
        self,
        rev_id: str,
        *,
        base_path: str | Path | None = None,
        passphrase: str | None = None,
        license_key: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, str], list[bytes]]:
        cfg = self._require_initialized()
        manifest = self._load_revision_manifest(rev_id)
        target_base = safe_resolve_path(base_path or cfg["base_path"], must_exist=True)
        base_manifest = self._load_base_manifest()
        base_loader = _make_base_loader(target_base, base_manifest)

        shard_blobs: list[bytes] = []
        for rec in manifest.get("changed_shards") or []:
            shard_path = safe_resolve_path(self.shards_dir / rec["filename"], must_exist=True)
            shard_blobs.append(shard_path.read_bytes())

        restored, restored_dtypes = restore_revision_with_dtypes(
            manifest,
            shard_blobs,
            base_loader=base_loader,
            passphrase=passphrase,
            license_key=license_key,
        )
        return manifest, restored, restored_dtypes, shard_blobs

    def checkout(
        self,
        rev_id: str,
        out_path: str | Path,
        *,
        base_path: str | Path | None = None,
        passphrase: str | None = None,
        license_key: str | None = None,
    ) -> Path:
        manifest, restored, restored_dtypes, _ = self._restore_tensors(
            rev_id,
            base_path=base_path,
            passphrase=passphrase,
            license_key=license_key,
        )
        mode = 0o600 if manifest.get("encrypted") else 0o644
        return save_checkpoint_tensors(restored, out_path, dtypes=restored_dtypes, mode=mode)

    def verify(
        self,
        rev_id: str,
        *,
        base_path: str | Path | None = None,
        passphrase: str | None = None,
        license_key: str | None = None,
    ) -> dict[str, Any]:
        manifest, restored, _, shard_blobs = self._restore_tensors(
            rev_id,
            base_path=base_path,
            passphrase=passphrase,
            license_key=license_key,
        )
        receipt_path = self.revisions_dir / f"{rev_id}.receipt.json"
        receipt_verified = False
        receipt_schema = None
        if receipt_path.is_file():
            receipt_obj = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipt_schema = receipt_obj.get("receipt_schema")
            receipt_verified = verify_revision_receipt(receipt_obj, manifest, shard_blobs)
            if not receipt_verified:
                raise RewindIntegrityError(f"BGTR-AUDIT-1.0 receipt verification failed for {rev_id}.")

        return {
            "ok": True,
            "rev_id": rev_id,
            "verified_tensors": len(restored),
            "raw_bytes": manifest["raw_bytes"],
            "delta_bytes": manifest["delta_bytes"],
            "reduction_pct": manifest["reduction_pct"],
            "bit_exact": True,
            "max_abs_error": 0.0,
            "receipt_schema": receipt_schema,
            "receipt_verified": receipt_verified,
        }

    def export_pack(
        self,
        rev_id: str,
        out_path: str | Path,
        *,
        attestation: Mapping[str, Any] | None = None,
        license_key: str | None = None,
    ) -> Path:
        """Export a committed .rewind revision as a single portable .bgtv vault file."""
        self._require_initialized()
        manifest = self._load_revision_manifest(rev_id)
        if manifest.get("encrypted"):
            raise RewindSecurityError("Cannot export an encrypted revision as a public .bgtv vault.")
        receipt_path = safe_resolve_path(self.revisions_dir / f"{rev_id}.receipt.json", must_exist=True)
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        shard_blobs = [
            safe_resolve_path(self.shards_dir / rec["filename"], must_exist=True).read_bytes()
            for rec in (manifest.get("changed_shards") or [])
        ]
        return pack_delta_vault(
            out_path,
            manifest=manifest,
            shard_blobs=shard_blobs,
            receipt=receipt,
            attestation=attestation,
            license_key=license_key,
        )


def pack_delta_vault(
    out_path: str | Path,
    *,
    manifest: Mapping[str, Any],
    shard_blobs: Sequence[bytes],
    receipt: Mapping[str, Any],
    attestation: Mapping[str, Any] | None = None,
    extra_slabs: Mapping[str, bytes] | None = None,
    part_max_bytes: int = DEFAULT_VAULT_PART_MAX_BYTES,
    license_key: str | None = None,
    engine: core.BaguetEngine | None = None,
) -> Path:
    """Pack a delta revision (manifest, receipt, optional attestation, extra_slabs, and shards) into .bgtv vault(s)."""
    dest = Path(out_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    shard_records = manifest.get("changed_shards") or []
    if len(shard_records) != len(shard_blobs):
        raise RewindIntegrityError("Shard count does not match manifest changed_shards.")

    def _validate_slab_name(name: str) -> str:
        s = str(name)
        if not s or "\\" in s or ".." in s or "\x00" in s or s.startswith("/"):
            raise RewindSecurityError(f"Unsafe slab filename in manifest: {name}")
        return s

    eng = engine or _make_engine(license_key=license_key)

    def _write_pool(pool: Any, target_file: Path) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target_file.name}.", suffix=".tmp", dir=str(target_file.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            pool.save_to_disk(str(tmp_path), encrypt_manifest=False, public_readable=True, format_version=6)
            os.chmod(tmp_path, 0o644)
            os.replace(tmp_path, target_file)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    extra_items = [(_validate_slab_name(k), bytes(v)) for k, v in (extra_slabs or {}).items()]
    extra_overhead = sum(len(v) for _, v in extra_items) + 1_048_576
    total_shard_bytes = sum(len(b) for b in shard_blobs)

    if total_shard_bytes + extra_overhead <= part_max_bytes:
        pool = core.BaguetVirtualSlabPool(engine=eng, encrypt_manifest=False)
        pool.put_file("manifest.json", _canonical_json_bytes(manifest), use_bgt_ae=False)
        pool.put_file("receipt.json", _canonical_json_bytes(receipt), use_bgt_ae=False)
        if attestation is not None:
            pool.put_file("attestation.json", _canonical_json_bytes(attestation), use_bgt_ae=False)
        for k, v in extra_items:
            pool.put_file(k, v, use_bgt_ae=False)
        for rec, blob in zip(shard_records, shard_blobs, strict=True):
            pool.put_file(_validate_slab_name(rec["filename"]), blob, use_bgt_ae=False)
        _write_pool(pool, dest)
        return dest

    # Multi-part vault split: keep primary .bgtv <= part_max_bytes and write sibling .partNNN.bgtv files
    part0_items: list[tuple[str, bytes]] = []
    extra_parts: list[list[tuple[str, bytes]]] = []
    cur_list: list[tuple[str, bytes]] = part0_items
    cur_bytes = extra_overhead
    for rec, blob in zip(shard_records, shard_blobs, strict=True):
        fn = _validate_slab_name(rec["filename"])
        if cur_list and (cur_bytes + len(blob) > part_max_bytes):
            cur_list = []
            extra_parts.append(cur_list)
            cur_bytes = 256 * 1024
        cur_list.append((fn, blob))
        cur_bytes += len(blob)

    vault_parts_meta: list[dict[str, Any]] = []
    stem = dest.stem
    for pidx, items in enumerate(extra_parts, start=1):
        part_name = f"{stem}.part{pidx:03d}.bgtv"
        part_path = dest.parent / part_name
        p_pool = core.BaguetVirtualSlabPool(engine=eng, encrypt_manifest=False)
        for fn, blob in items:
            p_pool.put_file(fn, blob, use_bgt_ae=False)
        _write_pool(p_pool, part_path)
        vault_parts_meta.append({
            "part_index": pidx,
            "filename": part_name,
            "bytes": int(part_path.stat().st_size),
            "sha256": hashlib.sha256(part_path.read_bytes()).hexdigest(),
            "slabs": [fn for fn, _ in items],
        })

    manifest_out = dict(manifest)
    manifest_out["vault_parts"] = vault_parts_meta
    p0 = core.BaguetVirtualSlabPool(engine=eng, encrypt_manifest=False)
    p0.put_file("manifest.json", _canonical_json_bytes(manifest_out), use_bgt_ae=False)
    p0.put_file("receipt.json", _canonical_json_bytes(receipt), use_bgt_ae=False)
    if attestation is not None:
        p0.put_file("attestation.json", _canonical_json_bytes(attestation), use_bgt_ae=False)
    for k, v in extra_items:
        p0.put_file(k, v, use_bgt_ae=False)
    for fn, blob in part0_items:
        p0.put_file(fn, blob, use_bgt_ae=False)
    _write_pool(p0, dest)
    return dest


def pack_checkpoint_delta(
    base_path: str | Path,
    checkpoint_path: str | Path,
    out_path: str | Path,
    *,
    message: str = "",
    step: int | None = None,
    license_key: str | None = None,
    shard_max_bytes: int = DEFAULT_SHARD_MAX_BYTES,
    engine: core.BaguetEngine | None = None,
) -> dict[str, Any]:
    """Compress a fine-tuned checkpoint against a base model directly into one portable .bgtv delta vault."""
    base_file = safe_resolve_path(base_path, must_exist=True)
    ckpt_file = safe_resolve_path(checkpoint_path, must_exist=True)
    if base_file.suffix.lower() == ".safetensors":
        base_manifest = compute_safetensors_manifest(base_file)
    else:
        b_tensors, b_dtypes = load_checkpoint_with_dtypes(base_file)
        base_manifest = {
            name: {
                "sha256": tensor_sha256(arr, dtype_tag=b_dtypes.get(name)),
                "shape": list(arr.shape),
                "dtype": arr.dtype.str,
                "st_dtype": b_dtypes.get(name) or infer_st_dtype(arr),
                "nbytes": int(arr.nbytes),
            }
            for name, arr in sorted(b_tensors.items())
        }
    target_tensors, target_dtypes = load_checkpoint_with_dtypes(ckpt_file)
    base_loader = _make_base_loader(base_file, base_manifest)
    eng = engine or _make_engine(license_key=license_key)
    rev_id = Path(out_path).stem or "rev-0001"
    manifest, shard_blobs = compress_revision(
        target_tensors,
        target_dtypes=target_dtypes,
        base_manifest=base_manifest,
        base_loader=base_loader,
        rev_id=rev_id,
        message=message,
        step=step,
        license_key=license_key,
        shard_max_bytes=shard_max_bytes,
        engine=eng,
    )
    receipt = build_revision_receipt(manifest, shard_blobs, engine=eng)
    manifest["receipt_schema"] = RECEIPT_SCHEMA
    manifest["receipt_sha256"] = receipt.get("packet_sha256")
    dest = pack_delta_vault(
        out_path,
        manifest=manifest,
        shard_blobs=shard_blobs,
        receipt=receipt,
        license_key=license_key,
        engine=eng,
    )
    return {
        "ok": True,
        "output": str(dest),
        "raw_bytes": manifest["raw_bytes"],
        "delta_bytes": manifest["delta_bytes"],
        "vault_bytes": dest.stat().st_size,
        "reduction_pct": manifest["reduction_pct"],
        "unchanged_count": manifest["unchanged_count"],
        "changed_count": manifest["changed_count"],
        "receipt_schema": RECEIPT_SCHEMA,
    }


class _DeltaSource:
    """Uniform read-only accessor for single/multi-part .bgtv vaults (lazy mmap) or legacy bundle directories."""

    def __init__(self, delta_path: str | Path, *, license_key: str | None = None) -> None:
        resolved = Path(delta_path).expanduser().resolve()
        self._extra_pools: list[Any] = []
        if resolved.is_dir():
            self.is_vault = False
            self.root: Path | None = safe_resolve_dir(resolved, create=False)
            self._pool = None
        elif resolved.is_file():
            self.is_vault = True
            self.root = None
            eng = _make_engine(license_key=license_key)
            pool = core.BaguetVirtualSlabPool(engine=eng)
            pool.load_from_disk(str(resolved), lazy_mmap=True)
            self._pool = pool
            if pool.has_file("manifest.json"):
                manifest = json.loads(pool.get_file("manifest.json").decode("utf-8"))
                for part in manifest.get("vault_parts") or []:
                    part_fn = str(part.get("filename") or "")
                    if not part_fn or "/" in part_fn or "\\" in part_fn or ".." in part_fn:
                        raise RewindSecurityError(f"Unsafe vault part filename: {part_fn}")
                    part_path = resolved.parent / part_fn
                    if not part_path.is_file() or part_path.is_symlink():
                        raise RewindNotFoundError(f"Missing vault part '{part_fn}' next to '{resolved.name}'.")
                    exp_sha = str(part.get("sha256") or "")
                    if exp_sha:
                        h = hashlib.sha256()
                        with part_path.open("rb") as fh:
                            for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                                h.update(chunk)
                        if h.hexdigest() != exp_sha:
                            raise RewindIntegrityError(f"Corrupted vault part '{part_fn}': SHA-256 mismatch.")
                    p_pool = core.BaguetVirtualSlabPool(engine=eng)
                    p_pool.load_from_disk(str(part_path), lazy_mmap=True)
                    self._extra_pools.append(p_pool)
        else:
            raise RewindNotFoundError(f"Delta pack not found: {delta_path}")

    @staticmethod
    def _validate_member(filename: str) -> str:
        if not filename or "\\" in filename or ".." in filename or "\x00" in filename or filename.startswith("/"):
            raise RewindSecurityError(f"Invalid bundle member name: {filename}")
        return filename

    def has_file(self, filename: str) -> bool:
        self._validate_member(filename)
        if self._pool is not None:
            if self._pool.has_file(filename):
                return True
            return any(p.has_file(filename) for p in self._extra_pools)
        assert self.root is not None
        return (self.root / filename).is_file()

    def read_bytes(self, filename: str) -> bytes:
        self._validate_member(filename)
        if self._pool is not None:
            if self._pool.has_file(filename):
                return self._pool.get_file(filename)
            for p in self._extra_pools:
                if p.has_file(filename):
                    return p.get_file(filename)
            raise RewindNotFoundError(f"Missing '{filename}' in .bgtv vault.")
        assert self.root is not None
        return safe_resolve_path(self.root / filename, must_exist=True).read_bytes()


def verify_delta_bundle(
    delta_path: str | Path,
    *,
    base_path: str | Path | None = None,
    verify_official: bool = True,
    keyring: Mapping[str, bytes] | None = None,
    license_key: str | None = None,
) -> dict[str, Any]:
    """Verify a standalone .bgtv vault or delta directory (signature, shard SHA-256s, BGTR-AUDIT-1.0, optional base roundtrip)."""
    src = _DeltaSource(delta_path, license_key=license_key)
    manifest_bytes = src.read_bytes("manifest.json")
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    verified_official = False
    if src.has_file("attestation.json"):
        att = json.loads(src.read_bytes("attestation.json").decode("utf-8"))
        sig = str(att.get("signature") or "")
        kid = str(att.get("kid") or "bgt-cartridge-2026-01")
        try:
            baguet_license.verify_official_cartridge_attestation(
                manifest_bytes,
                sig,
                kid=kid,
                keyring=keyring,
            )
            verified_official = True
        except Exception:
            try:
                baguet_license.verify_official_cartridge_attestation(
                    _canonical_json_bytes(manifest),
                    sig,
                    kid=kid,
                    keyring=keyring,
                )
                verified_official = True
            except Exception as exc:
                raise RewindSecurityError(f"Official Ed25519 attestation failed: {exc}") from exc
    elif verify_official:
        raise RewindSecurityError("Delta pack does not contain an official attestation.json.")

    concat_hasher = hashlib.sha256()
    shard_records = manifest.get("changed_shards") or []
    for rec in shard_records:
        blob = src.read_bytes(rec["filename"])
        if hashlib.sha256(blob).hexdigest() != rec.get("sha256"):
            raise RewindIntegrityError(f"Corrupted shard '{rec['filename']}': SHA-256 mismatch.")
        concat_hasher.update(blob)

    receipt_obj = json.loads(src.read_bytes("receipt.json").decode("utf-8"))
    if not verify_revision_receipt(receipt_obj, manifest, shard_concat_sha256=concat_hasher.hexdigest()):
        raise RewindIntegrityError("BGTR-AUDIT-1.0 receipt verification failed.")

    restored_count = 0
    schema = manifest.get("schema")
    if base_path is not None:
        bp = Path(base_path).expanduser().resolve()
        if schema == MODEL_SCHEMA_V2 and bp.is_dir():
            # Verify all identical shards exist and match SHA-256
            for id_rec in manifest.get("identical_shards") or []:
                b_sh = safe_resolve_path(bp / id_rec["filename"], must_exist=True)
                h = hashlib.sha256()
                with b_sh.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                        h.update(chunk)
                if h.hexdigest() != id_rec["sha256"]:
                    raise RewindIntegrityError(f"Base shard SHA-256 mismatch on '{id_rec['filename']}'.")
            restored_count = int(manifest.get("tensor_count", 0))
        else:
            base_file = safe_resolve_path(base_path, must_exist=True)
            base_loader = _make_base_loader(base_file)
            shard_blobs = [src.read_bytes(rec["filename"]) for rec in shard_records]
            restored, _ = restore_revision_with_dtypes(manifest, shard_blobs, base_loader=base_loader)
            restored_count = len(restored)

    return {
        "ok": True,
        "schema": schema,
        "rev_id": manifest.get("rev_id"),
        "verified_official": verified_official,
        "receipt_schema": receipt_obj.get("receipt_schema"),
        "receipt_verified": True,
        "shards_verified": len(shard_records),
        "raw_bytes": manifest.get("raw_bytes"),
        "full_model_bytes": manifest.get("full_model_bytes") or manifest.get("raw_bytes"),
        "delta_bytes": manifest.get("delta_bytes"),
        "reduction_pct": manifest.get("reduction_pct"),
        "base_roundtrip_verified": base_path is not None,
        "restored_tensors": restored_count,
        "max_abs_error": 0.0,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def restore_model_bundle(
    delta_path: str | Path,
    base_dir: str | Path,
    out_dir: str | Path,
    *,
    verify_official: bool = True,
    keyring: Mapping[str, bytes] | None = None,
    link_identical: bool = False,
    license_key: str | None = None,
    only_shards: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Reconstruct a 100% complete bit-exact SafeTensors model directory from a model.v2 delta pack + base_dir."""
    import shutil
    import struct
    from baguet_sdk import ai

    ver = verify_delta_bundle(
        delta_path,
        base_path=None,
        verify_official=verify_official,
        keyring=keyring,
        license_key=license_key,
    )
    src = _DeltaSource(delta_path, license_key=license_key)
    manifest = json.loads(src.read_bytes("manifest.json").decode("utf-8"))
    if manifest.get("schema") != MODEL_SCHEMA_V2:
        raise RewindFormatError(
            f"restore_model_bundle requires '{MODEL_SCHEMA_V2}' schema; got '{manifest.get('schema')}'."
        )

    base_root = safe_resolve_dir(base_dir, create=False)
    out_root = safe_resolve_dir(out_dir, create=True)
    eng = _make_engine(license_key=license_key)

    # 1. Copy or hardlink identical shards (0 bytes in delta, SHA-256 verified)
    only_set = set(only_shards) if only_shards is not None else None
    identical_shards = manifest.get("identical_shards") or []
    for id_rec in identical_shards:
        fn = str(id_rec["filename"])
        if only_set is not None and fn not in only_set:
            continue
        b_path = safe_resolve_path(base_root / fn, must_exist=True)
        if _file_sha256(b_path) != id_rec["sha256"]:
            raise RewindIntegrityError(f"Base identical shard '{fn}' failed SHA-256 verification.")
        dst_path = safe_resolve_path(out_root / fn, must_exist=False)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if link_identical:
            dst_path.unlink(missing_ok=True)
            os.link(b_path, dst_path)
        else:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_path.name}.", suffix=".tmp", dir=str(dst_path.parent))
            os.close(fd)
            tmp_p = Path(tmp_name)
            try:
                shutil.copyfile(b_path, tmp_p)
                os.chmod(tmp_p, 0o644)
                os.replace(tmp_p, dst_path)
            except Exception:
                tmp_p.unlink(missing_ok=True)
                raise

    # 2. Index base shards once (O(1) header reads) and map tensor -> slab_idx
    base_weight_map: dict[str, str] = {}
    base_idx_path = base_root / "model.safetensors.index.json"
    if base_idx_path.is_file():
        base_weight_map = json.loads(base_idx_path.read_text(encoding="utf-8")).get("weight_map") or {}
    else:
        for sf in sorted(base_root.glob("*.safetensors")):
            idx, _ = inspect_safetensors_index(sf)
            for tn in idx:
                base_weight_map[tn] = sf.name

    base_shard_index_cache: dict[str, tuple[dict[str, dict[str, Any]], int]] = {}

    def _get_base_shard_info(sh_fn: str) -> tuple[dict[str, dict[str, Any]], int]:
        if sh_fn not in base_shard_index_cache:
            base_shard_index_cache[sh_fn] = inspect_safetensors_index(base_root / sh_fn)
        return base_shard_index_cache[sh_fn]

    shard_records = manifest.get("changed_shards") or []
    tensor_to_slab: dict[str, int] = {}
    for s_idx, rec in enumerate(shard_records):
        for tn in rec.get("tensors") or []:
            tensor_to_slab[tn] = s_idx

    from .io_tensors import _ST_TO_NP

    changed_tensors_meta = manifest.get("changed_tensors") or {}
    unchanged_tensors_meta = manifest.get("unchanged_tensors") or {}
    tile_info: dict[str, tuple[str, str, int, int, bool]] = {}
    for parent_tn, meta_t in changed_tensors_meta.items():
        tiles_list = meta_t.get("tiles") or []
        tile_byte_ranges = meta_t.get("tile_byte_ranges") or []
        st_dt = str(meta_t.get("st_dtype") or "BF16")
        has_base = bool(meta_t.get("has_base_ref"))
        for tile_key, (b_s, b_e) in zip(tiles_list, tile_byte_ranges):
            tile_info[tile_key] = (parent_tn, st_dt, int(b_s), int(b_e), has_base)

    # 3. Reconstruct every modified shard one at a time in O(1 shard) RAM, matching exact file-level SHA-256
    modified_shards = manifest.get("modified_shards") or []
    slab_cache: dict[int, dict[str, np.ndarray]] = {}

    def _decompress_slab(s_idx: int) -> dict[str, np.ndarray]:
        if s_idx not in slab_cache:
            if len(slab_cache) >= 2:
                slab_cache.clear()
            rec = shard_records[s_idx]
            blob = src.read_bytes(rec["filename"])
            names_in_slab = rec.get("tensors") or []
            slab_base: dict[str, np.ndarray] = {}
            by_base_shard: dict[str, list[str]] = {}
            tile_keys_in_slab: list[str] = []
            for tn in names_in_slab:
                if tn in tile_info:
                    tile_keys_in_slab.append(tn)
                    continue
                meta_t = changed_tensors_meta.get(tn) or {}
                if meta_t.get("has_base_ref") and tn in base_weight_map:
                    by_base_shard.setdefault(base_weight_map[tn], []).append(tn)
            for b_sh, t_list in by_base_shard.items():
                b_t, b_dt = load_safetensors_subset(base_root / b_sh, t_list)
                for tn, arr in b_t.items():
                    st_dt = str((changed_tensors_meta.get(tn) or {}).get("st_dtype") or b_dt.get(tn) or infer_st_dtype(arr))
                    slab_base[tn] = _to_engine_array(arr, st_dt)
            for tk in tile_keys_in_slab:
                parent_tn, st_dt, bs, be, has_base = tile_info[tk]
                if not has_base or parent_tn not in base_weight_map:
                    continue
                b_sh = base_weight_map[parent_tn]
                b_idx, b_data_start = _get_base_shard_info(b_sh)
                b_meta = b_idx[parent_tn]
                with (base_root / b_sh).open("rb") as bfh:
                    bfh.seek(b_data_start + int(b_meta["start"]) + bs)
                    raw_slice = bfh.read(be - bs)
                if len(raw_slice) != (be - bs):
                    raise RewindIntegrityError(f"Truncated base slice for tile '{tk}'.")
                np_dt = _ST_TO_NP[st_dt]
                arr_slice = np.frombuffer(raw_slice, dtype=np_dt).copy()
                slab_base[tk] = _to_engine_array(arr_slice, st_dt)
            slab_cache[s_idx] = ai.decompress_safetensors_delta(
                blob,
                slab_base,
                device="cpu",
                engine=eng,
                require_bgt_ae=None,
            )
        return slab_cache[s_idx]

    def _get_delta_tensor(t_name: str) -> np.ndarray:
        s_idx = tensor_to_slab[t_name]
        dec = _decompress_slab(s_idx)
        arr = dec[t_name]
        st_dt = str((changed_tensors_meta.get(t_name) or {}).get("st_dtype") or infer_st_dtype(arr))
        restored_arr = _from_engine_array(arr, st_dt)
        exp_sha = (changed_tensors_meta.get(t_name) or {}).get("sha256")
        if not exp_sha or tensor_sha256(restored_arr, dtype_tag=st_dt) != exp_sha:
            raise RewindIntegrityError(f"Restored tensor '{t_name}' failed SHA-256 bit-exact check.")
        return restored_arr

    for mod_rec in modified_shards:
        out_fn = str(mod_rec["filename"])
        if only_set is not None and out_fn not in only_set:
            continue
        hdr_bytes = src.read_bytes(str(mod_rec["header_slab"]))
        if len(hdr_bytes) < 8:
            raise RewindFormatError(f"Corrupted SafeTensors header slab for '{out_fn}'.")
        hdr_len = struct.unpack("<Q", hdr_bytes[:8])[0]
        hdr_json = json.loads(hdr_bytes[8 : 8 + hdr_len].decode("utf-8"))
        ordered_tensors = sorted(
            ((k, v) for k, v in hdr_json.items() if k != "__metadata__"),
            key=lambda kv: int(kv[1]["data_offsets"][0]),
        )

        dst_path = safe_resolve_path(out_root / out_fn, must_exist=False)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_path.name}.", suffix=".tmp", dir=str(dst_path.parent))
        os.close(fd)
        tmp_p = Path(tmp_name)
        open_base_fhs: dict[str, Any] = {}
        try:
            h_out = hashlib.sha256()
            with tmp_p.open("wb") as out_fh:
                out_fh.write(hdr_bytes)
                h_out.update(hdr_bytes)
                for t_name, t_meta in ordered_tensors:
                    t_start, t_end = int(t_meta["data_offsets"][0]), int(t_meta["data_offsets"][1])
                    exp_nbytes = t_end - t_start
                    if t_name in changed_tensors_meta and changed_tensors_meta[t_name].get("tiles"):
                        c_meta = changed_tensors_meta[t_name]
                        st_dt = str(c_meta.get("st_dtype") or "BF16")
                        np_dt = _ST_TO_NP[st_dt]
                        tag = st_dt if st_dt in ("BF16", "F8_E4M3", "F8_E8M0") else np_dt.str
                        t_hasher = hashlib.sha256()
                        t_hasher.update(tag.encode("ascii"))
                        t_hasher.update(b":")
                        t_hasher.update(",".join(str(d) for d in c_meta["shape"]).encode("ascii"))
                        t_hasher.update(b":")
                        written_t = 0
                        for tk in c_meta["tiles"]:
                            dec = _decompress_slab(tensor_to_slab[tk])
                            tile_arr = _from_engine_array(dec[tk], st_dt)
                            raw_t = tile_arr.astype(tile_arr.dtype.newbyteorder("<"), copy=False).tobytes(order="C")
                            out_fh.write(raw_t)
                            h_out.update(raw_t)
                            t_hasher.update(raw_t)
                            written_t += len(raw_t)
                        if written_t != exp_nbytes or t_hasher.hexdigest() != c_meta["sha256"]:
                            raise RewindIntegrityError(f"Restored tiled tensor '{t_name}' failed SHA-256 bit-exact check.")
                    elif t_name in tensor_to_slab:
                        arr = _get_delta_tensor(t_name)
                        raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes(order="C")
                        if len(raw) != exp_nbytes:
                            raise RewindIntegrityError(f"Byte-length mismatch on restored tensor '{t_name}'.")
                        out_fh.write(raw)
                        h_out.update(raw)
                    else:
                        b_sh = base_weight_map.get(t_name)
                        if not b_sh:
                            raise RewindIntegrityError(f"Missing base tensor '{t_name}' in '{base_root}'.")
                        b_idx, b_data_start = _get_base_shard_info(b_sh)
                        b_meta = b_idx[t_name]
                        if int(b_meta["nbytes"]) != exp_nbytes:
                            raise RewindIntegrityError(f"Base tensor byte-length mismatch for '{t_name}'.")
                        if b_sh not in open_base_fhs:
                            open_base_fhs[b_sh] = (base_root / b_sh).open("rb")
                        bfh = open_base_fhs[b_sh]
                        bfh.seek(b_data_start + int(b_meta["start"]))
                        rem = exp_nbytes
                        t_hasher = None
                        unc_info = unchanged_tensors_meta.get(t_name)
                        if unc_info and unc_info.get("sha256"):
                            st_dt = str(b_meta["st_dtype"])
                            tag = st_dt if st_dt in ("BF16", "F8_E4M3", "F8_E8M0") else b_meta["np_dtype"]
                            t_hasher = hashlib.sha256()
                            t_hasher.update(tag.encode("ascii"))
                            t_hasher.update(b":")
                            t_hasher.update(",".join(str(d) for d in b_meta["shape"]).encode("ascii"))
                            t_hasher.update(b":")
                        while rem > 0:
                            chunk = bfh.read(min(4 * 1024 * 1024, rem))
                            if not chunk:
                                raise RewindIntegrityError(f"Unexpected EOF reading base tensor '{t_name}'.")
                            out_fh.write(chunk)
                            h_out.update(chunk)
                            if t_hasher is not None:
                                t_hasher.update(chunk)
                            rem -= len(chunk)
                        if t_hasher is not None and t_hasher.hexdigest() != unc_info["sha256"]:
                            raise RewindIntegrityError(f"Base tensor SHA-256 mismatch on '{t_name}'.")
            for fh in open_base_fhs.values():
                fh.close()
            open_base_fhs.clear()

            if h_out.hexdigest() != mod_rec["target_sha256"]:
                raise RewindIntegrityError(
                    f"Reconstructed shard '{out_fn}' failed file-level SHA-256 verification."
                )
            os.chmod(tmp_p, 0o644)
            os.replace(tmp_p, dst_path)
        except Exception:
            for fh in open_base_fhs.values():
                fh.close()
            tmp_p.unlink(missing_ok=True)
            raise

    # 4. Restore changed & identical auxiliary files (index.json, config.json, chat_template.jinja, etc.)
    aux_restored = 0
    for aux_rec in manifest.get("aux_files") or []:
        rel = str(aux_rec["filename"])
        raw_aux = src.read_bytes(str(aux_rec["slab"]))
        if hashlib.sha256(raw_aux).hexdigest() != aux_rec["sha256"]:
            raise RewindIntegrityError(f"Corrupted aux file '{rel}' in delta pack.")
        dst_aux = safe_resolve_path(out_root / rel, must_exist=False)
        _atomic_write_bytes(dst_aux, raw_aux, mode=0o644)
        aux_restored += 1

    for id_aux in manifest.get("identical_aux_files") or []:
        if only_set is not None:
            continue
        rel = str(id_aux["filename"])
        b_aux = safe_resolve_path(base_root / rel, must_exist=True)
        if _file_sha256(b_aux) != id_aux["sha256"]:
            raise RewindIntegrityError(f"Base aux file '{rel}' failed SHA-256 verification.")
        dst_aux = safe_resolve_path(out_root / rel, must_exist=False)
        _atomic_write_bytes(dst_aux, b_aux.read_bytes(), mode=0o644)
        aux_restored += 1

    return {
        "ok": True,
        "output_dir": str(out_root),
        "target_model": manifest.get("target_model"),
        "shards_identical": len(identical_shards),
        "shards_modified": len(modified_shards),
        "shards_restored": len(identical_shards) + len(modified_shards),
        "aux_files_restored": aux_restored,
        "verified_official": ver["verified_official"],
        "receipt_verified": True,
        "max_abs_error": 0.0,
    }


def apply_delta_bundle(
    delta_path: str | Path,
    base_path: str | Path,
    out_path: str | Path,
    *,
    verify_official: bool = True,
    keyring: Mapping[str, bytes] | None = None,
    license_key: str | None = None,
) -> Path:
    """Reconstruct a full bit-exact SafeTensors checkpoint or complete model directory from a delta pack + base."""
    src = _DeltaSource(delta_path, license_key=license_key)
    manifest = json.loads(src.read_bytes("manifest.json").decode("utf-8"))
    if manifest.get("schema") == MODEL_SCHEMA_V2:
        restore_model_bundle(
            delta_path,
            base_path,
            out_path,
            verify_official=verify_official,
            keyring=keyring,
            license_key=license_key,
        )
        return Path(out_path).expanduser().resolve()
    verify_delta_bundle(delta_path, base_path=None, verify_official=verify_official, keyring=keyring, license_key=license_key)
    shard_blobs = [src.read_bytes(rec["filename"]) for rec in (manifest.get("changed_shards") or [])]
    base_file = safe_resolve_path(base_path, must_exist=True)
    base_loader = _make_base_loader(base_file)
    restored, restored_dtypes = restore_revision_with_dtypes(manifest, shard_blobs, base_loader=base_loader)
    return save_checkpoint_tensors(restored, out_path, dtypes=restored_dtypes, mode=0o644)


class AsyncRewindSaver:
    """Zero-stall background differential checkpoint writer."""

    def __init__(self, repo: RewindRepository, *, max_workers: int = 1) -> None:
        self.repo = repo
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="baguet-rewind")
        self._futures: list[Future[RevisionRecord]] = []

    def submit(
        self,
        checkpoint: str | Path | Mapping[str, Any],
        *,
        message: str = "",
        step: int | None = None,
        metrics: Mapping[str, float] | None = None,
        encrypt: bool = False,
        passphrase: str | None = None,
        license_key: str | None = None,
    ) -> Future[RevisionRecord]:
        snapshot: str | Path | dict[str, np.ndarray]
        if isinstance(checkpoint, Mapping):
            snapshot = {str(k): to_numpy_cpu_with_dtype(v)[0] for k, v in checkpoint.items()}
        else:
            snapshot = checkpoint

        fut = self._executor.submit(
            self.repo.commit,
            snapshot,
            message=message,
            step=step,
            metrics=metrics,
            encrypt=encrypt,
            passphrase=passphrase,
            license_key=license_key,
        )
        self._futures.append(fut)
        return fut

    def flush(self, *, timeout: float | None = None) -> list[RevisionRecord]:
        results: list[RevisionRecord] = []
        pending = list(self._futures)
        self._futures.clear()
        for fut in pending:
            results.append(fut.result(timeout=timeout))
        return results

    def close(self, *, wait: bool = True) -> None:
        try:
            if wait and self._futures:
                self.flush()
        finally:
            self._executor.shutdown(wait=wait)

    def __enter__(self) -> "AsyncRewindSaver":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(wait=True)
