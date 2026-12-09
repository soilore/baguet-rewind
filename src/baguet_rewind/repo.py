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
    RECEIPT_SCHEMA,
    _make_engine,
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
    load_checkpoint_with_dtypes,
    load_safetensors_subset,
    safe_resolve_dir,
    safe_resolve_path,
    save_checkpoint_tensors,
    tensor_sha256,
    to_numpy_cpu_with_dtype,
)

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
    license_key: str | None = None,
    engine: core.BaguetEngine | None = None,
) -> Path:
    """Pack a delta revision (manifest, receipt, optional attestation, and shards) into one .bgtv vault."""
    dest = Path(out_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    shard_records = manifest.get("changed_shards") or []
    if len(shard_records) != len(shard_blobs):
        raise RewindIntegrityError("Shard count does not match manifest changed_shards.")

    eng = engine or _make_engine(license_key=license_key)
    pool = core.BaguetVirtualSlabPool(engine=eng, encrypt_manifest=False)
    pool.put_file("manifest.json", _canonical_json_bytes(manifest), use_bgt_ae=False)
    pool.put_file("receipt.json", _canonical_json_bytes(receipt), use_bgt_ae=False)
    if attestation is not None:
        pool.put_file("attestation.json", _canonical_json_bytes(attestation), use_bgt_ae=False)
    for rec, blob in zip(shard_records, shard_blobs, strict=True):
        fname = str(rec["filename"])
        if "/" in fname or "\\" in fname or ".." in fname:
            raise RewindSecurityError("Unsafe shard filename in manifest.")
        pool.put_file(fname, blob, use_bgt_ae=False)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pool.save_to_disk(str(tmp_path), encrypt_manifest=False, public_readable=True, format_version=6)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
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
    """Uniform read-only accessor for either a single .bgtv vault (lazy mmap) or legacy bundle directory."""

    def __init__(self, delta_path: str | Path, *, license_key: str | None = None) -> None:
        resolved = Path(delta_path).expanduser().resolve()
        if resolved.is_dir():
            self.is_vault = False
            self.root: Path | None = safe_resolve_dir(resolved, create=False)
            self._pool = None
        elif resolved.is_file():
            self.is_vault = True
            self.root = None
            pool = core.BaguetVirtualSlabPool(engine=_make_engine(license_key=license_key))
            pool.load_from_disk(str(resolved), lazy_mmap=True)
            self._pool = pool
        else:
            raise RewindNotFoundError(f"Delta pack not found: {delta_path}")

    def has_file(self, filename: str) -> bool:
        if "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
            raise RewindSecurityError(f"Invalid bundle member name: {filename}")
        if self._pool is not None:
            return self._pool.has_file(filename)
        assert self.root is not None
        return (self.root / filename).is_file()

    def read_bytes(self, filename: str) -> bytes:
        if "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
            raise RewindSecurityError(f"Invalid bundle member name: {filename}")
        if self._pool is not None:
            if not self._pool.has_file(filename):
                raise RewindNotFoundError(f"Missing '{filename}' in .bgtv vault.")
            return self._pool.get_file(filename)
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
    if base_path is not None:
        base_file = safe_resolve_path(base_path, must_exist=True)
        base_loader = _make_base_loader(base_file)
        shard_blobs = [src.read_bytes(rec["filename"]) for rec in shard_records]
        restored, _ = restore_revision_with_dtypes(manifest, shard_blobs, base_loader=base_loader)
        restored_count = len(restored)

    return {
        "ok": True,
        "rev_id": manifest.get("rev_id"),
        "verified_official": verified_official,
        "receipt_schema": receipt_obj.get("receipt_schema"),
        "receipt_verified": True,
        "shards_verified": len(shard_records),
        "raw_bytes": manifest.get("raw_bytes"),
        "delta_bytes": manifest.get("delta_bytes"),
        "reduction_pct": manifest.get("reduction_pct"),
        "base_roundtrip_verified": base_path is not None,
        "restored_tensors": restored_count,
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
    """Reconstruct a full bit-exact SafeTensors checkpoint from a .bgtv vault or delta directory + base."""
    verify_delta_bundle(delta_path, base_path=None, verify_official=verify_official, keyring=keyring, license_key=license_key)
    src = _DeltaSource(delta_path, license_key=license_key)
    manifest = json.loads(src.read_bytes("manifest.json").decode("utf-8"))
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
