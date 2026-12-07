"""Git-native .rewind/ differential checkpoint repository and zero-stall async writer."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .delta import DEFAULT_SHARD_MAX_BYTES, compress_revision, diff_revisions, restore_revision
from .errors import RewindFormatError, RewindIntegrityError, RewindNotFoundError, RewindSecurityError
from .io_tensors import (
    load_checkpoint_tensors,
    safe_resolve_dir,
    safe_resolve_path,
    save_checkpoint_tensors,
    tensor_sha256,
    to_numpy_cpu,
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
        base_tensors = load_checkpoint_tensors(base_file)
        base_manifest = {
            name: {
                "sha256": tensor_sha256(arr),
                "shape": list(arr.shape),
                "dtype": arr.dtype.str,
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

    def _load_base_tensors(self, base_path: str | Path | None = None) -> dict[str, np.ndarray]:
        cfg = self._require_initialized()
        target_base = safe_resolve_path(base_path or cfg["base_path"], must_exist=True)
        tensors = load_checkpoint_tensors(target_base)
        expected = (json.loads(self.base_manifest_path.read_text(encoding="utf-8"))).get("tensors") or {}
        for name, info in expected.items():
            if name not in tensors or tensor_sha256(tensors[name]) != info.get("sha256"):
                raise RewindIntegrityError(f"Base model verification failed on tensor '{name}'.")
        return tensors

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
    ) -> RevisionRecord:
        if isinstance(checkpoint, Mapping):
            target_tensors = {str(k): to_numpy_cpu(v) for k, v in checkpoint.items()}
        else:
            target_tensors = load_checkpoint_tensors(checkpoint)

        with self._lock:
            base_tensors = self._load_base_tensors(base_path)
            index = json.loads(self.index_path.read_text(encoding="utf-8"))
            revs = list(index.get("revisions") or [])
            rev_id = f"rev-{len(revs) + 1:04d}"

            manifest, shard_blobs = compress_revision(
                target_tensors,
                base_tensors,
                rev_id=rev_id,
                message=message,
                step=step,
                metrics=metrics,
                encrypt=encrypt,
                passphrase=passphrase,
                license_key=license_key,
                shard_max_bytes=shard_max_bytes,
            )

            file_mode = 0o600 if encrypt else 0o644
            for rec, blob in zip(manifest["changed_shards"], shard_blobs, strict=True):
                shard_path = self.shards_dir / rec["filename"]
                _atomic_write_bytes(shard_path, blob, mode=file_mode)

            rev_path = self.revisions_dir / f"{rev_id}.json"
            _atomic_write_json(rev_path, manifest, mode=file_mode)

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
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        manifest = self._load_revision_manifest(rev_id)
        base_tensors = self._load_base_tensors(base_path)
        shard_blobs: list[bytes] = []
        for rec in manifest.get("changed_shards") or []:
            shard_path = safe_resolve_path(self.shards_dir / rec["filename"], must_exist=True)
            shard_blobs.append(shard_path.read_bytes())
        restored = restore_revision(
            manifest,
            shard_blobs,
            base_tensors,
            passphrase=passphrase,
            license_key=license_key,
        )
        return manifest, restored

    def checkout(
        self,
        rev_id: str,
        out_path: str | Path,
        *,
        base_path: str | Path | None = None,
        passphrase: str | None = None,
        license_key: str | None = None,
    ) -> Path:
        manifest, restored = self._restore_tensors(
            rev_id,
            base_path=base_path,
            passphrase=passphrase,
            license_key=license_key,
        )
        mode = 0o600 if manifest.get("encrypted") else 0o644
        return save_checkpoint_tensors(restored, out_path, mode=mode)

    def verify(
        self,
        rev_id: str,
        *,
        base_path: str | Path | None = None,
        passphrase: str | None = None,
        license_key: str | None = None,
    ) -> dict[str, Any]:
        manifest, restored = self._restore_tensors(
            rev_id,
            base_path=base_path,
            passphrase=passphrase,
            license_key=license_key,
        )
        return {
            "ok": True,
            "rev_id": rev_id,
            "verified_tensors": len(restored),
            "raw_bytes": manifest["raw_bytes"],
            "delta_bytes": manifest["delta_bytes"],
            "reduction_pct": manifest["reduction_pct"],
            "bit_exact": True,
        }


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
        # Copy tensors to CPU immediately so caller/GPU training never blocks or sees mutated buffers
        snapshot: str | Path | dict[str, np.ndarray]
        if isinstance(checkpoint, Mapping):
            snapshot = {str(k): to_numpy_cpu(v) for k, v in checkpoint.items()}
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
