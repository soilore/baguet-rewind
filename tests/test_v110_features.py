from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from baguet_rewind.delta import compress_revision
from baguet_rewind.errors import RewindIntegrityError, RewindSecurityError, RewindTierLimitError
from baguet_rewind.io_tensors import (
    inspect_safetensors_header,
    load_checkpoint_with_dtypes,
    save_checkpoint_tensors,
    tensor_sha256,
)
from baguet_rewind.repo import RewindRepository, apply_delta_bundle, verify_delta_bundle


def test_native_bf16_roundtrip_and_receipt(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base_u16 = rng.integers(0x3800, 0x3F00, size=(64, 64), dtype=np.uint16)
    ft_u16 = base_u16.copy()
    ft_u16[:8, :8] ^= np.uint16(0x0003)

    base_path = tmp_path / "base_bf16.safetensors"
    ft_path = tmp_path / "ft_bf16.safetensors"
    out_path = tmp_path / "restored_bf16.safetensors"

    save_checkpoint_tensors(
        {"w_frozen": base_u16, "w_attn": base_u16},
        base_path,
        dtypes={"w_frozen": "BF16", "w_attn": "BF16"},
    )
    save_checkpoint_tensors(
        {"w_frozen": base_u16, "w_attn": ft_u16},
        ft_path,
        dtypes={"w_frozen": "BF16", "w_attn": "BF16"},
    )

    repo = RewindRepository(tmp_path / "repo")
    repo.init(base_path)
    rec = repo.commit(ft_path, message="bf16-step-1", step=1)
    assert rec.unchanged_count == 1
    assert rec.changed_count == 1

    ver = repo.verify(rec.rev_id)
    assert ver["ok"] is True
    assert ver["receipt_schema"] == "BGTR-AUDIT-1.0"
    assert ver["receipt_verified"] is True
    assert ver["max_abs_error"] == 0.0

    repo.checkout(rec.rev_id, out_path)
    hdr = inspect_safetensors_header(out_path)
    assert hdr["w_attn"]["dtype"] == "BF16"
    restored, r_dtypes = load_checkpoint_with_dtypes(out_path)
    assert r_dtypes["w_attn"] == "BF16"
    assert tensor_sha256(restored["w_attn"], dtype_tag="BF16") == tensor_sha256(ft_u16, dtype_tag="BF16")


def test_community_tier_limit_enforced_across_changed_tensors(tmp_path: Path) -> None:
    from baguet_sdk import core

    eng = core.BaguetEngine()
    eng._ai_sandbox_max_bytes = 1024

    base = {"a": np.zeros((32, 32), dtype=np.float16), "b": np.zeros((32, 32), dtype=np.float16)}
    ft = {"a": np.ones((32, 32), dtype=np.float16), "b": np.ones((32, 32), dtype=np.float16)}
    with pytest.raises(RewindTierLimitError):
        compress_revision(ft, base, rev_id="rev-0001", engine=eng)


def test_verify_and_apply_delta_bundle_with_tamper_rejection(tmp_path: Path) -> None:
    seed = hashlib.sha256(b"rewind-bundle-test").digest()
    priv = Ed25519PrivateKey.from_private_bytes(seed)
    pub = priv.public_key().public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
    keyring = {"bgt-cartridge-2026-01": pub}

    base_arr = np.zeros((32, 32), dtype=np.float16)
    ft_arr = np.ones((32, 32), dtype=np.float16)
    base_path = tmp_path / "base.safetensors"
    ft_path = tmp_path / "ft.safetensors"
    save_checkpoint_tensors({"layer0": base_arr, "layer1": base_arr}, base_path)
    save_checkpoint_tensors({"layer0": base_arr, "layer1": ft_arr}, ft_path)

    repo = RewindRepository(tmp_path / "repo")
    repo.init(base_path)
    rec = repo.commit(ft_path, message="bundle", step=1)

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest = json.loads((repo.revisions_dir / f"{rec.rev_id}.json").read_text(encoding="utf-8"))
    manifest["cartridge_id"] = "test-pack"
    m_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    (bundle / "manifest.json").write_bytes(m_bytes)
    (bundle / "receipt.json").write_bytes((repo.revisions_dir / f"{rec.rev_id}.receipt.json").read_bytes())
    for s in manifest["changed_shards"]:
        (bundle / s["filename"]).write_bytes((repo.shards_dir / s["filename"]).read_bytes())

    sig = priv.sign(b"BAGUET-OFFICIAL-CARTRIDGE-V1\x00" + m_bytes)
    att = {"kid": "bgt-cartridge-2026-01", "signature": base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")}
    (bundle / "attestation.json").write_text(json.dumps(att), encoding="utf-8")

    res = verify_delta_bundle(bundle, base_path=base_path, verify_official=True, keyring=keyring)
    assert res["verified_official"] is True
    assert res["receipt_verified"] is True

    out_path = tmp_path / "applied.safetensors"
    apply_delta_bundle(bundle, base_path, out_path, verify_official=True, keyring=keyring)
    restored, _ = load_checkpoint_with_dtypes(out_path)
    assert np.array_equal(restored["layer1"], ft_arr)

    # Tamper shard -> must fail
    shard_file = bundle / manifest["changed_shards"][0]["filename"]
    raw = bytearray(shard_file.read_bytes())
    raw[10] ^= 0xFF
    shard_file.write_bytes(bytes(raw))
    with pytest.raises(RewindIntegrityError):
        verify_delta_bundle(bundle, verify_official=True, keyring=keyring)

    # Tamper signature -> must fail
    (bundle / "attestation.json").write_text(json.dumps({"kid": "bgt-cartridge-2026-01", "signature": "A" * 86}))
    with pytest.raises(RewindSecurityError):
        verify_delta_bundle(bundle, verify_official=True, keyring=keyring)
