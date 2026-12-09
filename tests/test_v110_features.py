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


def test_fp8_safetensors_and_unchanged_manifest_streaming(tmp_path: Path) -> None:
    from safetensors.numpy import save_file as st_save
    from baguet_rewind.delta import compress_revision, restore_revision_with_dtypes
    from baguet_rewind.io_tensors import compute_safetensors_manifest, load_checkpoint_with_dtypes

    base_path = tmp_path / "base.safetensors"
    st_save(
        {
            "w_unchanged": np.arange(256, dtype=np.uint8).reshape(16, 16),
            "w_changed": np.full((8, 8), 7, dtype=np.uint8),
        },
        str(base_path),
    )
    # Rewrite dtype tags to F8_E4M3 / F8_E8M0 in header to test SafeTensors FP8 preservation
    raw = bytearray(base_path.read_bytes())
    hdr_len = int.from_bytes(raw[:8], "little")
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    hdr["w_unchanged"]["dtype"] = "F8_E8M0"
    hdr["w_changed"]["dtype"] = "F8_E4M3"
    new_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(new_hdr)) % 8
    new_hdr_padded = new_hdr + b" " * pad
    fp8_base = tmp_path / "fp8_base.safetensors"
    fp8_base.write_bytes(len(new_hdr_padded).to_bytes(8, "little") + new_hdr_padded + raw[8 + hdr_len :])

    base_manifest = compute_safetensors_manifest(fp8_base)
    assert base_manifest["w_unchanged"]["st_dtype"] == "F8_E8M0"
    assert base_manifest["w_changed"]["st_dtype"] == "F8_E4M3"

    new_changed = np.full((8, 8), 42, dtype=np.uint8)
    manifest, shards = compress_revision(
        {"w_changed": new_changed},
        target_dtypes={"w_changed": "F8_E4M3"},
        base_tensors={"w_changed": np.full((8, 8), 7, dtype=np.uint8)},
        base_dtypes={"w_changed": "F8_E4M3"},
        unchanged_manifest={"w_unchanged": base_manifest["w_unchanged"]},
        rev_id="fp8-stream-test",
    )
    assert "w_unchanged" in manifest["unchanged"]
    assert manifest["tensors"]["w_changed"]["st_dtype"] == "F8_E4M3"

    base_all, base_dtypes = load_checkpoint_with_dtypes(fp8_base)
    restored, r_dtypes = restore_revision_with_dtypes(manifest, shards, base_all, base_dtypes=base_dtypes)
    assert r_dtypes["w_unchanged"] == "F8_E8M0"
    assert r_dtypes["w_changed"] == "F8_E4M3"
    assert np.array_equal(restored["w_changed"], new_changed)


def test_pull_official_delta_fetches_config_json_first_and_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from baguet_rewind import catalog as cat_mod

    spec = cat_mod.OFFICIAL_CATALOG["deepseek-v4.1-flash-epistemic-lora"]
    assert spec.model_repo == "soilore/DeepSeek-V4.1-Flash-Rewind-Deltas"

    seen_urls: list[str] = []

    def fake_download(url: str) -> bytes:
        seen_urls.append(url)
        if url.endswith("/config.json"):
            return b'{"model_type":"baguet_rewind_delta"}'
        raise RuntimeError("unexpected _download_bytes")

    def fake_download_file(url: str, dest: Path) -> str:
        seen_urls.append(url)
        raise RuntimeError("stop after vault")

    monkeypatch.setattr(cat_mod, "_download_bytes", fake_download)
    monkeypatch.setattr(cat_mod, "_download_to_file", fake_download_file)
    with pytest.raises(RuntimeError, match="stop after vault"):
        cat_mod.pull_official_delta("deepseek-v4.1-flash-epistemic-lora", dest_dir=tmp_path)

    assert seen_urls[0] == "https://huggingface.co/soilore/DeepSeek-V4.1-Flash-Rewind-Deltas/resolve/main/config.json"
    assert seen_urls[1].endswith("/deltas/deepseek-v4.1-flash-epistemic-lora.bgtr")
    assert seen_urls[2].startswith("https://huggingface.co/datasets/soilore/baguet-rewind-checkpoints/")
    assert seen_urls[2].endswith("/deltas/deepseek-v4.1-flash-epistemic-lora.bgtr")
