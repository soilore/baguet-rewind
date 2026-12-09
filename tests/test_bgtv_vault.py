"""Tests for single-file .bgtv vault packing, lazy_mmap verification, apply, and CLI export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from baguet_rewind.cli import main as cli_main
from baguet_rewind.errors import RewindIntegrityError
from baguet_rewind.repo import RewindRepository, apply_delta_bundle, verify_delta_bundle


def _make_checkpoints(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(17)
    base = {
        "layer0.weight": rng.standard_normal((64, 64), dtype=np.float32).astype(np.float16),
        "layer1.weight": rng.standard_normal((64, 64), dtype=np.float32).astype(np.float16),
    }
    tuned = {
        "layer0.weight": base["layer0.weight"].copy(),
        "layer1.weight": (base["layer1.weight"].astype(np.float32) + 0.01).astype(np.float16),
    }
    base_p = tmp_path / "base.safetensors"
    tuned_p = tmp_path / "tuned.safetensors"
    save_file(base, str(base_p))
    save_file(tuned, str(tuned_p))
    return base_p, tuned_p


def test_export_verify_and_apply_single_bgtr_vault(tmp_path: Path) -> None:
    base_p, tuned_p = _make_checkpoints(tmp_path)
    repo_dir = tmp_path / "run"
    repo = RewindRepository(repo_dir)
    repo.init(base_p)
    rec = repo.commit(tuned_p, message="step-10", step=10)

    vault_p = tmp_path / "step10.bgtv"
    assert cli_main(["export", rec.rev_id, str(vault_p), "--dir", str(repo_dir)]) == 0
    assert vault_p.is_file()

    res = verify_delta_bundle(vault_p, base_path=base_p, verify_official=False)
    assert res["ok"] is True
    assert res["receipt_verified"] is True
    assert res["base_roundtrip_verified"] is True
    assert res["max_abs_error"] == 0.0

    restored_p = tmp_path / "restored.safetensors"
    apply_delta_bundle(vault_p, base_p, restored_p, verify_official=False)
    orig = load_file(str(tuned_p))
    restored = load_file(str(restored_p))
    assert set(orig) == set(restored)
    for k in orig:
        assert np.array_equal(orig[k], restored[k])


def test_tampered_bgtr_vault_fails_verification(tmp_path: Path) -> None:
    base_p, tuned_p = _make_checkpoints(tmp_path)
    repo_dir = tmp_path / "run"
    repo = RewindRepository(repo_dir)
    repo.init(base_p)
    rec = repo.commit(tuned_p, message="step-10", step=10)

    vault_p = tmp_path / "step10.bgtv"
    repo.export_pack(rec.rev_id, vault_p)
    raw = bytearray(vault_p.read_bytes())
    raw[-10] ^= 0xFF
    vault_p.write_bytes(bytes(raw))

    with pytest.raises(Exception):
        verify_delta_bundle(vault_p, verify_official=False)


def test_backwards_compatible_directory_bundle(tmp_path: Path) -> None:
    base_p, tuned_p = _make_checkpoints(tmp_path)
    repo_dir = tmp_path / "run"
    repo = RewindRepository(repo_dir)
    repo.init(base_p)
    rec = repo.commit(tuned_p, message="step-10", step=10)

    bundle_dir = tmp_path / "loose_bundle"
    bundle_dir.mkdir()
    manifest = json.loads((repo.revisions_dir / f"{rec.rev_id}.json").read_text())
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest))
    (bundle_dir / "receipt.json").write_text((repo.revisions_dir / f"{rec.rev_id}.receipt.json").read_text())
    for srec in manifest["changed_shards"]:
        (bundle_dir / srec["filename"]).write_bytes((repo.shards_dir / srec["filename"]).read_bytes())

    res = verify_delta_bundle(bundle_dir, base_path=base_p, verify_official=False)
    assert res["ok"] is True
    assert res["max_abs_error"] == 0.0


def test_direct_pack_cli_single_bgtv_roundtrip(tmp_path: Path) -> None:
    base_p, tuned_p = _make_checkpoints(tmp_path)
    vault_p = tmp_path / "direct_delta.bgtv"
    assert cli_main(["pack", str(base_p), str(tuned_p), str(vault_p), "-m", "direct-pack"]) == 0
    assert vault_p.is_file()

    from baguet_sdk import core
    pool = core.BaguetVirtualSlabPool(engine=core.BaguetEngine())
    pool.load_from_disk(str(vault_p), lazy_mmap=True)
    entries = set(pool.list_files())
    assert "manifest.json" in entries
    assert "receipt.json" in entries
    assert "config.json" not in entries
    assert "README.md" not in entries

    restored_p = tmp_path / "restored_direct.safetensors"
    assert cli_main(["verify-pack", str(vault_p), "--base", str(base_p), "--no-official"]) == 0
    assert cli_main(["apply", str(vault_p), str(base_p), str(restored_p), "--no-official"]) == 0
    orig = load_file(str(tuned_p))
    restored = load_file(str(restored_p))
    assert set(orig) == set(restored)
    for k in orig:
        assert np.array_equal(orig[k], restored[k])
