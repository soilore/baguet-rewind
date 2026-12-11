from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from baguet_sdk import BaguetCryptographicReceipt, ai, core

from baguet_rewind import MODEL_SCHEMA_V2, cli, restore_model_bundle, verify_delta_bundle
from baguet_rewind.delta import _to_engine_array, build_revision_receipt
from baguet_rewind.errors import RewindIntegrityError, RewindNotFoundError
from baguet_rewind.io_tensors import save_checkpoint_tensors, tensor_sha256
from baguet_rewind.repo import pack_delta_vault


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _read_sf_header(p: Path) -> bytes:
    raw = p.read_bytes()
    hl = struct.unpack("<Q", raw[:8])[0]
    return raw[: 8 + hl]


def _build_synthetic_model_v2_pack(
    tmp_path: Path,
    *,
    part_max_bytes: int = 1_800_000_000,
) -> tuple[Path, Path, Path, Path]:
    base_dir = tmp_path / "base_model"
    deriv_dir = tmp_path / "deriv_model"
    base_dir.mkdir()
    deriv_dir.mkdir()

    rng = np.random.default_rng(2026)
    # 2 shards: shard-00001 is identical, shard-00002 has 1 unchanged + 1 sparse-delta BF16 tensor
    t_id_1 = rng.integers(0, 65535, size=(64, 64), dtype=np.uint16)
    t_id_2 = rng.integers(0, 65535, size=(64, 64), dtype=np.uint16)
    t_mod_base = np.full((128, 128), 0x3F80, dtype=np.uint16)  # 1.0 in BF16
    t_mod_deriv = t_mod_base.copy()
    t_mod_deriv[:16, :16] = 0x4000  # small sparse edit
    t_mod2_base = np.full((64, 64), 0x3F80, dtype=np.uint16)
    t_mod2_deriv = t_mod2_base.copy()
    t_mod2_deriv[:8, :8] = 0x4040

    save_checkpoint_tensors(
        {"layer.0.weight": t_id_1},
        base_dir / "model-00001-of-00002.safetensors",
        dtypes={"layer.0.weight": "BF16"},
    )
    save_checkpoint_tensors(
        {"layer.1.weight": t_id_2, "layer.2.weight": t_mod_base, "layer.3.weight": t_mod2_base},
        base_dir / "model-00002-of-00002.safetensors",
        dtypes={"layer.1.weight": "BF16", "layer.2.weight": "BF16", "layer.3.weight": "BF16"},
    )
    save_checkpoint_tensors(
        {"layer.0.weight": t_id_1},
        deriv_dir / "model-00001-of-00002.safetensors",
        dtypes={"layer.0.weight": "BF16"},
    )
    save_checkpoint_tensors(
        {"layer.1.weight": t_id_2, "layer.2.weight": t_mod_deriv, "layer.3.weight": t_mod2_deriv},
        deriv_dir / "model-00002-of-00002.safetensors",
        dtypes={"layer.1.weight": "BF16", "layer.2.weight": "BF16", "layer.3.weight": "BF16"},
    )

    idx_obj = {
        "metadata": {"total_size": 1},
        "weight_map": {
            "layer.0.weight": "model-00001-of-00002.safetensors",
            "layer.1.weight": "model-00002-of-00002.safetensors",
            "layer.2.weight": "model-00002-of-00002.safetensors",
            "layer.3.weight": "model-00002-of-00002.safetensors",
        },
    }
    (base_dir / "model.safetensors.index.json").write_text(json.dumps(idx_obj), encoding="utf-8")
    (deriv_dir / "model.safetensors.index.json").write_text(json.dumps(idx_obj), encoding="utf-8")
    (base_dir / "config.json").write_text('{"model_type":"test","ver":1}\n', encoding="utf-8")
    (deriv_dir / "config.json").write_text('{"model_type":"test","ver":2}\n', encoding="utf-8")
    (base_dir / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")
    (deriv_dir / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")

    eng = core.BaguetEngine(enforce_tier=False)
    pkt0, _ = ai.compress_safetensors_delta(
        {"layer.2.weight": _to_engine_array(t_mod_deriv, "BF16")},
        {"layer.2.weight": _to_engine_array(t_mod_base, "BF16")},
        engine=eng,
        use_bgt_ae=False,
    )
    pkt1, _ = ai.compress_safetensors_delta(
        {"layer.3.weight": _to_engine_array(t_mod2_deriv, "BF16")},
        {"layer.3.weight": _to_engine_array(t_mod2_base, "BF16")},
        engine=eng,
        use_bgt_ae=False,
    )
    shard_records = [
        {
            "shard_index": 0,
            "filename": "test-model.shard000.bgtd",
            "tensors": ["layer.2.weight"],
            "raw_bytes": int(t_mod_deriv.nbytes),
            "delta_bytes": len(pkt0),
            "sha256": hashlib.sha256(pkt0).hexdigest(),
        },
        {
            "shard_index": 1,
            "filename": "test-model.shard001.bgtd",
            "tensors": ["layer.3.weight"],
            "raw_bytes": int(t_mod2_deriv.nbytes),
            "delta_bytes": len(pkt1),
            "sha256": hashlib.sha256(pkt1).hexdigest(),
        },
    ]
    extra_slabs: dict[str, bytes] = {
        "headers/model-00002-of-00002.safetensors.hdr": _read_sf_header(deriv_dir / "model-00002-of-00002.safetensors"),
        "aux/config.json": (deriv_dir / "config.json").read_bytes(),
    }
    full_bytes = (
        (deriv_dir / "model-00001-of-00002.safetensors").stat().st_size
        + (deriv_dir / "model-00002-of-00002.safetensors").stat().st_size
    )
    manifest = {
        "schema": MODEL_SCHEMA_V2,
        "rev_id": "test-model",
        "base_model": "org/base",
        "target_model": "org/deriv",
        "full_model_bytes": full_bytes,
        "raw_bytes": full_bytes,
        "delta_bytes": len(pkt0) + len(pkt1),
        "reduction_pct": round((1.0 - (len(pkt0) + len(pkt1)) / full_bytes) * 100.0, 2),
        "tensor_count": 4,
        "unchanged_count": 2,
        "changed_count": 2,
        "identical_shards": [
            {
                "filename": "model-00001-of-00002.safetensors",
                "sha256": _sha256_file(deriv_dir / "model-00001-of-00002.safetensors"),
                "size": (deriv_dir / "model-00001-of-00002.safetensors").stat().st_size,
            }
        ],
        "modified_shards": [
            {
                "filename": "model-00002-of-00002.safetensors",
                "target_sha256": _sha256_file(deriv_dir / "model-00002-of-00002.safetensors"),
                "target_size": (deriv_dir / "model-00002-of-00002.safetensors").stat().st_size,
                "header_slab": "headers/model-00002-of-00002.safetensors.hdr",
            }
        ],
        "changed_tensors": {
            "layer.2.weight": {
                "sha256": tensor_sha256(t_mod_deriv, dtype_tag="BF16"),
                "st_dtype": "BF16",
                "shape": list(t_mod_deriv.shape),
                "nbytes": int(t_mod_deriv.nbytes),
                "has_base_ref": True,
            },
            "layer.3.weight": {
                "sha256": tensor_sha256(t_mod2_deriv, dtype_tag="BF16"),
                "st_dtype": "BF16",
                "shape": list(t_mod2_deriv.shape),
                "nbytes": int(t_mod2_deriv.nbytes),
                "has_base_ref": True,
            },
        },
        "unchanged_tensors": {
            "layer.1.weight": {
                "sha256": tensor_sha256(t_id_2, dtype_tag="BF16"),
            }
        },
        "aux_files": [
            {
                "filename": "config.json",
                "slab": "aux/config.json",
                "sha256": _sha256_file(deriv_dir / "config.json"),
            }
        ],
        "identical_aux_files": [
            {
                "filename": "model.safetensors.index.json",
                "sha256": _sha256_file(deriv_dir / "model.safetensors.index.json"),
            },
            {
                "filename": "chat_template.jinja",
                "sha256": _sha256_file(deriv_dir / "chat_template.jinja"),
            },
        ],
        "changed_shards": shard_records,
        "tensors": {
            "layer.2.weight": {"sha256": tensor_sha256(t_mod_deriv, dtype_tag="BF16"), "st_dtype": "BF16"},
            "layer.3.weight": {"sha256": tensor_sha256(t_mod2_deriv, dtype_tag="BF16"), "st_dtype": "BF16"},
        },
    }
    receipt = build_revision_receipt(manifest, [pkt0, pkt1], engine=eng)
    assert BaguetCryptographicReceipt.verify_receipt(receipt["core_receipt"]) is True
    assert not ((set(receipt.keys()) - {"core_receipt"}) & set(receipt["core_receipt"].keys()))
    vault_path = tmp_path / "test-model.bgtv"
    pack_delta_vault(
        vault_path,
        manifest=manifest,
        shard_blobs=[pkt0, pkt1],
        receipt=receipt,
        extra_slabs=extra_slabs,
        part_max_bytes=part_max_bytes,
        engine=eng,
    )
    return vault_path, base_dir, deriv_dir, tmp_path / "restored_model"


def test_full_model_v2_restore_and_file_sha256_exact(tmp_path: Path) -> None:
    vault_path, base_dir, deriv_dir, out_dir = _build_synthetic_model_v2_pack(tmp_path)

    ver = verify_delta_bundle(vault_path, base_path=base_dir, verify_official=False)
    assert ver["ok"] is True
    assert ver["schema"] == MODEL_SCHEMA_V2
    assert ver["receipt_verified"] is True

    res = restore_model_bundle(vault_path, base_dir, out_dir, verify_official=False)
    assert res["ok"] is True
    assert res["shards_identical"] == 1
    assert res["shards_modified"] == 1
    assert res["aux_files_restored"] == 3
    assert res["max_abs_error"] == 0.0

    for rel in (
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "config.json",
        "chat_template.jinja",
    ):
        assert _sha256_file(out_dir / rel) == _sha256_file(deriv_dir / rel), f"Mismatch on {rel}"


def test_full_model_v2_multipart_and_cli_restore(tmp_path: Path) -> None:
    # Force multi-part split by setting part_max_bytes smaller than extra_overhead + shard0
    vault_path, base_dir, deriv_dir, out_dir = _build_synthetic_model_v2_pack(tmp_path, part_max_bytes=512)
    part1 = tmp_path / "test-model.part001.bgtv"
    assert part1.is_file()

    rc = cli.main(["restore", str(vault_path), str(base_dir), str(out_dir), "--no-official"])
    assert rc == 0
    assert _sha256_file(out_dir / "model-00002-of-00002.safetensors") == _sha256_file(
        deriv_dir / "model-00002-of-00002.safetensors"
    )

    # Missing part raises RewindNotFoundError; tampered part raises RewindIntegrityError
    raw_p1 = part1.read_bytes()
    part1.write_bytes(raw_p1[:-1] + bytes([raw_p1[-1] ^ 0xFF]))
    with pytest.raises(RewindIntegrityError):
        restore_model_bundle(vault_path, base_dir, tmp_path / "bad_out", verify_official=False)

    part1.unlink()
    with pytest.raises(RewindNotFoundError):
        restore_model_bundle(vault_path, base_dir, tmp_path / "missing_out", verify_official=False)


def test_full_model_v2_tiled_tensor_restore(tmp_path: Path) -> None:
    base_dir = tmp_path / "base_t"
    deriv_dir = tmp_path / "deriv_t"
    base_dir.mkdir()
    deriv_dir.mkdir()

    b_arr = np.full((64, 128), 0x3F80, dtype=np.uint16)
    d_arr = b_arr.copy()
    d_arr[0, :8] = 0x4000
    d_arr[40, :8] = 0x4040

    save_checkpoint_tensors({"big.weight": b_arr}, base_dir / "model.safetensors", dtypes={"big.weight": "BF16"})
    save_checkpoint_tensors({"big.weight": d_arr}, deriv_dir / "model.safetensors", dtypes={"big.weight": "BF16"})

    eng = core.BaguetEngine(enforce_tier=False)
    b_flat = b_arr.reshape(-1)
    d_flat = d_arr.reshape(-1)
    mid = b_flat.size // 2
    t0_b, t0_d = b_flat[:mid], d_flat[:mid]
    t1_b, t1_d = b_flat[mid:], d_flat[mid:]

    pkt0, _ = ai.compress_safetensors_delta(
        {"big.weight::tile000": _to_engine_array(t0_d, "BF16")},
        {"big.weight::tile000": _to_engine_array(t0_b, "BF16")},
        engine=eng,
        use_bgt_ae=False,
    )
    pkt1, _ = ai.compress_safetensors_delta(
        {"big.weight::tile001": _to_engine_array(t1_d, "BF16")},
        {"big.weight::tile001": _to_engine_array(t1_b, "BF16")},
        engine=eng,
        use_bgt_ae=False,
    )
    shard_records = [
        {"shard_index": 0, "filename": "t.shard000.bgtd", "tensors": ["big.weight::tile000"], "raw_bytes": int(t0_d.nbytes), "delta_bytes": len(pkt0), "sha256": hashlib.sha256(pkt0).hexdigest()},
        {"shard_index": 1, "filename": "t.shard001.bgtd", "tensors": ["big.weight::tile001"], "raw_bytes": int(t1_d.nbytes), "delta_bytes": len(pkt1), "sha256": hashlib.sha256(pkt1).hexdigest()},
    ]
    full_bytes = (deriv_dir / "model.safetensors").stat().st_size
    manifest = {
        "schema": MODEL_SCHEMA_V2,
        "rev_id": "tiled-test",
        "full_model_bytes": full_bytes,
        "raw_bytes": full_bytes,
        "delta_bytes": len(pkt0) + len(pkt1),
        "reduction_pct": round((1.0 - (len(pkt0) + len(pkt1)) / full_bytes) * 100.0, 2),
        "tensor_count": 1,
        "unchanged_count": 0,
        "changed_count": 1,
        "identical_shards": [],
        "modified_shards": [{
            "filename": "model.safetensors",
            "target_sha256": _sha256_file(deriv_dir / "model.safetensors"),
            "target_size": full_bytes,
            "header_slab": "headers/model.safetensors.hdr",
        }],
        "changed_tensors": {
            "big.weight": {
                "sha256": tensor_sha256(d_arr, dtype_tag="BF16"),
                "st_dtype": "BF16",
                "shape": list(d_arr.shape),
                "nbytes": int(d_arr.nbytes),
                "has_base_ref": True,
                "tiles": ["big.weight::tile000", "big.weight::tile001"],
                "tile_byte_ranges": [[0, int(t0_d.nbytes)], [int(t0_d.nbytes), int(d_arr.nbytes)]],
            }
        },
        "unchanged_tensors": {},
        "aux_files": [],
        "identical_aux_files": [],
        "changed_shards": shard_records,
        "tensors": {"big.weight": {"sha256": tensor_sha256(d_arr, dtype_tag="BF16"), "st_dtype": "BF16"}},
    }
    receipt = build_revision_receipt(manifest, [pkt0, pkt1], engine=eng)
    vault_path = tmp_path / "tiled-test.bgtv"
    pack_delta_vault(
        vault_path,
        manifest=manifest,
        shard_blobs=[pkt0, pkt1],
        receipt=receipt,
        extra_slabs={"headers/model.safetensors.hdr": _read_sf_header(deriv_dir / "model.safetensors")},
        engine=eng,
    )
    out_dir = tmp_path / "restored_t"
    res = restore_model_bundle(vault_path, base_dir, out_dir, verify_official=False)
    assert res["ok"] is True and res["max_abs_error"] == 0.0
    assert _sha256_file(out_dir / "model.safetensors") == _sha256_file(deriv_dir / "model.safetensors")
