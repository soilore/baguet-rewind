from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from baguet_rewind.errors import RewindFormatError, RewindNotFoundError
from baguet_rewind.io_tensors import load_checkpoint_tensors, save_checkpoint_tensors, tensor_sha256
from baguet_rewind.repo import AsyncRewindSaver, RewindRepository


def test_repo_init_commit_log_diff_checkout_verify_npz_and_safetensors(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    base = {
        "backbone.weight": rng.normal(0.0, 0.02, size=(64, 64)).astype(np.float16),
        "lora.weight": rng.normal(0.0, 0.02, size=(32, 32)).astype(np.float16),
    }
    base_st = tmp_path / "base.safetensors"
    save_checkpoint_tensors(base, base_st)

    repo = RewindRepository(tmp_path / "ws")
    with pytest.raises(RewindFormatError):
        repo.log()

    cfg = repo.init(base_st)
    assert cfg["tensor_count"] == 2
    with pytest.raises(RewindFormatError):
        repo.init(base_st, force=False)

    step1 = {
        "backbone.weight": base["backbone.weight"].copy(),
        "lora.weight": (base["lora.weight"].astype(np.float32) + 0.002).astype(np.float16),
    }
    step1_npz = tmp_path / "step1.npz"
    save_checkpoint_tensors(step1, step1_npz)
    rec1 = repo.commit(step1_npz, message="step-1", step=10)
    assert rec1.rev_id == "rev-0001"
    assert rec1.unchanged_count == 1
    assert rec1.changed_count == 1

    step2 = {
        "backbone.weight": base["backbone.weight"].copy(),
        "lora.weight": (base["lora.weight"].astype(np.float32) + 0.005).astype(np.float16),
        "lora.bias": np.zeros((32,), dtype=np.float16),
    }
    rec2 = repo.commit(step2, message="step-2", step=20)
    assert rec2.rev_id == "rev-0002"

    logs = repo.log()
    assert [r.rev_id for r in logs] == ["rev-0001", "rev-0002"]

    diff = repo.diff("rev-0001", "rev-0002")
    assert diff["added"] == ["lora.bias"]
    assert diff["modified"] == ["lora.weight"]
    assert diff["unchanged_count"] == 1

    ver = repo.verify("rev-0002")
    assert ver["bit_exact"] is True
    assert ver["verified_tensors"] == 3

    out_st = tmp_path / "restored_rev2.safetensors"
    repo.checkout("rev-0002", out_st)
    loaded = load_checkpoint_tensors(out_st)
    for k in step2:
        assert tensor_sha256(loaded[k]) == tensor_sha256(step2[k])

    with pytest.raises(RewindNotFoundError):
        repo.verify("rev-9999")


def test_async_rewind_saver_zero_stall_flush(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    base = {"w": rng.normal(0.0, 0.02, size=(32, 32)).astype(np.float16)}
    base_path = tmp_path / "base.safetensors"
    save_checkpoint_tensors(base, base_path)

    repo = RewindRepository(tmp_path / "async_ws")
    repo.init(base_path)

    mutable = {"w": (base["w"].astype(np.float32) + 0.01).astype(np.float16)}
    expected_sha = tensor_sha256(mutable["w"])
    with AsyncRewindSaver(repo) as saver:
        fut = saver.submit(mutable, message="async-1", step=5)
        # Mutate caller buffer immediately after submit; saver must have snapshotted CPU copy
        mutable["w"][:] = 0
        rec = fut.result(timeout=10)
        assert rec.rev_id == "rev-0001"

    out = tmp_path / "async_out.safetensors"
    repo.checkout("rev-0001", out)
    restored = load_checkpoint_tensors(out)
    assert tensor_sha256(restored["w"]) == expected_sha
