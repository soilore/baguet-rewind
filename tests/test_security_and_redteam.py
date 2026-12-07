from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from baguet_rewind.callbacks import create_hf_callback
from baguet_rewind.errors import BaguetRewindError, RewindIntegrityError, RewindSecurityError
from baguet_rewind.gguf_bridge import export_to_gguf
from baguet_rewind.io_tensors import inspect_safetensors_header, save_checkpoint_tensors
from baguet_rewind.repo import RewindRepository


def test_redteam_shard_bitflip_and_wrong_base_rejected(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    base = {
        "frozen": rng.normal(0.0, 0.02, size=(32, 32)).astype(np.float16),
        "tuned": rng.normal(0.0, 0.02, size=(32, 32)).astype(np.float16),
    }
    base_path = tmp_path / "base.safetensors"
    save_checkpoint_tensors(base, base_path)

    repo = RewindRepository(tmp_path / "rt")
    repo.init(base_path)
    tuned = {
        "frozen": base["frozen"].copy(),
        "tuned": (base["tuned"].astype(np.float32) + 0.01).astype(np.float16),
    }
    repo.commit(tuned, message="tuned")
    assert repo.verify("rev-0001")["bit_exact"] is True

    # 1. Wrong base model rejected
    wrong_base = tmp_path / "wrong_base.safetensors"
    save_checkpoint_tensors({"frozen": np.zeros((32, 32), dtype=np.float16), "tuned": base["tuned"]}, wrong_base)
    with pytest.raises(RewindIntegrityError):
        repo.verify("rev-0001", base_path=wrong_base)

    # 2. Tampered .bgtd shard (1-byte flip) rejected fail-closed
    shard_file = next(repo.shards_dir.glob("*.bgtd"))
    raw = bytearray(shard_file.read_bytes())
    raw[-1] ^= 0xFF
    shard_file.write_bytes(bytes(raw))
    with pytest.raises(RewindIntegrityError):
        repo.verify("rev-0001")


def test_redteam_symlinks_traversal_and_to_gguf_guards(tmp_path: Path) -> None:
    real_file = tmp_path / "real.safetensors"
    save_checkpoint_tensors({"w": np.zeros((4, 4), dtype=np.float16)}, real_file)
    hdr = inspect_safetensors_header(real_file)
    assert "w" in hdr

    link = tmp_path / "link.safetensors"
    link.symlink_to(real_file)
    repo = RewindRepository(tmp_path / "ws")
    with pytest.raises(RewindSecurityError):
        repo.init(link)

    with pytest.raises(RewindSecurityError):
        repo.diff("../rev-0001", "rev-0001")

    with pytest.raises(RewindSecurityError):
        export_to_gguf(tmp_path, tmp_path / "out.gguf", outtype="q4_k_m;rm -rf /")

    with pytest.raises(BaguetRewindError, match="convert_hf_to_gguf.py"):
        export_to_gguf(tmp_path, tmp_path / "out.gguf", outtype="f16", converter_script=None)


def test_lazy_imports_without_torch_or_transformers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    import baguet_rewind.cli as cli_mod

    reloaded = importlib.reload(cli_mod)
    assert callable(reloaded.main)

    base_path = tmp_path / "base.safetensors"
    save_checkpoint_tensors({"w": np.zeros((4, 4), dtype=np.float16)}, base_path)
    with pytest.raises(BaguetRewindError, match="baguet-rewind\\[hf\\]"):
        create_hf_callback(tmp_path / "hf_repo", base_path)
