from __future__ import annotations

import numpy as np
import pytest

from baguet_rewind.delta import compress_revision, diff_revisions, restore_revision, safe_reduction_pct
from baguet_rewind.errors import RewindFormatError, RewindIntegrityError, RewindSecurityError
from baguet_rewind.io_tensors import tensor_sha256


def test_zero_byte_dedup_and_bit_exact_delta_restore() -> None:
    rng = np.random.default_rng(7)
    base = {
        "layer0.weight": rng.normal(0.0, 0.02, size=(64, 64)).astype(np.float16),
        "layer1.weight": rng.normal(0.0, 0.02, size=(64, 64)).astype(np.float16),
        "head.weight": rng.normal(0.0, 0.02, size=(64, 32)).astype(np.float16),
    }
    target = {
        "layer0.weight": base["layer0.weight"].copy(),  # unchanged -> 0 bytes
        "layer1.weight": base["layer1.weight"].copy(),  # unchanged -> 0 bytes
        "head.weight": (base["head.weight"].astype(np.float32) + 0.001).astype(np.float16),
    }

    manifest, shards = compress_revision(target, base, rev_id="rev-0001", step=10, message="sft-10")
    assert manifest["unchanged_count"] == 2
    assert manifest["changed_count"] == 1
    assert len(shards) == 1
    assert manifest["delta_bytes"] < manifest["raw_bytes"]

    restored = restore_revision(manifest, shards, base)
    assert set(restored) == set(target)
    for k in target:
        assert tensor_sha256(restored[k]) == tensor_sha256(target[k])


def test_identical_checkpoint_produces_zero_shards_and_multi_shard_split() -> None:
    rng = np.random.default_rng(11)
    base = {
        "a": rng.normal(0.0, 0.02, size=(32, 32)).astype(np.float16),
        "b": rng.normal(0.0, 0.02, size=(32, 32)).astype(np.float16),
    }
    m_same, s_same = compress_revision(base, base, rev_id="rev-same")
    assert m_same["changed_count"] == 0
    assert m_same["delta_bytes"] == 0
    assert s_same == []
    assert set(restore_revision(m_same, s_same, base)) == {"a", "b"}

    # Force multi-shard split
    modified = {
        "a": (base["a"].astype(np.float32) + 0.01).astype(np.float16),
        "b": (base["b"].astype(np.float32) - 0.01).astype(np.float16),
    }
    m_multi, s_multi = compress_revision(modified, base, rev_id="rev-multi", shard_max_bytes=2048)
    assert len(s_multi) == 2
    restored = restore_revision(m_multi, s_multi, base)
    for k in modified:
        assert tensor_sha256(restored[k]) == tensor_sha256(modified[k])

    diff = diff_revisions(m_same, m_multi)
    assert diff["modified"] == ["a", "b"]
    assert diff["added"] == []
    assert diff["removed"] == []


def test_safe_reduction_pct_and_validation_guards() -> None:
    assert safe_reduction_pct(1000, 1) == 99.9
    assert safe_reduction_pct(100_000, 1) == 99.99  # never 100.0% when > 0
    assert safe_reduction_pct(1000, 0) == 100.0
    assert safe_reduction_pct(0, 10) == 0.0

    with pytest.raises(RewindFormatError):
        compress_revision({}, {})
    with pytest.raises(RewindSecurityError):
        compress_revision({"w": np.zeros((2, 2), dtype=np.float16)}, {}, encrypt=True, passphrase="short")
    with pytest.raises(RewindFormatError):
        restore_revision({"schema": "bad"}, [], {})
    with pytest.raises(RewindIntegrityError):
        restore_revision({"schema": "baguet.rewind.revision.v1", "changed_shards": [{}]}, [], {})
