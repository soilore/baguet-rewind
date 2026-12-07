"""Reproducible lossless differential checkpoint benchmarks vs gzip and zstd."""

from __future__ import annotations

import gzip
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .delta import compress_revision, restore_revision, safe_reduction_pct
from .io_tensors import tensor_sha256
from .repo import RewindRepository


def _zstd_size(data: bytes) -> int | None:
    if shutil.which("zstd"):
        proc = subprocess.run(["zstd", "-19", "-c"], input=data, capture_output=True)
        if proc.returncode == 0:
            return len(proc.stdout)
    return None


def _build_lora_workload(rng: np.random.Generator) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build a realistic 12-layer FP16 model where 10 backbone layers stay frozen and 2 LoRA/head layers adapt."""
    base: dict[str, np.ndarray] = {}
    target: dict[str, np.ndarray] = {}
    for i in range(10):
        w = rng.normal(0.0, 0.02, size=(512, 512)).astype(np.float16)
        name = f"model.layers.{i}.mlp.weight"
        base[name] = w
        target[name] = w.copy()

    # 2 fine-tuned projection layers with small low-rank updates (typical LoRA/SFT step)
    for name in ("model.layers.10.self_attn.q_proj.weight", "model.layers.11.self_attn.v_proj.weight"):
        w_base = rng.normal(0.0, 0.02, size=(512, 512)).astype(np.float16)
        # Small sparse/low-rank delta (~1e-4 magnitude)
        u = rng.normal(0.0, 0.005, size=(512, 8)).astype(np.float16)
        v = rng.normal(0.0, 0.005, size=(8, 512)).astype(np.float16)
        w_ft = (w_base.astype(np.float32) + (u.astype(np.float32) @ v.astype(np.float32))).astype(np.float16)
        base[name] = w_base
        target[name] = w_ft
    return base, target


def run_benchmark() -> dict[str, Any]:
    """Run LoRA differential + 5-step timeline + sparse delta benchmarks with bit-exact verification."""
    rng = np.random.default_rng(2026)

    # 1. Single LoRA fine-tuned checkpoint
    base_lora, target_lora = _build_lora_workload(rng)
    raw_lora = b"".join(np.ascontiguousarray(v).view(np.uint8).tobytes() for _, v in sorted(target_lora.items()))
    gzip_lora = len(gzip.compress(raw_lora, compresslevel=6))
    zstd_lora = _zstd_size(raw_lora)

    t0 = time.perf_counter()
    manifest_lora, shards_lora = compress_revision(target_lora, base_lora, rev_id="rev-0001", step=100)
    commit_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    restored_lora = restore_revision(manifest_lora, shards_lora, base_lora)
    restore_ms = (time.perf_counter() - t1) * 1000.0

    max_err_lora = max(
        float(np.max(np.abs(target_lora[k].astype(np.float32) - restored_lora[k].astype(np.float32))))
        for k in target_lora
    )
    assert all(tensor_sha256(target_lora[k]) == tensor_sha256(restored_lora[k]) for k in target_lora)

    # 2. 5-step SFT training timeline in a .rewind repository
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        base_file = td_path / "base.safetensors"
        from .io_tensors import save_checkpoint_tensors

        save_checkpoint_tensors(base_lora, base_file)
        repo = RewindRepository(td_path)
        repo.init(base_file)

        cur = {k: v.copy() for k, v in base_lora.items()}
        total_raw_5 = 0
        total_delta_5 = 0
        for step_idx in range(1, 6):
            for name in ("model.layers.10.self_attn.q_proj.weight", "model.layers.11.self_attn.v_proj.weight"):
                noise = rng.normal(0.0, 0.0005, size=cur[name].shape).astype(np.float16)
                cur[name] = (cur[name].astype(np.float32) + noise.astype(np.float32)).astype(np.float16)
            rec = repo.commit(cur, message=f"step-{step_idx * 100}", step=step_idx * 100)
            total_raw_5 += rec.raw_bytes
            total_delta_5 += rec.delta_bytes
        v_res = repo.verify("rev-0005")
        assert v_res["bit_exact"] is True

    # 3. Sparse pruned delta (e.g. 95% zeroed gradient update)
    base_sp = {"w": rng.normal(0.0, 0.02, size=(512, 512)).astype(np.float16)}
    mask = rng.random(size=(512, 512)) < 0.05
    upd = np.where(mask, rng.normal(0.0, 0.01, size=(512, 512)), 0.0).astype(np.float16)
    target_sp = {"w": (base_sp["w"].astype(np.float32) + upd.astype(np.float32)).astype(np.float16)}
    m_sp, s_sp = compress_revision(target_sp, base_sp, rev_id="rev-0001")
    r_sp = restore_revision(m_sp, s_sp, base_sp)
    assert tensor_sha256(target_sp["w"]) == tensor_sha256(r_sp["w"])

    return {
        "lora_checkpoint": {
            "raw_bytes": manifest_lora["raw_bytes"],
            "gzip_bytes": gzip_lora,
            "zstd_bytes": zstd_lora,
            "rewind_delta_bytes": manifest_lora["delta_bytes"],
            "reduction_pct": manifest_lora["reduction_pct"],
            "ratio_x": round(manifest_lora["raw_bytes"] / max(1, manifest_lora["delta_bytes"]), 2),
            "unchanged_layers": manifest_lora["unchanged_count"],
            "changed_layers": manifest_lora["changed_count"],
            "commit_ms": round(commit_ms, 2),
            "restore_ms": round(restore_ms, 2),
            "max_abs_error": max_err_lora,
            "bit_exact": True,
        },
        "five_step_timeline": {
            "steps": 5,
            "full_copies_bytes": total_raw_5,
            "rewind_total_bytes": total_delta_5,
            "reduction_pct": safe_reduction_pct(total_raw_5, total_delta_5),
            "ratio_x": round(total_raw_5 / max(1, total_delta_5), 2),
            "bit_exact": True,
        },
        "sparse_update": {
            "raw_bytes": m_sp["raw_bytes"],
            "rewind_delta_bytes": m_sp["delta_bytes"],
            "reduction_pct": m_sp["reduction_pct"],
            "ratio_x": round(m_sp["raw_bytes"] / max(1, m_sp["delta_bytes"]), 2),
            "bit_exact": True,
        },
    }
