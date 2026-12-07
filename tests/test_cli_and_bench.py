from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from baguet_rewind.cli import main as cli_main
from baguet_rewind.io_tensors import save_checkpoint_tensors


def test_cli_end_to_end_and_bench(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(404)
    base = {
        "backbone": rng.normal(0.0, 0.02, size=(64, 64)).astype(np.float16),
        "head": rng.normal(0.0, 0.02, size=(32, 32)).astype(np.float16),
    }
    base_file = tmp_path / "base.safetensors"
    save_checkpoint_tensors(base, base_file)

    ft1 = {
        "backbone": base["backbone"].copy(),
        "head": (base["head"].astype(np.float32) + 0.001).astype(np.float16),
    }
    ft1_file = tmp_path / "ft1.safetensors"
    save_checkpoint_tensors(ft1, ft1_file)

    ws = str(tmp_path / "ws")
    assert cli_main(["init", str(base_file), "--dir", ws]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    assert cli_main(["commit", str(ft1_file), "-m", "lora-step-1", "--step", "10", "--dir", ws]) == 0
    c_out = json.loads(capsys.readouterr().out)
    assert c_out["rev_id"] == "rev-0001"

    assert cli_main(["log", "--dir", ws]) == 0
    assert "rev-0001" in capsys.readouterr().out

    assert cli_main(["log", "--dir", ws, "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["revisions"]) == 1

    assert cli_main(["diff", "rev-0001", "rev-0001", "--dir", ws]) == 0
    assert json.loads(capsys.readouterr().out)["modified"] == []

    assert cli_main(["verify", "rev-0001", "--dir", ws]) == 0
    assert json.loads(capsys.readouterr().out)["bit_exact"] is True

    out_co = tmp_path / "checked_out.safetensors"
    assert cli_main(["checkout", "rev-0001", str(out_co), "--dir", ws]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert out_co.is_file()

    assert cli_main(["bench"]) == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert bench_out["lora_checkpoint"]["bit_exact"] is True
    assert bench_out["lora_checkpoint"]["max_abs_error"] == 0.0
    assert bench_out["lora_checkpoint"]["reduction_pct"] >= 85.0
