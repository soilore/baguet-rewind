<p align="center">
  <img src="https://raw.githubusercontent.com/soilore/baguet-rewind/main/assets/baguet-rewind-banner.png" alt="BAGUET REWIND" width="100%" />
</p>

# baguet-rewind — Open-Source Git-Native Differential Checkpoints for LLM Fine-Tuning (MIT)

**Turn multi-gigabyte fine-tuning and LoRA checkpoints into tiny, bit-exact algebraic deltas — 90%–99% smaller than SafeTensors, gzip, or zstd, with SHA-256 verification and zero GPU stalls.**

[![Release](https://img.shields.io/badge/release-1.0.0-059669.svg?style=flat-square)](https://pypi.org/project/baguet-rewind/)
[![License](https://img.shields.io/badge/license-MIT-181717.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-181717.svg?style=flat-square)](https://pypi.org/project/baguet-rewind/)
[![Powered by Baguet](https://img.shields.io/badge/engine-Baguet%201.0-D92B2B.svg?style=flat-square)](https://baguet.soilore.com)

General-purpose compressors (`gzip`, `zstd`, `zip`) treat model checkpoints as opaque byte streams and barely shrink `float16`/`bfloat16` weights (~8% savings) while forcing you to save the entire base model over and over at every training step.

`baguet-rewind` understands **tensor geometry and training lineage**. It deduplicates frozen layers in **0 bytes**, encodes modified weights as **100% lossless bit-exact algebraic deltas** against your base model, and gives you a **Git-native CLI (`init`, `commit`, `log`, `diff`, `checkout`, `verify`)** with **zero PyTorch required**.

---

## Why `baguet-rewind` Beats Full Checkpoints and Standard Archives

- **0-Byte Content-Addressed Deduplication:** Frozen backbone layers whose SHA-256 matches the base checkpoint consume **0 bytes** in every revision.
- **100% Lossless Bit-Exact (`max_abs_error == 0.0`):** Every restored tensor matches the original `float16`, `bfloat16`, or `float32` checkpoint down to the last bit, verified by SHA-256 on checkout.
- **Zero-Stall Async GPU Writer (`AsyncRewindSaver`):** Snapshots CPU buffers and compresses differential shards on a background thread so training never blocks on disk I/O.
- **Zero-Unpack Revision Diffs:** Inspect added, removed, and modified layers across training steps (`baguet-rewind diff rev-0001 rev-0005`) without decompressing weights.
- **Zero Heavy Runtime:** Works standalone with `numpy` + `safetensors` (optional lazy adapters for Hugging Face `Trainer` and `llama.cpp` GGUF export).

---

## Measured Benchmarks (Full SafeTensors vs. `gzip` / `zstd` vs. `baguet-rewind`)

Reproducible locally with `baguet-rewind bench`:

| Workload | Full SafeTensors | `gzip -6` | `zstd -19` | `baguet-rewind` | Space Saved | Bit-Exact (`max_abs_error`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **LoRA Fine-Tune Checkpoint** (12 FP16 layers) | 6,291,456 B | 5,800,707 B *(7.8%)* | 5,779,119 B *(8.1%)* | **453,030 B** | **92.80%** (`13.89x`) | **0.0** (11.56 ms restore) |
| **5-Step SFT Training Timeline** (5 checkpoints) | 31,457,280 B | — | — | **3,274,259 B** | **89.59%** (`9.61x`) | **0.0** |
| **Sparse Weight Update** (5% modified FP16) | 524,288 B | — | — | **46,019 B** | **91.22%** (`11.39x`) | **0.0** |

---

## Quickstart: Git-Native Checkpoints in 30 Seconds

### 1. Install

```bash
pip install baguet-rewind
```

### 2. Initialize & Commit Checkpoints

```bash
# Bind a .rewind/ history to your base model
baguet-rewind init ./base_model.safetensors

# Commit fine-tuned checkpoints at each step (0-byte dedup + lossless delta)
baguet-rewind commit ./step_100.safetensors -m "sft-step-100" --step 100
baguet-rewind commit ./step_200.safetensors -m "sft-step-200" --step 200
```

### 3. Inspect, Diff, Verify & Time-Travel

```bash
# View revision history and byte savings
baguet-rewind log

# Zero-unpack diff between two checkpoints
baguet-rewind diff rev-0001 rev-0002

# Verify bit-exact SHA-256 integrity
baguet-rewind verify rev-0002

# Restore any revision back to a bit-exact .safetensors file
baguet-rewind checkout rev-0002 ./restored_step_200.safetensors
```

---

## Zero-Stall Async Training Integration (Python)

```python
from baguet_rewind import AsyncRewindSaver, RewindRepository

repo = RewindRepository("./run-01")
repo.init("./base_model.safetensors")

with AsyncRewindSaver(repo) as saver:
    for step in (100, 200, 300):
        # Non-blocking: copies weights and writes differential delta in background
        saver.submit(model_state_dict, message=f"step-{step}", step=step)
```

Optional Hugging Face `Trainer` callback (`pip install "baguet-rewind[hf]"`):

```python
from baguet_rewind.callbacks import create_hf_callback

cb = create_hf_callback("./run-01", "./base_model.safetensors")
# Pass callbacks=[cb] to transformers.Trainer
```

---

## Optional GGUF Export

After checking out any revision back to SafeTensors, convert directly via `llama.cpp`:

```bash
baguet-rewind to-gguf ./restored_dir ./model-f16.gguf --outtype f16 --converter /path/to/convert_hf_to_gguf.py
```

---

## Powered by Baguet

`baguet-rewind` is an open-source MIT project built on top of **[Baguet 1.0](https://baguet.soilore.com)** — the lossless compressed-memory and algebraic delta engine.

- **Website:** [baguet.soilore.com](https://baguet.soilore.com)
- **Documentation:** [baguet.soilore.com/legal/guide](https://baguet.soilore.com/legal/guide)
- **Core SDK Repository:** [github.com/soilore/baguet](https://github.com/soilore/baguet)
- **Sample 5-Step Checkpoint Timeline (Hugging Face):** [huggingface.co/datasets/soilore/baguet-rewind-checkpoints](https://huggingface.co/datasets/soilore/baguet-rewind-checkpoints)
- **Sample 5-Step Checkpoint Timeline (Kaggle):** [kaggle.com/datasets/soiloretech/baguet-rewind-checkpoints](https://www.kaggle.com/datasets/soiloretech/baguet-rewind-checkpoints)

## License

`baguet-rewind` is released under the [MIT License](LICENSE).
