<p align="center">
  <img src="https://raw.githubusercontent.com/soilore/baguet-rewind/main/assets/baguet-rewind-banner.png" alt="BAGUET REWIND" width="100%" />
</p>

<p align="center">
  <a href="https://pypi.org/project/baguet-rewind/"><img src="https://img.shields.io/badge/release-1.1.0-059669.svg?style=flat-square" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-181717.svg?style=flat-square" alt="License" /></a>
  <a href="https://pypi.org/project/baguet-rewind/"><img src="https://img.shields.io/badge/python-3.10%2B-181717.svg?style=flat-square" alt="Python" /></a>
  <a href="https://baguet.soilore.com"><img src="https://img.shields.io/badge/engine-Baguet%201.0-D92B2B.svg?style=flat-square" alt="Powered by Baguet" /></a>
</p>

# baguet-rewind — Open-Source Git-Native Differential Checkpoints for LLM Fine-Tuning (MIT)

**Turn multi-gigabyte fine-tuning and LoRA checkpoints into tiny, bit-exact algebraic deltas — 86% to 99.88% smaller than SafeTensors, gzip, or zstd, with `BGTR-AUDIT-1.0` SHA-256 verification and zero GPU stalls.**

General-purpose compressors (`gzip`, `zstd`, `zip`) treat model checkpoints as opaque byte streams and barely shrink `float16`/`bfloat16` weights (~8% savings) while forcing you to save the entire base model over and over at every training step.

`baguet-rewind` understands **tensor geometry and training lineage**. It deduplicates frozen layers in **0 bytes**, encodes modified weights as **100% lossless bit-exact algebraic deltas** against your base model, natively supports **`BF16`, `FP16`, and `FP32` SafeTensors without PyTorch**, and gives you a **Git-native CLI (`init`, `commit`, `log`, `diff`, `verify`, `checkout`, `list`, `pull`, `verify-pack`, `apply`, `bench`, `to-gguf`)** backed by verifiable `BGTR-AUDIT-1.0` receipts.

---

## Why `baguet-rewind` Beats Full Checkpoints and Standard Archives

- **0-Byte Content-Addressed Deduplication:** Frozen backbone layers whose SHA-256 matches the base checkpoint consume **0 bytes** in every revision.
- **100% Lossless Bit-Exact (`max_abs_error == 0.0`):** Every restored tensor matches the original `bfloat16`, `float16`, or `float32` checkpoint down to the last bit, verified by SHA-256 and `BGTR-AUDIT-1.0` receipts.
- **Native Zero-PyTorch `BF16` SafeTensors I/O + Selective Lazy Reads:** Reads and writes `bfloat16` `.safetensors` checkpoints directly in pure NumPy without PyTorch, and seeks only changed base tensors on `commit` and `verify`.
- **Zero-Stall Async GPU Writer (`AsyncRewindSaver`):** Snapshots CPU buffers and compresses differential shards on a background thread so training never blocks on disk I/O.
- **Zero-Unpack Revision Diffs:** Inspect added, removed, and modified layers across training steps (`baguet-rewind diff rev-0001 rev-0005`) without decompressing weights.

---

## Free 2026 Curated Differential Model Deltas (Verified `BGTR-AUDIT-1.0`)

Pull ready-to-use, bit-exact differential deltas for popular 2026 open-weight models (`Qwen4`, `Qwen3.5`, `Qwen3`, `SmolLM2`, `Gemma 3`) directly from Hugging Face via `baguet-rewind pull <name>`:

| Delta Pack | Base Model | Merged Fine-Tune / LoRA | Full SafeTensors | `baguet-rewind` Delta | Space Saved | 0-Byte Dedup Layers | Bit-Exact Receipt |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| `qwen4-35b-pi-lora` | `Qwen/Qwen4-35B-A3B` (shard-32) | `AtomicChat/Qwen4-35B-A3B-Pi-LoRA` | 3,983,512,448 B | **4,893,083 B** (4.67 MiB) | **99.88%** (`814.1x`) | 445 / 447 | `BGTR-AUDIT-1.0` (`0.0` err) |
| `qwen3-0.6b-tldr-lora` | `Qwen/Qwen3-0.6B` | `phh/Qwen3-0.6B-TLDR-Lora` | 1,503,264,768 B | **23,254,016 B** (22.18 MiB) | **98.45%** (`64.6x`) | 255 / 311 | `BGTR-AUDIT-1.0` (`0.0` err) |
| `smollm2-360m-instruct-lora` | `HuggingFaceTB/SmolLM2-360M-Instruct` | `ElMagoRubio/SmolLM2-360M-Instruct-lora` | 723,642,240 B | **35,838,692 B** (34.18 MiB) | **95.05%** (`20.2x`) | 226 / 290 | `BGTR-AUDIT-1.0` (`0.0` err) |
| `qwen3.5-0.8b-heretic-lora` | `Qwen/Qwen3.5-0.8B` | `nchapman/Qwen3.5-0.8B-Heretic-LoRA` | 1,746,882,752 B | **109,266,914 B** (104.21 MiB) | **93.75%** (`16.0x`) | 442 / 488 | `BGTR-AUDIT-1.0` (`0.0` err) |
| `gemma3-270m-titlegen-lora` | `unsloth/gemma-3-270m-it` | `HoangHa/gemma3-270m-titlegen-v4` | 536,196,352 B | **72,629,661 B** (69.27 MiB) | **86.45%** (`7.4x`) | 110 / 236 | `BGTR-AUDIT-1.0` (`0.0` err) |

*Total across all 5 checkpoints: **7.91 GiB** reduced to **234.49 MiB** (**97.10% saved**, **34.54x**) with `max_abs_error == 0.0`.*

### Step-by-Step: Download, Verify, and Apply Any Free Delta

```bash
# 1. List available free 2026 delta packs
baguet-rewind list

# 2. Download and verify a single pack (SHA-256 + BGTR-AUDIT-1.0 + official integrity check)
baguet-rewind pull qwen4-35b-pi-lora

# 3. Verify the downloaded bundle (and optionally verify full bit-exact base roundtrip)
baguet-rewind verify-pack qwen4-35b-pi-lora
baguet-rewind verify-pack qwen4-35b-pi-lora --base ./model-00032-of-00033.safetensors

# 4. Reconstruct the full bit-exact fine-tuned .safetensors checkpoint
baguet-rewind apply qwen4-35b-pi-lora ./model-00032-of-00033.safetensors ./qwen4_pi_merged.safetensors
```

---

## Measured Codec Benchmarks (Full SafeTensors vs. `gzip` / `zstd` vs. `baguet-rewind`)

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
# Bind a .rewind/ history to your base model (.safetensors or .npz, including BF16)
baguet-rewind init ./base_model.safetensors

# Commit fine-tuned checkpoints at each step (0-byte dedup + lossless delta + BGTR-AUDIT-1.0 receipt)
baguet-rewind commit ./step_100.safetensors -m "sft-step-100" --step 100
baguet-rewind commit ./step_200.safetensors -m "sft-step-200" --step 200
```

### 3. Inspect, Diff, Verify & Time-Travel

```bash
# View revision history and byte savings
baguet-rewind log
baguet-rewind log --json

# Zero-unpack diff between two checkpoints
baguet-rewind diff rev-0001 rev-0002

# Verify bit-exact SHA-256 integrity and BGTR-AUDIT-1.0 receipt
baguet-rewind verify rev-0002

# Restore any revision back to a bit-exact .safetensors file (preserving BF16/FP16/FP32)
baguet-rewind checkout rev-0002 ./restored_step_200.safetensors
```

---

## Complete CLI & Python API Reference

### All CLI Commands

| Command | Purpose | Key Options |
| :--- | :--- | :--- |
| `baguet-rewind init <base>` | Initialize `.rewind/` bound to a base `.safetensors` or `.npz` | `--dir`, `--force` |
| `baguet-rewind commit <ckpt>` | Commit a fine-tuned checkpoint as a lossless delta + `BGTR-AUDIT-1.0` receipt | `-m`, `--step`, `--dir`, `--encrypt`, `--passphrase`, `--license-key` |
| `baguet-rewind log` | List committed revisions and cumulative byte savings | `--dir`, `--json` |
| `baguet-rewind diff <rev_a> <rev_b>` | Zero-unpack structural & SHA-256 tensor diff between two revisions | `--dir` |
| `baguet-rewind verify <rev_id>` | Verify SHA-256 bit-exact reconstruction and `BGTR-AUDIT-1.0` receipt | `--dir`, `--base`, `--passphrase`, `--license-key` |
| `baguet-rewind checkout <rev_id> <out>` | Restore a revision bit-exact to `.safetensors` or `.npz` | `--dir`, `--base`, `--passphrase`, `--license-key` |
| `baguet-rewind list` | List all 5 free 2026 official differential model deltas | `--dir`, `--json` |
| `baguet-rewind pull <name>` | Download and verify an official free delta pack from Hugging Face | `--dir` |
| `baguet-rewind verify-pack <pack>` | Verify a delta bundle's signature, shard SHA-256s, and `BGTR-AUDIT-1.0` receipt | `--base`, `--dir`, `--no-official` |
| `baguet-rewind apply <pack> <base> <out>` | Apply a verified delta bundle onto a base `.safetensors` bit-exact | `--dir`, `--no-official` |
| `baguet-rewind bench` | Run reproducible LoRA, timeline, and sparse delta benchmarks | — |
| `baguet-rewind to-gguf <dir> <out>` | Export a restored SafeTensors model directory to GGUF via `llama.cpp` | `--outtype f32\|f16\|bf16\|q8_0`, `--converter` |

### Zero-Stall Async Training Integration (Python)

```python
from baguet_rewind import RewindRepository, AsyncRewindSaver

repo = RewindRepository("./my_training_run")
repo.init("./base_model.safetensors")

with AsyncRewindSaver(repo) as saver:
    for step in (100, 200, 300):
        # Snapshots tensors and writes differential shards in the background
        saver.submit(model.state_dict(), message=f"sft-step-{step}", step=step)

# Verify and restore any step bit-exact
assert repo.verify("rev-0002")["bit_exact"] is True
repo.checkout("rev-0002", "./restored_step_200.safetensors")
```

### Hugging Face `Trainer` Callback (`baguet-rewind[hf]`)

```python
from baguet_rewind import RewindRepository
from baguet_rewind.callbacks import create_hf_callback

repo = RewindRepository("./hf_run")
repo.init("./base_model.safetensors")
callback = create_hf_callback(repo)
# Pass callbacks=[callback] to transformers.Trainer(...)
```

### Export Restored Checkpoints to `llama.cpp` GGUF

```bash
baguet-rewind to-gguf ./restored_model_dir ./model-f16.gguf --outtype f16
```

---

## Powered by Baguet

`baguet-rewind` is an open-source MIT project built on top of **[Baguet 1.0](https://baguet.soilore.com)** — the lossless compressed-memory and zero-decompression compute engine.

- **Website:** [baguet.soilore.com](https://baguet.soilore.com)
- **Documentation:** [baguet.soilore.com/legal/guide](https://baguet.soilore.com/legal/guide)
- **Core SDK Repository:** [github.com/soilore/baguet](https://github.com/soilore/baguet)
- **Delta Checkpoints Hub (Hugging Face):** [huggingface.co/datasets/soilore/baguet-rewind-checkpoints](https://huggingface.co/datasets/soilore/baguet-rewind-checkpoints)
- **Delta Checkpoints & Notebook (Kaggle):** [kaggle.com/datasets/soiloretech/baguet-rewind-checkpoints](https://www.kaggle.com/datasets/soiloretech/baguet-rewind-checkpoints)

## License

`baguet-rewind` is released under the [MIT License](LICENSE).
