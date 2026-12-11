<p align="center">
  <img src="https://raw.githubusercontent.com/soilore/baguet-rewind/main/assets/baguet-rewind-banner.png" alt="BAGUET REWIND" width="100%" />
</p>

<p align="center">
  <a href="https://pypi.org/project/baguet-rewind/"><img src="https://img.shields.io/badge/release-1.1.8-059669.svg?style=flat-square" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-181717.svg?style=flat-square" alt="License" /></a>
  <a href="https://pypi.org/project/baguet-rewind/"><img src="https://img.shields.io/badge/python-3.10%2B-181717.svg?style=flat-square" alt="Python" /></a>
  <a href="https://baguet.soilore.com"><img src="https://img.shields.io/badge/engine-Baguet%201.0-D92B2B.svg?style=flat-square" alt="Powered by Baguet" /></a>
</p>

# baguet-rewind — Open-Source Git-Native Differential Checkpoints for LLM Fine-Tuning (MIT)

**Turn multi-gigabyte fine-tuning and LoRA checkpoints into tiny, bit-exact algebraic deltas — 95% to 99.99% smaller than SafeTensors, gzip, or zstd, with `BGTR-AUDIT-1.0` SHA-256 verification and zero GPU stalls.**

General-purpose compressors (`gzip`, `zstd`, `zip`) treat model checkpoints as opaque byte streams and barely shrink `float16`/`bfloat16` weights (~8% savings) while forcing you to save the entire base model over and over at every training step.

`baguet-rewind` understands **tensor geometry and training lineage**. It deduplicates frozen layers in **0 bytes**, encodes modified weights as **100% lossless bit-exact algebraic deltas** against your base model, natively supports **`BF16`, `FP16`, `FP32`, and `FP8` (`F8_E4M3` / `F8_E8M0`) SafeTensors without PyTorch**, and gives you a **Git-native CLI (`init`, `commit`, `log`, `diff`, `verify`, `checkout`, `list`, `pull`, `verify-pack`, `apply`, `bench`, `to-gguf`)** backed by verifiable `BGTR-AUDIT-1.0` receipts.

---

## Why `baguet-rewind` Beats Full Checkpoints and Standard Archives

- **0-Byte Content-Addressed Deduplication:** Frozen backbone layers whose SHA-256 matches the base checkpoint consume **0 bytes** in every revision.
- **100% Lossless Bit-Exact (`max_abs_error == 0.0`):** Every restored tensor matches the original `bfloat16`, `float16`, or `float32` checkpoint down to the last bit, verified by SHA-256 and `BGTR-AUDIT-1.0` receipts.
- **Native Zero-PyTorch `BF16` & `FP8` SafeTensors I/O + Single-File `.bgtv` Vaults + Zero Tier Limits on Official Deltas:** Reads and writes `bfloat16` and `FP8` (`F8_E4M3` / `F8_E8M0`) `.safetensors` checkpoints directly in pure NumPy without PyTorch, packages multi-shard deltas into self-contained `.bgtv` vaults with lazy mmap streaming, and imposes zero tier limits when consuming or verifying official free deltas (`baguet`).
- **Zero-Stall Async GPU Writer (`AsyncRewindSaver`):** Snapshots CPU buffers and compresses differential shards on a background thread so training never blocks on disk I/O.
- **Zero-Unpack Revision Diffs:** Inspect added, removed, and modified layers across training steps (`baguet-rewind diff rev-0001 rev-0005`) without decompressing weights.

---

## Measured Codec Benchmarks (Full SafeTensors vs. `gzip` / `zstd` vs. `baguet-rewind`)

Reproducible locally with `baguet-rewind bench`:

| Workload                            |      Raw Size |    `gzip -6` |   `zstd -19` |   `baguet-rewind` |         Saved / Error         |
| :---------------------------------- | ------------: | -----------: | -----------: | ----------------: | :---------------------------: |
| **LoRA Fine-Tune** (12 FP16 layers) |  6.29&nbsp;MB | 5.80&nbsp;MB | 5.78&nbsp;MB | **453.0&nbsp;KB** | **92.80%** (`13.89x`) · `0.0` |
| **5-Step SFT Timeline** (5 ckpts)   | 31.46&nbsp;MB |            — |            — |  **3.27&nbsp;MB** | **89.59%** (`9.61x`) · `0.0`  |
| **Sparse Update** (5% FP16)         | 524.3&nbsp;KB |            — |            — |  **46.0&nbsp;KB** | **91.22%** (`11.39x`) · `0.0` |

---

## Free 2026 Curated Differential Model Deltas (Verified `BGTR-AUDIT-1.0`)

Pull ready-to-use, bit-exact differential deltas directly from Hugging Face via `baguet-rewind pull <name>`:

| Delta Pack                           | Base Model                         |    Full Model |          Delta Size |                 Saved |             Dedup / Scope              |
| :----------------------------------- | :--------------------------------- | ------------: | ------------------: | --------------------: | :------------------------------------: |
| `deepseek-v4.1-flash-heretic`        | `DeepSeek-V4.1-Flash-1017`         | 510.30&nbsp;GB | **513.73&nbsp;MiB** | **99.89%** (`947.3x`) | 96,047/96,085 · 48&nbsp;shards · `FP8` |
| `qwen4-35b-a3b-styletune`            | `Qwen4-35B-A3B-Uncensored`         | 113.65&nbsp;GB | **308.93&nbsp;MiB** | **99.71%** (`350.8x`) |   1,465/1,466 · 33&nbsp;shards · `BF16` |
| `gpt-oss-20b-heretic`                | `gpt-oss-20b-BF16`                 |  41.83&nbsp;GB |   **2.85&nbsp;GiB** |  **92.69%** (`13.7x`) |     377/411 · 9&nbsp;shards · `BF16`   |
| `inkling-2-mini-uncensored`          | `Inkling-2-Mini`                   |  19.53&nbsp;GB | **133.71&nbsp;MiB** | **99.28%** (`139.3x`) |   1,224/1,244 · 1&nbsp;shard · `BF16`  |
| `deepseek-r1-14b-abliterated`        | `DeepSeek-R1-Distill-Qwen-14B`     |  29.54&nbsp;GB |   **2.98&nbsp;GiB** |   **89.19%** (`9.2x`) |     485/579 · 6&nbsp;shards · `BF16`   |
| `gemma-4-26b-a4b-heretic`            | `gemma-4-26B-A4B-it`               |  51.61&nbsp;GB | **101.39&nbsp;MiB** | **99.79%** (`485.4x`) |   1,002/1,013 · 2&nbsp;shards · `BF16` |
| `nemotron-3.5-lightning-30b-heretic` | `Nemotron-3.5-Lightning-30B-A3B`   |  63.16&nbsp;GB | **232.44&nbsp;MiB** | **99.61%** (`259.1x`) |  6,213/6,243 · 16&nbsp;shards · `BF16` |

- **`deepseek-v4.1-flash-heretic`**: Complete 48-shard full-weight heretic delta over `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`F8_E4M3`).
- **`qwen4-35b-a3b-styletune`**: Complete 33-shard full-weight StyleTune delta over `OpenUncensored/Qwen4-35B-A3B-Uncensored` (`BF16`).
- **`gpt-oss-20b-heretic`**: Complete 9-shard full-weight heretic delta over `unsloth/gpt-oss-20b-BF16` (`BF16`, 4-part `.bgtv` vault).
- **`inkling-2-mini-uncensored`**: Complete 26B/3.4B MoE uncensored delta over `thinkingmachines/Inkling-2-Mini` (`BF16`).
- **`deepseek-r1-14b-abliterated`**: Complete 6-shard full-weight abliterated delta over `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` (`BF16`, 4-part `.bgtv` vault).
- **`gemma-4-26b-a4b-heretic`**: Complete 2-shard full-weight heretic delta over `google/gemma-4-26B-A4B-it` (`BF16`).
- **`nemotron-3.5-lightning-30b-heretic`**: Complete 16-shard Mamba-2/MoE heretic delta over `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`BF16`).

_Total across all 7 complete models: **829.61 GB** (`829,607,843,508 B`) reduced to **7.08 GiB** (`7,606,306,769 B`, **99.08% saved**, **109.1x**) with `max_abs_error == 0.0`._

### Step-by-Step: Download, Verify, and Restore Any Complete Model

```bash
# 1. List available free 2026 delta packs
baguet-rewind list

# 2. Download and verify a complete pack (SHA-256 + BGTR-AUDIT-1.0 + official integrity check)
baguet-rewind pull qwen4-35b-a3b-styletune

# 3. Verify the downloaded bundle
baguet-rewind verify-pack qwen4-35b-a3b-styletune

# 4. Reconstruct the 100% complete bit-exact derived model directory (all shards + index/config)
baguet-rewind restore qwen4-35b-a3b-styletune ./Qwen4-35B-A3B-Uncensored ./Qwen4-35B-A3B-StyleTune
```

### Working with Multi-Part `.bgtv` Vaults

Large differential packs (`gpt-oss-20b-heretic`, `deepseek-r1-14b-abliterated`) are packaged inside a dedicated folder as a primary `.bgtv` vault plus sibling `.part001.bgtv`..`.part003.bgtv` slabs (`<= 900 MB` per file). **You never need to manually concatenate or merge `.partNNN.bgtv` files** — keep them in the same directory and pass only the primary `.bgtv` (or pack name):

```bash
# Automatic multi-part download, SHA-256 verification, and 1-command full-model restore
baguet-rewind pull gpt-oss-20b-heretic
baguet-rewind verify-pack gpt-oss-20b-heretic
baguet-rewind restore gpt-oss-20b-heretic ./gpt-oss-20b-BF16 ./gpt-oss-20b-heretic
```

```python
from baguet_rewind import restore_model_bundle

# Streams across all sibling .part001..003.bgtv files automatically in O(1) shard RAM
restore_model_bundle("./gpt-oss-20b-heretic/gpt-oss-20b-heretic.bgtv", "./gpt-oss-20b-BF16", "./gpt-oss-20b-heretic")
```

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

| Command                                   | Purpose                                                                             | Key Options                                                           |
| :---------------------------------------- | :---------------------------------------------------------------------------------- | :-------------------------------------------------------------------- |
| `baguet-rewind init <base>`               | Initialize `.rewind/` bound to a base `.safetensors` or `.npz`                      | `--dir`, `--force`                                                    |
| `baguet-rewind commit <ckpt>`             | Commit a fine-tuned checkpoint as a lossless delta + `BGTR-AUDIT-1.0` receipt       | `-m`, `--step`, `--dir`, `--encrypt`, `--passphrase`, `--license-key` |
| `baguet-rewind log`                       | List committed revisions and cumulative byte savings                                | `--dir`, `--json`                                                     |
| `baguet-rewind diff <rev_a> <rev_b>`      | Zero-unpack structural & SHA-256 tensor diff between two revisions                  | `--dir`                                                               |
| `baguet-rewind verify <rev_id>`           | Verify SHA-256 bit-exact reconstruction and `BGTR-AUDIT-1.0` receipt                | `--dir`, `--base`, `--passphrase`, `--license-key`                    |
| `baguet-rewind checkout <rev_id> <out>`   | Restore a revision bit-exact to `.safetensors` or `.npz`                            | `--dir`, `--base`, `--passphrase`, `--license-key`                    |
| `baguet-rewind list`                      | List all 7 free 2026 official differential model deltas                             | `--dir`, `--json`                                                     |
| `baguet-rewind pull <name>`               | Download and verify an official free delta pack from Hugging Face                   | `--dir`                                                               |
| `baguet-rewind verify-pack <pack>`        | Verify a delta bundle's signature, shard SHA-256s, and `BGTR-AUDIT-1.0` receipt     | `--base`, `--dir`, `--no-official`                                    |
| `baguet-rewind apply <pack> <base> <out>` | Apply a verified `.bgtv` vault or delta bundle onto a base `.safetensors` bit-exact | `--dir`, `--no-official`                                              |
| `baguet-rewind restore <pack> <base_dir> <out_dir>` | Reconstruct a 100% complete multi-shard SafeTensors model directory bit-exact | `--dir`, `--link-identical`, `--no-official`                          |
| `baguet-rewind pack <base> <ckpt> <out>`  | Compress a fine-tuned checkpoint directly into one `.bgtv` vault                    | `-m`, `--step`, `--license-key`                                       |
| `baguet-rewind export <rev_id> <out>`     | Export a `.rewind` revision as a single portable `.bgtv` vault                      | `--dir`, `--license-key`                                              |
| `baguet-rewind bench`                     | Run reproducible LoRA, timeline, and sparse delta benchmarks                        | —                                                                     |
| `baguet-rewind to-gguf <dir> <out>`       | Export a restored SafeTensors model directory to GGUF via `llama.cpp`               | `--outtype f32\|f16\|bf16\|q8_0`, `--converter`                       |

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
