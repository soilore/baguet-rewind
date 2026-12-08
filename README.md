<p align="center">
  <img src="https://raw.githubusercontent.com/soilore/baguet-rewind/main/assets/baguet-rewind-banner.png" alt="BAGUET REWIND" width="100%" />
</p>

<p align="center">
  <a href="https://pypi.org/project/baguet-rewind/"><img src="https://img.shields.io/badge/release-1.1.1-059669.svg?style=flat-square" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-181717.svg?style=flat-square" alt="License" /></a>
  <a href="https://pypi.org/project/baguet-rewind/"><img src="https://img.shields.io/badge/python-3.10%2B-181717.svg?style=flat-square" alt="Python" /></a>
  <a href="https://baguet.soilore.com"><img src="https://img.shields.io/badge/engine-Baguet%201.0-D92B2B.svg?style=flat-square" alt="Powered by Baguet" /></a>
  <a href="https://huggingface.co/datasets/soilore/baguet-rewind-checkpoints"><img src="https://img.shields.io/badge/HuggingFace-Checkpoints-181717.svg?style=flat-square" alt="HF Checkpoints" /></a>
  <a href="https://www.kaggle.com/datasets/soiloretech/baguet-rewind-checkpoints"><img src="https://img.shields.io/badge/Kaggle-Dataset-181717.svg?style=flat-square" alt="Kaggle Dataset" /></a>
</p>

# `baguet-rewind` — Open-Source Git-Native Differential Checkpoints for LLM Fine-Tuning (MIT)

**Turn multi-gigabyte fine-tuning and LoRA checkpoints into tiny, bit-exact algebraic deltas — 95% to 99.99% smaller than SafeTensors, gzip, or zstd, with `BGTR-AUDIT-1.0` SHA-256 verification and zero GPU stalls.**

General-purpose compressors (`gzip`, `zstd`, `zip`) treat model checkpoints as opaque byte streams and barely shrink `float16`/`bfloat16`/`fp8` weights while forcing you to save the entire base model over and over at every training step.

`baguet-rewind` understands **tensor geometry and training lineage**. It deduplicates frozen layers in **0 bytes**, encodes modified weights as **100% lossless bit-exact algebraic deltas** against your base model, natively supports **`BF16`, `FP16`, `FP32`, and `FP8` (`F8_E4M3` / `F8_E8M0`) SafeTensors without PyTorch**, and provides a **Git-native CLI (`init`, `commit`, `log`, `diff`, `verify`, `checkout`, `list`, `pull`, `verify-pack`, `apply`, `bench`, `to-gguf`)** backed by verifiable `BGTR-AUDIT-1.0` receipts.

---

## Why `baguet-rewind` Beats Full Checkpoints and Standard Archives

- **0-Byte Content-Addressed Deduplication:** Frozen backbone layers whose SHA-256 matches the base checkpoint consume **0 bytes** in every revision.
- **100% Lossless Bit-Exact (`max_abs_error == 0.0`):** Every restored tensor matches the original checkpoint down to the last bit, verified by SHA-256 and `BGTR-AUDIT-1.0` receipts.
- **Native Zero-PyTorch `BF16` & `FP8` SafeTensors I/O:** Streams `compute_safetensors_manifest` and seeks only changed tensors on `commit` and `verify`, keeping RAM low even on 18+ GiB models.
- **Zero-Stall Async GPU Writer (`AsyncRewindSaver`):** Snapshots CPU buffers and compresses differential shards on a background thread so training never blocks on disk I/O.
- **Zero-Unpack Revision Diffs & Direct GGUF Export:** Inspect added, removed, and modified layers across steps (`baguet-rewind diff`) without decompressing weights, or export directly with `to-gguf`.

**Plan Tiers & Official Deltas:** Pulling, verifying (`BGTR-AUDIT-1.0` + Ed25519), and restoring (`apply`) any official free delta — regardless of base model size — is **100% free with zero tier limits** (`baguet>=1.0.16`).

---

## Free 2026 Differential Model Deltas (Verified `BGTR-AUDIT-1.0`)

Pull any bit-exact differential delta directly from Hugging Face via `baguet-rewind pull <name>`:

| Delta Pack | Base → Target | Full → Delta | Saved | Dedup | Dtype |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `deepseek-v4.1-flash-epistemic-lora` | `DeepSeek-V4.1-Flash-1017` → `epistemic-lora` | 6.90 GiB → 12.4 KB | -99.99% (583,355x) | 2341 / 2342 | `F8_E4M3` |
| `qwen4-35b-pi-lora` | `Qwen4-35B-A3B` → `Pi-LoRA` | 3.71 GiB → 4.67 MiB | -99.88% (814.1x) | 445 / 447 | `BF16` |
| `gpt-oss-20b-gesherel-lora` | `gpt-oss-20b` → `gesherel-gpt-oss-20b` | 3.88 GiB → 35.19 MiB | -99.12% (113.0x) | 54 / 66 | `BF16/U8` |
| `inkling-2-mini-hermes-lora` | `Inkling-2-Mini` → `Hermes-Agent-LoRA` | 18.18 GiB → 238.92 MiB | -98.72% (77.9x) | 1148 / 1244 | `BF16/F8_E4M3` |
| `deepseek-r1-14b-security-lora` | `DeepSeek-R1-Distill-14B` → `security` | 3.25 GiB → 66.25 MiB | -98.01% (50.3x) | 30 / 42 | `BF16` |
| `gemma4-26b-a4b-chat-lora` | `gemma-4-26B-A4B-it` → `Humanlike-Chat` | 1.59 GiB → 43.70 MiB | -97.31% (37.2x) | 43 / 58 | `BF16` |
| `smollm2-360m-instruct-lora` | `SmolLM2-360M-Instruct` → `instruct-lora` | 690.1 MiB → 34.18 MiB | -95.05% (20.2x) | 226 / 290 | `BF16` |

- **`deepseek-v4.1-flash-epistemic-lora`:** Epistemic calibration adapter improving factual uncertainty and truthfulness over [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) ([target](https://huggingface.co/phylobio/DeepSeek-V4.1-Flash-epistemic-lora)).
- **`qwen4-35b-pi-lora`:** Mathematical and structured reasoning LoRA over [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) ([target](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA)).
- **`gpt-oss-20b-gesherel-lora`:** Multilingual instruction-following fine-tune over [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) ([target](https://huggingface.co/alxjnz76/gesherel-gpt-oss-20b)).
- **`inkling-2-mini-hermes-lora`:** Agentic tool-use and function-calling specialization over [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) ([target](https://huggingface.co/AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA)).
- **`deepseek-r1-14b-security-lora`:** Cybersecurity vulnerability analysis and SecOps reasoning over [deepseek-ai/DeepSeek-R1-Distill-Qwen-14B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B) ([target](https://huggingface.co/Volpidash/deepseek-r1-14b-security)).
- **`gemma4-26b-a4b-chat-lora`:** Natural multi-turn conversational alignment over [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) ([target](https://huggingface.co/Carchofa/Gemma-4-26B-A4B-Humanlike-Chat)).
- **`smollm2-360m-instruct-lora`:** Lightweight edge instruction tuning over [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) ([target](https://huggingface.co/ElMagoRubio/SmolLM2-360M-Instruct-lora)).

---

## Quickstart

```bash
pip install baguet-rewind
```

```bash
# List and pull an official bit-exact 2026 delta
baguet-rewind list
baguet-rewind pull qwen4-35b-pi-lora

# Verify Ed25519 signature + BGTR-AUDIT-1.0 receipt
baguet-rewind verify-pack qwen4-35b-pi-lora

# Reconstruct the full bit-exact target SafeTensors locally
baguet-rewind apply qwen4-35b-pi-lora ./base/model-00032-of-00033.safetensors ./restored.safetensors
```

```python
from baguet_rewind import RewindRepository

repo = RewindRepository.init("./checkpoints", base_path="./base/model.safetensors")
rec = repo.commit("./step-1000/model.safetensors", message="sft step 1000", step=1000)
print(f"{rec.rev_id}: -{rec.reduction_pct}% | receipt={rec.receipt_schema}")
repo.checkout(rec.rev_id, "./restored-step-1000.safetensors")
```

---

## Complete CLI & Python API Reference

### CLI Commands

| Command | Purpose |
| :--- | :--- |
| `baguet-rewind list` | List official 2026 free deltas and locally installed packs |
| `baguet-rewind pull <name>` | Download and verify an official Ed25519 + `BGTR-AUDIT-1.0` delta |
| `baguet-rewind verify-pack <name\|dir>` | Verify manifest, shard SHA-256s, receipt, and Ed25519 signature |
| `baguet-rewind apply <name\|dir> <base> <out>` | Reconstruct bit-exact target `.safetensors` from base + delta |
| `baguet-rewind init <dir> --base <file>` | Initialize a local differential checkpoint repository |
| `baguet-rewind commit <dir> <ckpt>` | Deduplicate frozen layers and write algebraic delta shards |
| `baguet-rewind log <dir>` | Show revision history, sizes, and savings |
| `baguet-rewind diff <dir> <revA> <revB>` | Zero-unpack layer diff between two revisions |
| `baguet-rewind verify <dir> [rev]` | Verify `BGTR-AUDIT-1.0` receipt and optional base hashes |
| `baguet-rewind checkout <dir> <rev> <out>` | Restore a bit-exact `.safetensors` checkpoint from history |
| `baguet-rewind to-gguf <dir> <rev> <out>` | Export a restored checkpoint directly to `.gguf` |
| `baguet-rewind bench` | Run synthetic BF16 roundtrip benchmark (`max_abs_error == 0.0`) |

### Python API

- `list_official_deltas() -> list[dict]`
- `pull_official_delta(name, *, dest_dir=None, require_official_signature=True) -> Path`
- `verify_delta_bundle(pack_dir, *, base_path=None, verify_official=True) -> dict`
- `apply_delta_bundle(pack_dir, base_path, output_path, *, verify_official=True) -> Path`
- `RewindRepository.init(repo_dir, *, base_path=...)` / `.open(repo_dir)`
- `AsyncRewindSaver(repo, max_workers=1)`
