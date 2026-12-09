"""Official Soilore 2026 differential model delta catalog and pull helper."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .errors import RewindNotFoundError, RewindSecurityError
from .repo import verify_delta_bundle

DEFAULT_HF_REPO = "soilore/baguet-rewind-checkpoints"


@dataclass(frozen=True)
class DeltaPackSpec:
    name: str
    description: str
    base_model: str
    target_model: str
    cadence: str
    hf_repo: str = DEFAULT_HF_REPO
    model_repo: str = ""
    manifest_sha256: str = ""
    vault_sha256: str = ""
    vault_bytes: int = 0
    raw_bytes: int = 0
    delta_bytes: int = 0
    reduction_pct: float = 0.0
    dtype: str = "BF16"

    def file_url(self, filename: str) -> str:
        return f"https://huggingface.co/datasets/{self.hf_repo}/resolve/main/deltas/{self.name}/{filename}"

    def vault_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.hf_repo}/resolve/main/deltas/{self.name}.bgtv"

    def model_file_url(self, path_in_repo: str) -> str:
        return f"https://huggingface.co/{self.model_repo}/resolve/main/{path_in_repo}"


OFFICIAL_CATALOG: Mapping[str, DeltaPackSpec] = {
    "deepseek-v4.1-flash-epistemic-lora": DeltaPackSpec(
        name="deepseek-v4.1-flash-epistemic-lora",
        description="Epistemic calibration LoRA over DeepSeek-V4.1-Flash-1017 (FP8 E4M3FN shared expert update on shard-17).",
        base_model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        target_model="phylobio/DeepSeek-V4.1-Flash-epistemic-lora",
        cadence="weekly",
        model_repo="soilore/DeepSeek-V4.1-Flash-Rewind-Deltas",
        manifest_sha256="7a45b216752e926c8fd60e0230493cffcbca97ca975e927f435ad964915c6157",
        vault_sha256="d2034787b23246d252814091b399cec82d2f0b702991213cf9f6cc4fa9bd7267",
        vault_bytes=211138,
        raw_bytes=7405694680,
        delta_bytes=12695,
        reduction_pct=99.99,
        dtype="F8_E4M3",
    ),
    "qwen4-35b-pi-lora": DeltaPackSpec(
        name="qwen4-35b-pi-lora",
        description="Mathematical and reasoning Pi LoRA over Qwen/Qwen4-35B-A3B (merged BF16 attention update on shard-32).",
        base_model="Qwen/Qwen4-35B-A3B",
        target_model="AtomicChat/Qwen4-35B-A3B-Pi-LoRA",
        cadence="biweekly",
        model_repo="soilore/Qwen4-35B-A3B-Rewind-Deltas",
        manifest_sha256="77b69573e5f032502cc10d435659d4afdb8003f65fb60bb8beefd08f4e63c0d9",
        vault_sha256="6280cd028181772f2dd270441f01e24e19694da847e0155aaf8baacc0c93ebc5",
        vault_bytes=4936527,
        raw_bytes=3983512448,
        delta_bytes=4893083,
        reduction_pct=99.88,
        dtype="BF16",
    ),
    "gpt-oss-20b-gesherel-lora": DeltaPackSpec(
        name="gpt-oss-20b-gesherel-lora",
        description="Multilingual and instruction tuning LoRA over openai/gpt-oss-20b (attention projections on shard-2).",
        base_model="openai/gpt-oss-20b",
        target_model="alxjnz76/gesherel-gpt-oss-20b",
        cadence="biweekly",
        model_repo="soilore/GPT-OSS-20B-Rewind-Deltas",
        manifest_sha256="fffc62f66bdea9da56fa0e07c2fa795a5feada11814fa57b7542afbc861292d8",
        vault_sha256="5fcccf4bd2d0bdf0d5f79d39cae9e7896002ca834f17e94ac6b3b7c3c246f2b4",
        vault_bytes=35858542,
        raw_bytes=4170334656,
        delta_bytes=36904164,
        reduction_pct=99.12,
        dtype="BF16/U8",
    ),
    "inkling-2-mini-hermes-lora": DeltaPackSpec(
        name="inkling-2-mini-hermes-lora",
        description="Hermes agentic tool-use and function-calling LoRA over thinkingmachines/Inkling-2-Mini.",
        base_model="thinkingmachines/Inkling-2-Mini",
        target_model="AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA",
        cadence="biweekly",
        model_repo="soilore/Inkling-2-Mini-Rewind-Deltas",
        manifest_sha256="5e0a2b112cd7f8739c09ccd52021d36374dc8e076dbfa9a1b2a85749eaae3f54",
        vault_sha256="a1b16cf76d3897359ed288ad30139324a52efc6281af4b5dec3bb22ed91b0c47",
        vault_bytes=249681848,
        raw_bytes=19525870752,
        delta_bytes=250523775,
        reduction_pct=98.72,
        dtype="BF16/F8_E4M3",
    ),
    "deepseek-r1-14b-security-lora": DeltaPackSpec(
        name="deepseek-r1-14b-security-lora",
        description="Cybersecurity vulnerability analysis and SecOps LoRA over deepseek-ai/DeepSeek-R1-Distill-Qwen-14B (shard-4).",
        base_model="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        target_model="Volpidash/deepseek-r1-14b-security",
        cadence="biweekly",
        model_repo="soilore/DeepSeek-R1-Distill-Qwen-14B-Rewind-Deltas",
        manifest_sha256="a6377b2bd206a306145096d49d1a2cfdf918e26b036ee7026a6be99a5fd667d5",
        vault_sha256="badd16711467423d4009683ad1777785f6ef5182f28995533ab5c2dec3abf159",
        vault_bytes=69477033,
        raw_bytes=3491893248,
        delta_bytes=69471591,
        reduction_pct=98.01,
        dtype="BF16",
    ),
    "gemma4-26b-a4b-chat-lora": DeltaPackSpec(
        name="gemma4-26b-a4b-chat-lora",
        description="Natural conversational alignment LoRA over google/gemma-4-26B-A4B-it (shard-2).",
        base_model="google/gemma-4-26B-A4B-it",
        target_model="Carchofa/Gemma-4-26B-A4B-Humanlike-Chat",
        cadence="biweekly",
        model_repo="soilore/Gemma-4-26B-A4B-Rewind-Deltas",
        manifest_sha256="e08d076c1823b74a1c79c559b91d9b7be35962219162db7e2d50f2c7a2590fe4",
        vault_sha256="9f71d498b89bf38c45cefdd17bdd50f7fffc8624c79db0e36f55f3065edcf74c",
        vault_bytes=45825556,
        raw_bytes=1704755712,
        delta_bytes=45819032,
        reduction_pct=97.31,
        dtype="BF16",
    ),
    "smollm2-360m-instruct-lora": DeltaPackSpec(
        name="smollm2-360m-instruct-lora",
        description="Compact edge instruction-following LoRA over HuggingFaceTB/SmolLM2-360M-Instruct.",
        base_model="HuggingFaceTB/SmolLM2-360M-Instruct",
        target_model="ElMagoRubio/SmolLM2-360M-Instruct-lora",
        cadence="monthly",
        model_repo="soilore/SmolLM2-360M-Rewind-Deltas",
        manifest_sha256="b0679abcda864aabd7c5fd00b0ef97cfff864c16b62755cdb4f1a8a079ce60d8",
        vault_sha256="88a7be088fc9d4c2c83632fd3669fba470a281be04528c372a9bff3e6f0acbd9",
        vault_bytes=35493981,
        raw_bytes=723642240,
        delta_bytes=35838692,
        reduction_pct=95.05,
        dtype="BF16",
    ),
}


def default_delta_dir() -> Path:
    env_dir = os.environ.get("BAGUET_REWIND_HOME", "").strip()
    base = Path(env_dir).expanduser() if env_dir else (Path.home() / ".baguet-rewind" / "deltas")
    base.mkdir(parents=True, exist_ok=True)
    return base


def list_official_deltas(*, dest_dir: str | Path | None = None) -> list[dict[str, Any]]:
    root = Path(dest_dir).expanduser().resolve() if dest_dir else default_delta_dir().resolve()
    items: list[dict[str, Any]] = []
    for name, spec in OFFICIAL_CATALOG.items():
        vault_file = root / f"{name}.bgtv"
        local_dir = root / name
        installed = vault_file.is_file() or (local_dir / "manifest.json").is_file()
        items.append(
            {
                "name": spec.name,
                "description": spec.description,
                "base_model": spec.base_model,
                "target_model": spec.target_model,
                "cadence": spec.cadence,
                "dtype": spec.dtype,
                "raw_bytes": spec.raw_bytes,
                "delta_bytes": spec.delta_bytes,
                "vault_bytes": spec.vault_bytes,
                "reduction_pct": spec.reduction_pct,
                "installed": installed,
                "local_path": str(vault_file if vault_file.is_file() else local_dir),
                "local_dir": str(local_dir),
            }
        )
    return items


def _download_bytes(url: str) -> bytes:
    if not url.startswith("https://"):
        raise RewindSecurityError("Delta pack downloads require HTTPS.")
    req = urllib.request.Request(url, headers={"User-Agent": "baguet-rewind/1.1.6"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _download_to_file(url: str, dest_path: Path) -> str:
    if not url.startswith("https://"):
        raise RewindSecurityError("Delta pack downloads require HTTPS.")
    req = urllib.request.Request(url, headers={"User-Agent": "baguet-rewind/1.1.6"})
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            h.update(chunk)
    return h.hexdigest()


def pull_official_delta(
    name: str,
    *,
    dest_dir: str | Path | None = None,
    require_official_signature: bool = True,
) -> Path:
    """Download, verify SHA-256 + BGTR-AUDIT-1.0 + official attestation, and install a single-file .bgtv delta vault."""
    spec = OFFICIAL_CATALOG.get(name)
    if spec is None:
        raise RewindNotFoundError(f"Unknown official delta pack: {name}")

    target_root = Path(dest_dir).expanduser().resolve() if dest_dir else default_delta_dir().resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    final_vault = target_root / f"{name}.bgtv"
    tmp_vault = target_root / f".{name}.bgtv.tmp"

    try:
        downloaded_sha = ""
        if spec.model_repo:
            try:
                _download_bytes(spec.model_file_url("config.json"))
                downloaded_sha = _download_to_file(spec.model_file_url(f"deltas/{spec.name}.bgtv"), tmp_vault)
            except Exception:
                downloaded_sha = ""
        if not downloaded_sha:
            downloaded_sha = _download_to_file(spec.vault_url(), tmp_vault)

        if spec.vault_sha256 and downloaded_sha.lower() != spec.vault_sha256.lower():
            raise RewindSecurityError(f"Downloaded .bgtv vault SHA-256 mismatch for '{name}'.")

        verify_delta_bundle(tmp_vault, base_path=None, verify_official=require_official_signature)
        os.chmod(tmp_vault, 0o644)
        os.replace(tmp_vault, final_vault)
    except Exception:
        tmp_vault.unlink(missing_ok=True)
        raise

    return final_vault


def resolve_delta_pack(pack_or_path: str | Path, *, dest_dir: str | Path | None = None) -> Path:
    """Resolve an explicit .bgtv vault, directory path, or installed official delta pack name."""
    candidate = Path(pack_or_path).expanduser()
    if candidate.is_file() or candidate.is_dir():
        return candidate.resolve()
    root = Path(dest_dir).expanduser().resolve() if dest_dir else default_delta_dir().resolve()
    raw = str(pack_or_path)
    vault_candidate = root / (raw if raw.endswith(".bgtv") else f"{raw}.bgtv")
    if vault_candidate.is_file():
        return vault_candidate.resolve()
    installed = root / raw
    if installed.is_dir():
        return installed.resolve()
    raise RewindNotFoundError(f"Delta pack not found locally: {pack_or_path}. Run 'baguet-rewind pull {pack_or_path}' first.")


resolve_delta_pack_dir = resolve_delta_pack
