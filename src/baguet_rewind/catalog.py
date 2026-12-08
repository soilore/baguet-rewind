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
    raw_bytes: int = 0
    delta_bytes: int = 0
    reduction_pct: float = 0.0
    dtype: str = "BF16"

    def file_url(self, filename: str) -> str:
        return f"https://huggingface.co/datasets/{self.hf_repo}/resolve/main/deltas/{self.name}/{filename}"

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
        local_dir = root / name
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
                "reduction_pct": spec.reduction_pct,
                "installed": (local_dir / "manifest.json").is_file(),
                "local_dir": str(local_dir),
            }
        )
    return items


def _download_bytes(url: str) -> bytes:
    if not url.startswith("https://"):
        raise RewindSecurityError("Delta pack downloads require HTTPS.")
    req = urllib.request.Request(url, headers={"User-Agent": "baguet-rewind/1.1.2"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def pull_official_delta(
    name: str,
    *,
    dest_dir: str | Path | None = None,
    require_official_signature: bool = True,
) -> Path:
    """Download, verify SHA-256 + BGTR-AUDIT-1.0 + official attestation, and install a free delta pack."""
    spec = OFFICIAL_CATALOG.get(name)
    if spec is None:
        raise RewindNotFoundError(f"Unknown official delta pack: {name}")

    target_root = Path(dest_dir).expanduser().resolve() if dest_dir else default_delta_dir().resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    final_dir = target_root / name

    with tempfile.TemporaryDirectory(prefix=f".{name}.", dir=str(target_root)) as td:
        tmp_dir = Path(td)
        use_model_repo = False
        if spec.model_repo:
            try:
                _download_bytes(spec.model_file_url("config.json"))
                manifest_bytes = _download_bytes(spec.model_file_url(f"deltas/{spec.name}/manifest.json"))
                use_model_repo = True
            except Exception:
                use_model_repo = False
        if not use_model_repo:
            manifest_bytes = _download_bytes(spec.file_url("manifest.json"))

        def _fetch_pack_file(fname: str) -> bytes:
            if use_model_repo:
                return _download_bytes(spec.model_file_url(f"deltas/{spec.name}/{fname}"))
            return _download_bytes(spec.file_url(fname))

        if spec.manifest_sha256:
            actual_sha = hashlib.sha256(manifest_bytes).hexdigest()
            if actual_sha.lower() != spec.manifest_sha256.lower():
                raise RewindSecurityError(f"Downloaded manifest SHA-256 mismatch for '{name}'.")
        (tmp_dir / "manifest.json").write_bytes(manifest_bytes)
        manifest = json.loads(manifest_bytes.decode("utf-8"))

        for fname in ("receipt.json", "attestation.json"):
            (tmp_dir / fname).write_bytes(_fetch_pack_file(fname))

        for rec in manifest.get("changed_shards") or []:
            shard_name = str(rec["filename"])
            if "/" in shard_name or "\\" in shard_name or ".." in shard_name:
                raise RewindSecurityError("Unsafe shard filename in manifest.")
            blob = _fetch_pack_file(shard_name)
            if hashlib.sha256(blob).hexdigest() != rec.get("sha256"):
                raise RewindSecurityError(f"Shard SHA-256 mismatch on '{shard_name}'.")
            (tmp_dir / shard_name).write_bytes(blob)

        verify_delta_bundle(tmp_dir, base_path=None, verify_official=require_official_signature)

        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.copytree(tmp_dir, final_dir)

    return final_dir


def resolve_delta_pack_dir(pack_or_path: str | Path, *, dest_dir: str | Path | None = None) -> Path:
    """Resolve either an explicit directory path or an installed official delta pack name."""
    candidate = Path(pack_or_path).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    root = Path(dest_dir).expanduser().resolve() if dest_dir else default_delta_dir().resolve()
    installed = root / str(pack_or_path)
    if installed.is_dir():
        return installed.resolve()
    raise RewindNotFoundError(f"Delta pack not found locally: {pack_or_path}. Run 'baguet-rewind pull {pack_or_path}' first.")
