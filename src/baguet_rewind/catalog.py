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
    manifest_sha256: str = ""
    raw_bytes: int = 0
    delta_bytes: int = 0
    reduction_pct: float = 0.0
    dtype: str = "BF16"

    def file_url(self, filename: str) -> str:
        return f"https://huggingface.co/datasets/{self.hf_repo}/resolve/main/deltas/{self.name}/{filename}"


OFFICIAL_CATALOG: Mapping[str, DeltaPackSpec] = {
    "qwen4-35b-pi-lora": DeltaPackSpec(
        name="qwen4-35b-pi-lora",
        description="Qwen4-35B-A3B Pi LoRA (merged BF16 attention update over Qwen/Qwen4-35B-A3B shard-32).",
        base_model="Qwen/Qwen4-35B-A3B",
        target_model="AtomicChat/Qwen4-35B-A3B-Pi-LoRA",
        cadence="biweekly",
        manifest_sha256="77b69573e5f032502cc10d435659d4afdb8003f65fb60bb8beefd08f4e63c0d9",
        raw_bytes=3983512448,
        delta_bytes=4893083,
        reduction_pct=99.88,
    ),
    "qwen3.5-0.8b-heretic-lora": DeltaPackSpec(
        name="qwen3.5-0.8b-heretic-lora",
        description="Qwen3.5-0.8B Heretic LoRA (merged BF16 rank-3 ablation over Qwen/Qwen3.5-0.8B).",
        base_model="Qwen/Qwen3.5-0.8B",
        target_model="nchapman/Qwen3.5-0.8B-Heretic-LoRA",
        cadence="biweekly",
        manifest_sha256="49281defb70faee3f016cedb7d4f157ff231307eb6238b9fc1f32f4a0d957124",
        raw_bytes=1746882752,
        delta_bytes=109266914,
        reduction_pct=93.75,
    ),
    "qwen3-0.6b-tldr-lora": DeltaPackSpec(
        name="qwen3-0.6b-tldr-lora",
        description="Qwen3-0.6B TLDR Summarization LoRA (merged BF16 rank-8 q/v_proj over Qwen/Qwen3-0.6B).",
        base_model="Qwen/Qwen3-0.6B",
        target_model="phh/Qwen3-0.6B-TLDR-Lora",
        cadence="monthly",
        manifest_sha256="6c896932b2b26d0da54cef730af5ee1ed606a3cff73ba93dc0da8f508aa089c8",
        raw_bytes=1503264768,
        delta_bytes=23254016,
        reduction_pct=98.45,
    ),
    "smollm2-360m-instruct-lora": DeltaPackSpec(
        name="smollm2-360m-instruct-lora",
        description="SmolLM2-360M-Instruct LoRA (merged BF16 rank-8 q/v_proj over HuggingFaceTB/SmolLM2-360M-Instruct).",
        base_model="HuggingFaceTB/SmolLM2-360M-Instruct",
        target_model="ElMagoRubio/SmolLM2-360M-Instruct-lora",
        cadence="monthly",
        manifest_sha256="b0679abcda864aabd7c5fd00b0ef97cfff864c16b62755cdb4f1a8a079ce60d8",
        raw_bytes=723642240,
        delta_bytes=35838692,
        reduction_pct=95.05,
    ),
    "gemma3-270m-titlegen-lora": DeltaPackSpec(
        name="gemma3-270m-titlegen-lora",
        description="Gemma-3-270M TitleGen LoRA (merged BF16 rank-32 adapter over unsloth/gemma-3-270m-it).",
        base_model="unsloth/gemma-3-270m-it",
        target_model="HoangHa/gemma3-270m-titlegen-v4",
        cadence="monthly",
        manifest_sha256="9d90a11c4a9f24efebbfdf66f024e6d67e162dc941270a200ad8757071663757",
        raw_bytes=536196352,
        delta_bytes=72629661,
        reduction_pct=86.45,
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
    req = urllib.request.Request(url, headers={"User-Agent": "baguet-rewind/1.1.0"})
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
        manifest_bytes = _download_bytes(spec.file_url("manifest.json"))
        if spec.manifest_sha256:
            actual_sha = hashlib.sha256(manifest_bytes).hexdigest()
            if actual_sha.lower() != spec.manifest_sha256.lower():
                raise RewindSecurityError(f"Downloaded manifest SHA-256 mismatch for '{name}'.")
        (tmp_dir / "manifest.json").write_bytes(manifest_bytes)
        manifest = json.loads(manifest_bytes.decode("utf-8"))

        for fname in ("receipt.json", "attestation.json"):
            (tmp_dir / fname).write_bytes(_download_bytes(spec.file_url(fname)))

        for rec in manifest.get("changed_shards") or []:
            shard_name = str(rec["filename"])
            if "/" in shard_name or "\\" in shard_name or ".." in shard_name:
                raise RewindSecurityError("Unsafe shard filename in manifest.")
            blob = _download_bytes(spec.file_url(shard_name))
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
