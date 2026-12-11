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
    full_model_bytes: int = 0
    shards_total: int = 1
    shards_identical: int = 0
    shards_modified: int = 1
    tensors_total: int = 0
    tensors_identical: int = 0
    tensors_changed: int = 0
    vault_parts: tuple[tuple[str, str, int], ...] = ()

    def file_url(self, filename: str) -> str:
        return f"https://huggingface.co/datasets/{self.hf_repo}/resolve/main/deltas/{self.name}/{filename}"

    def vault_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.hf_repo}/resolve/main/deltas/{self.name}.bgtv"

    def model_file_url(self, path_in_repo: str) -> str:
        return f"https://huggingface.co/{self.model_repo}/resolve/main/{path_in_repo}"


OFFICIAL_CATALOG: Mapping[str, DeltaPackSpec] = {
    "deepseek-v4.1-flash-heretic": DeltaPackSpec(
        name="deepseek-v4.1-flash-heretic",
        description="Complete 48-shard FP8/BF16 heretic full-weight delta over deepseek-ai/DeepSeek-V4.1-Flash-1017 (510.30 GB).",
        base_model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        target_model="pqhaz/DeepSeek-V4.1-Flash-1017-heretic",
        cadence="weekly",
        model_repo="soilore/DeepSeek-V4.1-Flash-Rewind-Deltas",
        manifest_sha256="b4ddd3a548408bddeb806cd3c07f66ee23b25ccfa1e4807d15c301587f309709",
        vault_sha256="cadecff657dbec3593adddf2cad1ec582d91e8e339d0f637daeb0c114e03a475",
        vault_bytes=538686571,
        raw_bytes=510296708312,
        delta_bytes=537717577,
        reduction_pct=99.89,
        dtype="F8_E4M3",
        full_model_bytes=510296708312,
        shards_total=48,
        shards_identical=10,
        shards_modified=38,
        tensors_total=96085,
        tensors_identical=96047,
        tensors_changed=38,
    ),
    "qwen4-35b-a3b-styletune": DeltaPackSpec(
        name="qwen4-35b-a3b-styletune",
        description="Complete 33-shard BF16 StyleTune full-weight delta over OpenUncensored/Qwen4-35B-A3B-Uncensored (113.65 GB).",
        base_model="OpenUncensored/Qwen4-35B-A3B-Uncensored",
        target_model="Gryphe/Qwen4-35B-A3B-StyleTune",
        cadence="biweekly",
        model_repo="soilore/Qwen4-35B-A3B-Rewind-Deltas",
        manifest_sha256="d8b5f06ed14cd17df9ea52a2a19fc794c3190cb1d20a238171e2415d1d2b418f",
        vault_sha256="e03b030cc8fa58e9611af2fd8a96ab27368e4aa47ddf7ad98a25c8016817044a",
        vault_bytes=323936508,
        raw_bytes=113646722552,
        delta_bytes=324904337,
        reduction_pct=99.71,
        dtype="BF16",
        full_model_bytes=113646722552,
        shards_total=33,
        shards_identical=32,
        shards_modified=1,
        tensors_total=1466,
        tensors_identical=1465,
        tensors_changed=1,
    ),
    "gpt-oss-20b-heretic": DeltaPackSpec(
        name="gpt-oss-20b-heretic",
        description="Complete 9-shard BF16 heretic full-weight delta over unsloth/gpt-oss-20b-BF16 (41.83 GB).",
        base_model="unsloth/gpt-oss-20b-BF16",
        target_model="p-e-w/gpt-oss-20b-heretic",
        cadence="biweekly",
        model_repo="soilore/GPT-OSS-20B-Rewind-Deltas",
        manifest_sha256="031d663df943e191f9e102f6562ff067c58ebaeb201c9f859392fd230702d287",
        vault_sha256="aeb51f47069e3cbd4091283aa77e0c9a3f7dd25e7a453ff6df98ac79f52cdddf",
        vault_bytes=3058954360,
        raw_bytes=41829561328,
        delta_bytes=3058891973,
        reduction_pct=92.69,
        dtype="BF16",
        full_model_bytes=41829561328,
        shards_total=9,
        shards_identical=1,
        shards_modified=8,
        tensors_total=411,
        tensors_identical=377,
        tensors_changed=34,
        vault_parts=(
            ("gpt-oss-20b-heretic.part001.bgtv", "7f87bfdaae799f3fe06429665437171c2a091eee07c40bafe63c42ba77f55b70", 898659334),
            ("gpt-oss-20b-heretic.part002.bgtv", "10c7d3dd42f2ba156e217f18d2903dd74f95c2ed7076f9565c092ab513c79e8d", 892107280),
            ("gpt-oss-20b-heretic.part003.bgtv", "b44a8131915dd96e074f0889396f52608b6bce923c0cb4feb16e7ee5cb2831e3", 371548449),
        ),
    ),
    "inkling-2-mini-uncensored": DeltaPackSpec(
        name="inkling-2-mini-uncensored",
        description="Complete 26B/3.4B MoE uncensored full-weight delta over thinkingmachines/Inkling-2-Mini (19.53 GB).",
        base_model="thinkingmachines/Inkling-2-Mini",
        target_model="OpenUncensored/Inkling-2-Mini-Uncensored",
        cadence="biweekly",
        model_repo="soilore/Inkling-2-Mini-Rewind-Deltas",
        manifest_sha256="16a8af0cc974fa123dc55ab3bbcbadd9427b4ed2deda3e7fca89922958f63857",
        vault_sha256="3509f9b0ed6775a2a427ac5badaee509880ad3418bf91b8e02e8796802b85d5b",
        vault_bytes=140201918,
        raw_bytes=19526019168,
        delta_bytes=140180783,
        reduction_pct=99.28,
        dtype="BF16",
        full_model_bytes=19526019168,
        shards_total=1,
        shards_identical=0,
        shards_modified=1,
        tensors_total=1244,
        tensors_identical=1224,
        tensors_changed=20,
    ),
    "deepseek-r1-14b-abliterated": DeltaPackSpec(
        name="deepseek-r1-14b-abliterated",
        description="Complete 6-shard BF16 full-weight delta over deepseek-ai/DeepSeek-R1-Distill-Qwen-14B (29.54 GB).",
        base_model="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
        target_model="huihui-ai/DeepSeek-R1-Distill-Qwen-14B-abliterated-v2",
        cadence="biweekly",
        model_repo="soilore/DeepSeek-R1-Distill-Qwen-14B-Rewind-Deltas",
        manifest_sha256="4abf434143332f6b64459d3e2ef8db3af553e5b30dcbf3707378e23b048257f2",
        vault_sha256="7c7962cc8448b4136318b378ac1944012c62a5c7eca79055e48c7c95439c127f",
        vault_bytes=3194482881,
        raw_bytes=29540133960,
        delta_bytes=3194404916,
        reduction_pct=89.19,
        dtype="BF16",
        full_model_bytes=29540133960,
        shards_total=6,
        shards_identical=0,
        shards_modified=6,
        tensors_total=579,
        tensors_identical=485,
        tensors_changed=94,
        vault_parts=(
            ("deepseek-r1-14b-abliterated.part001.bgtv", "7831b08f08e6be849667b0fc88c18cbaeb289d931e5ae114079b035325871b3c", 898828408),
            ("deepseek-r1-14b-abliterated.part002.bgtv", "9067234ed7a0fe9dc6598d3c0a7e8688978993f7633f6efe36777b9ac4a0fd23", 892884395),
            ("deepseek-r1-14b-abliterated.part003.bgtv", "1afcf482c1e3ddc94fd4e143385546e4c5dc7da0be3a9f9192dc35917c11e705", 505369448),
        ),
    ),
    "gemma-4-26b-a4b-heretic": DeltaPackSpec(
        name="gemma-4-26b-a4b-heretic",
        description="Complete 2-shard BF16 heretic full-weight delta over google/gemma-4-26B-A4B-it (51.61 GB).",
        base_model="google/gemma-4-26B-A4B-it",
        target_model="llmfan46/gemma-4-26B-A4B-it-ultra-uncensored-heretic",
        cadence="biweekly",
        model_repo="soilore/Gemma-4-26B-A4B-Rewind-Deltas",
        manifest_sha256="c4c9b9c667681df6a4e4f85663e595f24ef6ecc0a5fcaa7ef7f15d4685353b35",
        vault_sha256="083dbca20959aea4e101f9d38a62ff292dc86828c638ab6564f68e00e78a2f92",
        vault_bytes=106311635,
        raw_bytes=51612009332,
        delta_bytes=106285846,
        reduction_pct=99.79,
        dtype="BF16",
        full_model_bytes=51612009332,
        shards_total=2,
        shards_identical=0,
        shards_modified=2,
        tensors_total=1013,
        tensors_identical=1002,
        tensors_changed=11,
    ),
    "nemotron-3.5-lightning-30b-heretic": DeltaPackSpec(
        name="nemotron-3.5-lightning-30b-heretic",
        description="Complete 16-shard BF16 Mamba-2/MoE heretic full-weight delta over nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (63.16 GB).",
        base_model="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        target_model="mlasli/Nemotron-3.5-Lightning-30B-A3B-Heretic-Uncensored-BF16",
        cadence="biweekly",
        model_repo="soilore/Nemotron-3.5-Lightning-30B-Rewind-Deltas",
        manifest_sha256="3772a9b4329cd6cb925f726107816af5661a86110f4b8f10c0efca54a42e95b3",
        vault_sha256="ccc45e921089e5d3a1f562e33365e4766acf89fdb85662584ec5bd184ee9f90b",
        vault_bytes=243732675,
        raw_bytes=63156688856,
        delta_bytes=243622485,
        reduction_pct=99.61,
        dtype="BF16",
        full_model_bytes=63156688856,
        shards_total=16,
        shards_identical=0,
        shards_modified=16,
        tensors_total=6243,
        tensors_identical=6213,
        tensors_changed=30,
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
                "raw_bytes": spec.full_model_bytes or spec.raw_bytes,
                "full_model_bytes": spec.full_model_bytes or spec.raw_bytes,
                "delta_bytes": spec.delta_bytes,
                "vault_bytes": spec.vault_bytes,
                "reduction_pct": spec.reduction_pct,
                "shards_total": spec.shards_total,
                "shards_identical": spec.shards_identical,
                "shards_modified": spec.shards_modified,
                "tensors_total": spec.tensors_total,
                "tensors_identical": spec.tensors_identical,
                "tensors_changed": spec.tensors_changed,
                "vault_parts": len(spec.vault_parts),
                "installed": installed,
                "local_path": str(vault_file if vault_file.is_file() else local_dir),
                "local_dir": str(local_dir),
            }
        )
    return items


def _download_bytes(url: str) -> bytes:
    if not url.startswith("https://"):
        raise RewindSecurityError("Delta pack downloads require HTTPS.")
    req = urllib.request.Request(url, headers={"User-Agent": "baguet-rewind/1.1.8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _download_to_file(url: str, dest_path: Path) -> str:
    if not url.startswith("https://"):
        raise RewindSecurityError("Delta pack downloads require HTTPS.")
    req = urllib.request.Request(url, headers={"User-Agent": "baguet-rewind/1.1.8"})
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
    downloaded_parts: list[tuple[Path, Path]] = []

    try:
        downloaded_sha = ""
        used_model_repo = False
        vault_rel_candidates = (
            [f"deltas/{spec.name}/{spec.name}.bgtv", f"deltas/{spec.name}.bgtv"]
            if spec.vault_parts
            else [f"deltas/{spec.name}.bgtv"]
        )
        if spec.model_repo:
            try:
                _download_bytes(spec.model_file_url("config.json"))
                for rel in vault_rel_candidates:
                    try:
                        downloaded_sha = _download_to_file(spec.model_file_url(rel), tmp_vault)
                        used_model_repo = True
                        break
                    except Exception:
                        downloaded_sha = ""
            except Exception:
                downloaded_sha = ""
        if not downloaded_sha:
            for rel in vault_rel_candidates:
                try:
                    downloaded_sha = _download_to_file(
                        f"https://huggingface.co/datasets/{spec.hf_repo}/resolve/main/{rel}",
                        tmp_vault,
                    )
                    break
                except Exception:
                    downloaded_sha = ""
        if not downloaded_sha:
            downloaded_sha = _download_to_file(spec.vault_url(), tmp_vault)

        if spec.vault_sha256 and downloaded_sha.lower() != spec.vault_sha256.lower():
            raise RewindSecurityError(f"Downloaded .bgtv vault SHA-256 mismatch for '{name}'.")

        for part_fn, part_sha, _part_sz in spec.vault_parts:
            part_final = target_root / part_fn
            part_tmp = target_root / f".{part_fn}.tmp"
            downloaded_parts.append((part_tmp, part_final))
            part_rel_candidates = [f"deltas/{spec.name}/{part_fn}", f"deltas/{part_fn}"]
            p_sha = ""
            if used_model_repo and spec.model_repo:
                for rel in part_rel_candidates:
                    try:
                        p_sha = _download_to_file(spec.model_file_url(rel), part_tmp)
                        break
                    except Exception:
                        p_sha = ""
            if not p_sha:
                for rel in part_rel_candidates:
                    try:
                        ds_part_url = f"https://huggingface.co/datasets/{spec.hf_repo}/resolve/main/{rel}"
                        p_sha = _download_to_file(ds_part_url, part_tmp)
                        break
                    except Exception:
                        p_sha = ""
            if part_sha and p_sha.lower() != part_sha.lower():
                raise RewindSecurityError(f"Downloaded vault part '{part_fn}' SHA-256 mismatch.")
            os.chmod(part_tmp, 0o644)
            os.replace(part_tmp, part_final)

        verify_delta_bundle(tmp_vault, base_path=None, verify_official=require_official_signature)
        os.chmod(tmp_vault, 0o644)
        os.replace(tmp_vault, final_vault)
    except Exception:
        tmp_vault.unlink(missing_ok=True)
        for p_tmp, _ in downloaded_parts:
            p_tmp.unlink(missing_ok=True)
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
