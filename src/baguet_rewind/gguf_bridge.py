"""Safe subprocess bridge for converting restored SafeTensors checkpoints to GGUF."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from .errors import BaguetRewindError, RewindSecurityError
from .io_tensors import safe_resolve_path

ALLOWED_GGUF_OUTTYPES = frozenset({"f32", "f16", "bf16", "q8_0"})


def find_gguf_converter(explicit_script: str | Path | None = None) -> Path | None:
    """Locate llama.cpp convert_hf_to_gguf.py safely without shell expansion."""
    if explicit_script is not None:
        return safe_resolve_path(explicit_script, must_exist=True)
    for candidate in (
        Path.cwd() / "convert_hf_to_gguf.py",
        Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
    ):
        if candidate.is_file() and not candidate.is_symlink():
            return candidate.resolve()
    on_path = shutil.which("convert_hf_to_gguf.py")
    if on_path:
        return Path(on_path).resolve()
    return None


def export_to_gguf(
    model_dir: str | Path,
    out_gguf: str | Path,
    *,
    outtype: str = "f16",
    converter_script: str | Path | None = None,
) -> Path:
    """Invoke llama.cpp's GGUF converter with shell=False and strict outtype whitelist."""
    norm_outtype = str(outtype or "").strip().lower()
    if norm_outtype not in ALLOWED_GGUF_OUTTYPES:
        raise RewindSecurityError(
            f"Unsupported --outtype '{outtype}'. Allowed: {', '.join(sorted(ALLOWED_GGUF_OUTTYPES))}."
        )
    src_raw = str(model_dir)
    if "\x00" in src_raw:
        raise RewindSecurityError("Model path contains NUL byte.")
    src_path = Path(src_raw).expanduser()
    if src_path.is_symlink() or not src_path.exists():
        raise RewindSecurityError("Model directory/file must exist and must not be a symlink.")

    out_path = safe_resolve_path(out_gguf, must_exist=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    converter = find_gguf_converter(converter_script)
    if converter is None:
        raise BaguetRewindError(
            "llama.cpp converter (convert_hf_to_gguf.py) was not found. "
            "Pass --converter /path/to/convert_hf_to_gguf.py to export GGUF."
        )

    cmd = [
        sys.executable,
        str(converter),
        str(src_path.resolve()),
        "--outfile",
        str(out_path),
        "--outtype",
        norm_outtype,
    ]
    subprocess.run(cmd, shell=False, check=True)
    return out_path
