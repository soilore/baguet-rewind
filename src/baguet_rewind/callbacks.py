"""Lazy Hugging Face TrainerCallback adapter for zero-stall differential checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import BaguetRewindError
from .repo import AsyncRewindSaver, RewindRepository


def create_hf_callback(
    repo_dir: str | Path,
    base_path: str | Path,
    *,
    encrypt: bool = False,
    passphrase: str | None = None,
    license_key: str | None = None,
) -> Any:
    """Create a Hugging Face TrainerCallback without requiring transformers at import time."""
    try:
        from transformers import TrainerCallback  # type: ignore[import-not-found]
    except ImportError as exc:
        raise BaguetRewindError(
            "Hugging Face callback requires optional dependency: pip install 'baguet-rewind[hf]'"
        ) from exc

    repo = RewindRepository(repo_dir)
    if not repo.config_path.is_file():
        repo.init(base_path)
    saver = AsyncRewindSaver(repo)

    class _BaguetRewindTrainerCallback(TrainerCallback):  # type: ignore[misc,valid-type]
        def on_save(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
            if model is None:
                return control
            step = int(getattr(state, "global_step", 0))
            state_dict = model.state_dict()
            saver.submit(
                state_dict,
                message=f"hf-step-{step}",
                step=step,
                encrypt=encrypt,
                passphrase=passphrase,
                license_key=license_key,
            )
            return control

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            saver.close(wait=True)
            return control

    return _BaguetRewindTrainerCallback()
