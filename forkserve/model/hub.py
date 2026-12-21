"""Resolve the local Qwen checkpoint and its generation stop tokens."""

import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID: str = "Qwen/Qwen2.5-0.5B-Instruct"
# Pinned Hub commit: the regression baseline must not drift with upstream changes.
MODEL_REVISION: str = "7ae557604adf67be50417f59c2c2f167def9a775"
REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)
MODEL_DIR_ENV: str = "FORKSERVE_MODEL_DIR"


def _require_files(path: Path) -> Path:
    """Return path if it holds every required file, else name the missing ones."""
    missing = [name for name in REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        raise ValueError(f"Missing required model files in {path}: {', '.join(missing)}")
    return path


def resolve_model_dir(local_only: bool = False) -> Path:
    """Find the configured checkpoint or resolve a Hub snapshot."""
    configured = os.environ.get(MODEL_DIR_ENV)
    if configured is not None:
        return _require_files(Path(configured))
    try:
        snapshot = snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            allow_patterns=list(REQUIRED_FILES),
            local_files_only=local_only,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not resolve {MODEL_ID}; download it manually and set {MODEL_DIR_ENV}."
        ) from exc
    # A partial or interrupted download must not count as an available model.
    return _require_files(Path(snapshot))


def load_stop_ids(model_dir: str | os.PathLike[str]) -> tuple[int, ...]:
    """Read the end-of-sequence token IDs from generation configuration."""
    path = Path(model_dir) / "generation_config.json"
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    value = data.get("eos_token_id") if isinstance(data, dict) else None
    values = [value] if type(value) is int else value
    if (
        not isinstance(values, list)
        or not values
        or any(type(item) is not int or item < 0 for item in values)
    ):
        raise ValueError("eos_token_id must be a nonnegative integer or nonempty list of them")
    return tuple(values)
