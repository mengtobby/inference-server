"""Shared fixtures.

torch and transformers take many seconds to import on a busy laptop, so this file imports them only
inside the fixtures that need them. Pure-Python tests (KV cache, scheduler) then start instantly.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from transformers import PreTrainedModel

    from forkserve.model.config import ModelConfig
    from forkserve.model.loader import ModelWeights
    from forkserve.model.tokenizer import Tokenizer


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip `model` tests when the real checkpoint is not on this machine."""
    marked = [item for item in items if item.get_closest_marker("model")]
    if not marked:
        return
    from forkserve.model.hub import resolve_model_dir

    try:
        resolve_model_dir(local_only=True)
    except Exception as exc:
        skip = pytest.mark.skip(reason=f"real model checkpoint unavailable locally: {exc}")
        for item in marked:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def model_dir() -> Path:
    from forkserve.model.hub import resolve_model_dir

    return resolve_model_dir(local_only=True)


@pytest.fixture(scope="session")
def qwen_config(model_dir: Path) -> ModelConfig:
    from forkserve.model.config import load_config

    return load_config(model_dir)


@pytest.fixture(scope="session")
def qwen_weights(model_dir: Path, qwen_config: ModelConfig) -> ModelWeights:
    from forkserve.model.loader import load_weights

    return load_weights(model_dir, qwen_config)


@pytest.fixture(scope="session")
def hf_qwen(model_dir: Path) -> PreTrainedModel:
    from hf_oracle import load_hf_reference

    return load_hf_reference(model_dir)


@pytest.fixture(scope="session")
def tokenizer(model_dir: Path) -> Tokenizer:
    from forkserve.model.tokenizer import load_tokenizer

    return load_tokenizer(model_dir)


@pytest.fixture(scope="session")
def stop_ids(model_dir: Path) -> tuple[int, ...]:
    from forkserve.model.hub import load_stop_ids

    return load_stop_ids(model_dir)
