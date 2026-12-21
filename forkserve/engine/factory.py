"""Build an engine from a local checkpoint."""

from pathlib import Path

import torch

from forkserve.attention.torch_ref import TorchRefBackend
from forkserve.engine.core import Engine
from forkserve.engine.types import EngineConfig
from forkserve.model.config import load_config
from forkserve.model.loader import load_weights
from forkserve.model.qwen import QwenModel

_DEFAULT_CONFIG = EngineConfig()


def build_engine(
    model_dir: Path,
    config: EngineConfig = _DEFAULT_CONFIG,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Engine:
    """Load the model and allocate its cache on the chosen device."""
    model_config = load_config(model_dir)
    weights = load_weights(model_dir, model_config, dtype=dtype, device=device)
    return Engine(QwenModel(weights, model_config, TorchRefBackend()), config)
