"""Tiny server fixture for HTTP integration tests."""

from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from tiny_model import make_tiny_model_dir

from forkserve.api.server import create_app
from forkserve.engine.factory import build_engine
from forkserve.engine.types import EngineConfig
from forkserve.model.tokenizer import load_tokenizer


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the tiny checkpoint once for the HTTP suite."""
    torch.set_num_threads(1)
    return make_tiny_model_dir(tmp_path_factory.mktemp("http-model"), 42)


def client_at(path: Path) -> TestClient:
    """Build an isolated CPU server without network access."""
    engine = build_engine(path, EngineConfig(num_blocks=128, block_size=8, debug=True))
    return TestClient(create_app(engine, load_tokenizer(path)))
