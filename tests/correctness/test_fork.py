"""Forks preserve logits, cache contents, and copy-on-write isolation."""

from pathlib import Path

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from forkserve.engine.factory import build_engine
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig, TokenEvent


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.set_num_threads(1)
    return make_tiny_hf_checkpoint(tmp_path_factory.mktemp("forks"), 24)


def drain(engine):
    events = []
    while engine.has_work():
        events.extend(engine.step())
    return events


@pytest.mark.parametrize("position", [4, 6, 12])
def test_fork_equivalence(checkpoint: Path, position: int) -> None:
    engine = build_engine(checkpoint, EngineConfig(num_blocks=32, block_size=4, debug=True))
    prompt = list(range(1, 13))
    _, parent = engine.create_session(prompt)
    drain(engine)
    engine.generate(parent, [], SamplingParams(max_tokens=3))
    engine.step()
    child = engine.fork(parent, position)[0]
    engine.generate(child, [], SamplingParams(max_tokens=3))
    fresh = engine.submit(prompt[:position], SamplingParams(max_tokens=3))
    events = drain(engine)
    expected = [e.token for e in events if isinstance(e, TokenEvent) and e.request_id == fresh]
    assert engine.session_tokens(child)[position:] == expected


def test_fork_isolation_and_memory(checkpoint: Path) -> None:
    engine = build_engine(checkpoint, EngineConfig(num_blocks=32, block_size=4, debug=True))
    _, parent = engine.create_session(list(range(1, 9)))
    drain(engine)
    aligned, sibling = engine.fork(parent, n=2)
    blocks = engine._sessions[parent].seq.block_table.copy()
    saved = engine.runner.kv_cache[:, blocks].clone()
    referenced = engine.stats().referenced_blocks
    engine.generate(aligned, [], SamplingParams(max_tokens=2))
    engine.step()
    assert engine.stats().referenced_blocks == referenced
    drain(engine)
    assert torch.equal(engine.runner.kv_cache[:, blocks], saved)
    assert engine.session_tokens(parent) == engine.session_tokens(sibling)
    assert engine.session_tokens(parent) == list(range(1, 9))
    mid = engine.fork(parent, 6)[0]
    before = engine.stats().cow_copies
    engine.generate(mid, [42], SamplingParams(max_tokens=1))
    drain(engine)
    assert engine.stats().cow_copies - before <= 1
    assert torch.equal(engine.runner.kv_cache[:, blocks], saved)
