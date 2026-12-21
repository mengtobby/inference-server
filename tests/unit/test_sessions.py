"""Session lifecycle and cancellation behavior."""

from pathlib import Path

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from forkserve.engine.errors import SessionBusyError, SessionNotFoundError
from forkserve.engine.factory import build_engine
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig, FinishedEvent
from forkserve.sched.scheduler import SchedulerConfig


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.set_num_threads(1)
    return make_tiny_hf_checkpoint(tmp_path_factory.mktemp("sessions"), 52)


def drain(engine):
    events = []
    while engine.has_work():
        events.extend(engine.step())
    return events


def test_busy_fork_and_delete(checkpoint: Path) -> None:
    config = EngineConfig(
        num_blocks=32, block_size=4, debug=True, scheduler=SchedulerConfig(prefill_chunk=1)
    )
    engine = build_engine(checkpoint, config)
    _, parent = engine.create_session([1, 2, 3, 4, 5])
    child = engine.fork(parent)[0]
    with pytest.raises(SessionBusyError):
        engine.truncate(parent, 2)
    drain(engine)
    engine.generate(child, [], SamplingParams(max_tokens=2))
    drain(engine)
    assert len(engine.session_tokens(child)) == 7
    rid = engine.generate(parent, [], SamplingParams(max_tokens=3))
    engine.delete_session(parent)
    assert any(isinstance(e, FinishedEvent) and e.request_id == rid for e in drain(engine))
    with pytest.raises(SessionNotFoundError):
        engine.session_tokens(parent)
    assert engine.session_tokens(child)


def test_sealed_partial_tail_survives_parent_deletion(checkpoint: Path) -> None:
    from hf_oracle import hf_greedy, load_hf_reference

    from forkserve.engine.types import TokenEvent

    engine = build_engine(checkpoint, EngineConfig(num_blocks=32, block_size=4, debug=True))
    prompt = list(range(1, 9))
    _, parent = engine.create_session(prompt)
    drain(engine)
    child = engine.fork(parent, 6)[0]
    engine.delete_session(parent)
    engine.generate(child, [90], SamplingParams(max_tokens=1))
    drain(engine)
    rid = engine.submit(prompt, SamplingParams(max_tokens=2))
    actual = [e.token for e in drain(engine) if isinstance(e, TokenEvent) and e.request_id == rid]
    assert actual == hf_greedy(load_hf_reference(checkpoint), prompt, 2)
