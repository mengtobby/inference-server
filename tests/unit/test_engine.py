from pathlib import Path

import pytest
import torch
from hf_oracle import hf_greedy, load_hf_reference, make_tiny_hf_checkpoint

from forkserve.engine.factory import build_engine
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig, TokenEvent


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.set_num_threads(1)
    return make_tiny_hf_checkpoint(tmp_path_factory.mktemp("engine"), 17)


def drain(engine):
    events = []
    while engine.has_work():
        events.extend(engine.step())
    return events


def test_greedy_and_n(checkpoint: Path) -> None:
    engine = build_engine(checkpoint, EngineConfig(num_blocks=32, debug=True))
    prompt = [1, 4, 7, 9, 12]
    rid = engine.submit(prompt, SamplingParams(max_tokens=4), n=4)
    events = drain(engine)
    choices = [
        [e.token for e in events if isinstance(e, TokenEvent) and e.index == i] for i in range(4)
    ]
    assert all(choice == hf_greedy(load_hf_reference(checkpoint), prompt, 4) for choice in choices)
    assert all(e.request_id == rid for e in events)


def test_session_fork_and_cancel(checkpoint: Path) -> None:
    engine = build_engine(checkpoint, EngineConfig(num_blocks=32, block_size=4, debug=True))
    _, sid = engine.create_session([1, 2, 3, 4, 5])
    drain(engine)
    child = engine.fork(sid)[0]
    for name in (sid, child):
        engine.generate(name, [], SamplingParams(max_tokens=3))
    drain(engine)
    assert engine.session_tokens(sid) == engine.session_tokens(child)
    rid = engine.generate(sid, [], SamplingParams(max_tokens=3))
    assert engine.cancel(rid)
    drain(engine)
    engine.generate(sid, [], SamplingParams(max_tokens=1))
    drain(engine)


def test_ttl_parking_and_recovery(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from forkserve.engine.errors import SessionNotFoundError
    from forkserve.engine.types import ErrorEvent

    now = [0.0]
    engine = build_engine(checkpoint, EngineConfig(num_blocks=32, block_size=4, debug=True))
    engine.clock = lambda: now[0]
    _, sid = engine.create_session([5, 6, 7, 8, 9], ttl_seconds=10)
    drain(engine)
    assert engine.reclaim_idle()
    assert engine.session_info(sid).blocks == 0
    engine.generate(sid, [], SamplingParams(max_tokens=2))
    drain(engine)
    original = engine.runner.forward

    def fail_once(batch):
        monkeypatch.setattr(engine.runner, "forward", original)
        raise RuntimeError("test failure")

    monkeypatch.setattr(engine.runner, "forward", fail_once)
    rid = engine.generate(sid, [], SamplingParams(max_tokens=2))
    assert any(isinstance(e, ErrorEvent) and e.request_id == rid for e in engine.step())
    engine.generate(sid, [], SamplingParams(max_tokens=1))
    drain(engine)
    now[0] = 11.0
    engine.expire_sessions()
    with pytest.raises(SessionNotFoundError):
        engine.session_info(sid)


def test_a_session_can_start_generating_in_the_step_that_reads_its_prompt(
    checkpoint: Path,
) -> None:
    from forkserve.engine.types import SessionReady

    config = EngineConfig(num_blocks=32, block_size=4, debug=True)
    prompt = [1, 2, 3, 4, 5]
    separate = build_engine(checkpoint, config)
    _, sid = separate.create_session(prompt)
    drain(separate)
    separate.generate(sid, [], SamplingParams(max_tokens=3))
    drain(separate)

    engine = build_engine(checkpoint, config)
    rid, one = engine.create_session(prompt, params=SamplingParams(max_tokens=3))
    first = engine.step()
    assert first[0] == SessionReady(rid, one, len(prompt))
    assert [type(e) for e in first[1:]] == [TokenEvent]
    events = first + drain(engine)
    assert sum(isinstance(e, SessionReady) for e in events) == 1
    generated = [e.token for e in events if isinstance(e, TokenEvent)]
    assert generated == separate.session_tokens(sid)[len(prompt) :]
    assert engine.session_tokens(one) == separate.session_tokens(sid)
    engine.generate(one, [7], SamplingParams(max_tokens=1))
    drain(engine)
    assert len(engine.session_tokens(one)) == len(prompt) + 3 + 2


def test_starting_a_session_checks_its_settings_before_creating_it(checkpoint: Path) -> None:
    from forkserve.engine.errors import InvalidRequestError

    engine = build_engine(checkpoint, EngineConfig(num_blocks=32, block_size=4, debug=True))
    with pytest.raises(InvalidRequestError):
        engine.create_session([1, 2, 3], params=SamplingParams(max_tokens=10**6))
    with pytest.raises(InvalidRequestError):
        engine.create_session([1, 2, 3], params=SamplingParams(temperature=-1.0))
    assert engine.stats().sessions == 0
    assert not engine.has_work()
