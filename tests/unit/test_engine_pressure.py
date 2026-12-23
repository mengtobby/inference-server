"""Failures, limits and memory pressure: one test per defect found in the core review."""

import math
from fractions import Fraction

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from forkserve.attention.torch_ref import TorchRefBackend
from forkserve.engine.core import Engine
from forkserve.engine.errors import CapacityError, InvalidRequestError
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig, ErrorEvent, SessionReady, TokenEvent
from forkserve.model.config import load_config
from forkserve.model.loader import load_weights
from forkserve.model.qwen import QwenModel
from forkserve.sched.scheduler import SchedulerConfig


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    torch.set_num_threads(1)
    path = make_tiny_hf_checkpoint(
        tmp_path_factory.mktemp("pressure"), 5, num_hidden_layers=2, max_position_embeddings=1024
    )
    config = load_config(path)
    return QwenModel(load_weights(path, config), config, TorchRefBackend())


def make_engine(model, blocks=64, **options):
    options.setdefault("watermark", 0.0)
    return Engine(model, EngineConfig(blocks, 4, debug=True, **options))


def drain(engine):
    events = []
    for _ in range(3000):
        if not engine.has_work():
            return events
        events.extend(engine.step())
    raise AssertionError("work remains after 3000 steps")


def tokens_of(events, request_id):
    return [e.token for e in events if isinstance(e, TokenEvent) and e.request_id == request_id]


def errors_of(events):
    return {e.request_id for e in events if isinstance(e, ErrorEvent)}


def test_outputs_are_right_after_a_failed_step_and_the_tensor_is_reused(model, monkeypatch):
    prompt = list(range(1, 11))
    healthy = make_engine(model)
    reference = healthy.submit(prompt, SamplingParams(max_tokens=6))
    want = tokens_of(drain(healthy), reference)

    engine = make_engine(model)
    _, session = engine.create_session(prompt)
    drain(engine)
    tensor = engine.runner.kv_cache
    with monkeypatch.context() as patch:
        patch.setattr(engine.runner, "forward", lambda batch: 1 / 0)
        failed = engine.submit([9, 9, 9], SamplingParams(max_tokens=2))
        assert errors_of(engine.step()) == {failed}
    assert engine.runner.kv_cache is tensor, "a second tensor might not fit in memory"
    for child in engine.fork(session, at_token=10, n=3):
        turn = engine.generate(child, [], SamplingParams(max_tokens=6))
        assert tokens_of(drain(engine), turn) == want


def test_events_decided_before_a_sampling_failure_still_arrive(model, monkeypatch):
    engine = make_engine(model)
    ready, session = engine.create_session([1, 2, 3])
    other = engine.submit([4, 5, 6], SamplingParams(max_tokens=2))
    monkeypatch.setattr(engine.sampler, "sample_rows", lambda *args: 1 / 0)
    events = engine.step()
    assert SessionReady(ready, session, 3) in events
    assert errors_of(events) == {other}


def test_unusable_scores_fail_only_their_own_request(model, monkeypatch):
    engine = make_engine(model)
    bad = engine.submit([1, 2, 3], SamplingParams(max_tokens=3), n=3)
    good = engine.submit([4, 5, 6], SamplingParams(max_tokens=3))
    forward = engine.runner.forward

    def poison(batch):
        logits = forward(batch).clone()
        for row, item in enumerate(batch.items):
            if item.seq.tokens[0] == 1:
                logits[row] = math.nan
        return logits

    monkeypatch.setattr(engine.runner, "forward", poison)
    events = drain(engine)
    assert errors_of(events) == {bad}
    assert len(tokens_of(events, good)) == 3


def test_corrupt_memory_never_reaches_later_requests(model, monkeypatch):
    """Broken K/V must not stay in the shared cache, where it would break every later match."""
    prompt = list(range(1, 11))
    fresh = make_engine(model)
    reference = fresh.submit(prompt, SamplingParams(max_tokens=4))
    want = tokens_of(drain(fresh), reference)

    engine = make_engine(model)
    _, session = engine.create_session(prompt[:8])
    drain(engine)
    healthy = engine.submit([50, 51, 52], SamplingParams(max_tokens=8))
    engine.step()
    backend = model.backend.forward

    def broken(layer, q, k, v, cache, meta):
        k = k.clone()
        k[1:] = math.nan  # row 0 is the healthy request's single token
        return backend(layer, q, k, v, cache, meta)

    with monkeypatch.context() as patch:
        patch.setattr(model.backend, "forward", broken)
        bad = engine.submit([90, 91, 92, 93, 94, 95], SamplingParams(max_tokens=4))
        events = engine.step()
    assert errors_of(events) == {bad}
    events += drain(engine)
    assert len(tokens_of(events, healthy)) >= 7, "the healthy request goes on"
    assert not errors_of(events) - {bad}
    again = engine.submit([90, 91, 92, 93, 94, 95], SamplingParams(max_tokens=4))
    turn = engine.generate(session, prompt[8:], SamplingParams(max_tokens=4))
    events = drain(engine)
    assert not errors_of(events) and len(tokens_of(events, again)) == 4
    assert tokens_of(events, turn) == want


def test_pruning_a_parked_child_leaves_its_parked_parent_warm(model):
    engine = make_engine(model)
    _, parent = engine.create_session(list(range(1, 9)))
    drain(engine)
    child = engine.fork(parent)[0]
    engine.generate(child, [40, 41, 42, 43], SamplingParams(max_tokens=2))
    drain(engine)
    while engine.reclaim_idle():
        pass
    engine.delete_session(child)
    cold = {n.tokens for n in engine.kv.tree.nodes() if n.last_access == -math.inf}
    assert cold == {(40, 41, 42, 43)}


def test_a_crowd_of_decodes_cannot_starve_a_prompt(model):
    limits = SchedulerConfig(max_batch_tokens=8, max_num_seqs=16)
    engine = make_engine(model, blocks=200, scheduler=limits)
    for start in range(6):
        engine.submit([start, 7], SamplingParams(max_tokens=100))
    for _ in range(4):
        engine.step()
    late = engine.submit([9, 8, 7, 6, 5, 4], SamplingParams(max_tokens=1))
    for _ in range(25):
        if tokens_of(engine.step(), late):
            return
    pytest.fail("the prompt starved behind the decodes")


def test_extreme_temperatures_are_safe(model):
    engine = make_engine(model)
    huge = engine.submit([1, 2], SamplingParams(max_tokens=2, temperature=10**300, seed=1))
    tiny = engine.submit([1, 2], SamplingParams(max_tokens=2, temperature=1e-300, seed=1))
    events = drain(engine)
    assert not errors_of(events)
    assert len(tokens_of(events, huge)) == len(tokens_of(events, tiny)) == 2
    with pytest.raises(InvalidRequestError):
        engine.submit([1, 2], SamplingParams(temperature=10**400, seed=1))
    with pytest.raises(InvalidRequestError):
        engine.submit([1, 2], SamplingParams(temperature=1, top_p=Fraction(1, 10**400), seed=1))


def test_a_long_prompt_does_not_crawl_while_idle_sessions_hold_memory(model):
    engine = make_engine(model, blocks=60)
    engine.submit([200, 201], SamplingParams(max_tokens=60))
    engine.step()
    for start in range(40):
        engine.create_session([start, start + 1, start + 2, start + 3])
        engine.step()
    late = engine.submit([i % 199 for i in range(150)], SamplingParams(max_tokens=1))
    for _ in range(8):
        if tokens_of(engine.step(), late):
            break
    else:
        pytest.fail("the prompt is still waiting after 8 steps")
    assert engine.stats().parks > 0
    assert engine.stats().preemptions == 0


def test_parking_skips_sessions_that_would_free_nothing(model):
    engine = make_engine(model)
    _, parent = engine.create_session(list(range(1, 9)))
    drain(engine)
    children = engine.fork(parent, n=5)
    engine.generate(parent, [], SamplingParams(max_tokens=20))
    engine.step()
    assert not engine.reclaim_idle(1), "every block is still used by the running parent"
    assert all(engine.session_info(child).blocks == 2 for child in children)
    drain(engine)
    assert engine.reclaim_idle(1)


def test_deleting_a_parked_session_marks_only_its_private_blocks_cold(model):
    engine = make_engine(model)
    shared = [1, 2, 3, 4]
    names = []
    for tail in ([5, 6, 7, 8], [9, 10, 11, 12]):
        names.append(engine.create_session(shared + tail)[1])
        drain(engine)
    while engine.reclaim_idle():
        pass
    engine.delete_session(names[0])
    age = {node.tokens: node.last_access for node in engine.kv.tree.nodes()}
    assert age[5, 6, 7, 8] == -math.inf
    assert age[9, 10, 11, 12] > 0 and age[1, 2, 3, 4] > 0


def test_cached_tokens_are_counted_when_the_turn_runs(model):
    engine = make_engine(model)
    _, session = engine.create_session(list(range(1, 14)))
    drain(engine)
    engine.generate(session, [20], SamplingParams(max_tokens=1))
    engine.kv.release(engine._sessions[session].seq)  # what the scheduler does under pressure
    before = engine.stats().computed_prefill_tokens
    event = next(e for e in drain(engine) if isinstance(e, TokenEvent))
    computed = engine.stats().computed_prefill_tokens - before
    assert event.num_cached_tokens + computed == event.num_prompt_tokens == 14


def test_limits_reject_new_work(model):
    engine = make_engine(model, max_waiting=1, max_sessions=2)
    _, first = engine.create_session([1, 2])
    drain(engine)
    engine.submit([3, 4], SamplingParams(max_tokens=1))
    for refused in (
        lambda: engine.submit([5], SamplingParams(max_tokens=1)),
        lambda: engine.generate(first, [6], SamplingParams(max_tokens=1)),
        lambda: engine.fork(first, n=2),
    ):
        with pytest.raises(CapacityError):
            refused()
    assert engine.session_tokens(first) == [1, 2], "a refused turn must not change the session"
    full = Engine(model, EngineConfig(8, 4, watermark=1.0, debug=True))
    full.submit([1, 2, 3, 4, 5], SamplingParams(max_tokens=9))
    full.step()
    with pytest.raises(CapacityError):
        full.submit([7], SamplingParams(max_tokens=1))


def test_identical_prompts_are_computed_once_even_with_a_tiny_chunk(model):
    limits = SchedulerConfig(prefill_chunk=2)  # smaller than a block, so rounded up to one
    engine = make_engine(model, blocks=128, scheduler=limits)
    prompt = [i % 250 for i in range(64)]
    for _ in range(8):
        engine.submit(prompt, SamplingParams(max_tokens=1))
    drain(engine)
    assert engine.stats().computed_prefill_tokens == 64


def test_a_session_that_goes_idle_can_be_parked_for_a_waiting_prompt(model):
    """Ending a turn frees nothing but makes the session parkable, so the scheduler looks again."""
    engine = make_engine(model, blocks=12)
    _, session = engine.create_session(list(range(1, 17)))
    drain(engine)
    engine.generate(session, [], SamplingParams(max_tokens=3))
    late = engine.submit([i % 199 + 20 for i in range(36)], SamplingParams(max_tokens=1))
    events = drain(engine)
    assert len(tokens_of(events, late)) == 1
    assert engine.stats().parks >= 1
