"""A request whose scores come out broken (NaN or infinity) must not cost anyone else their cache.

Bad scores have two possible causes. Usually the step itself went wrong for that request, and
nothing stored earlier is affected. Rarely, stored K/V is broken; then only the blocks that really
hold broken values are dropped, together with the sequences that use them.
"""

import math

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from forkserve.attention.torch_ref import TorchRefBackend
from forkserve.engine.core import Engine
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig, ErrorEvent, TokenEvent
from forkserve.model.config import load_config
from forkserve.model.loader import load_weights
from forkserve.model.qwen import QwenModel
from forkserve.sched.scheduler import SchedulerConfig

BAD = 255  # sequences containing this token get broken scores
LIMITS = SchedulerConfig(max_batch_tokens=32, prefill_chunk=32)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    torch.set_num_threads(1)
    path = make_tiny_hf_checkpoint(
        tmp_path_factory.mktemp("contain"), 9, num_hidden_layers=2, max_position_embeddings=1024
    )
    config = load_config(path)
    return QwenModel(load_weights(path, config), config, TorchRefBackend())


def make_engine(model, blocks=200):
    return Engine(model, EngineConfig(blocks, 4, LIMITS, watermark=0.0, debug=True))


def drain(engine, limit=2000):
    events = []
    for _ in range(limit):
        if not engine.has_work():
            return events
        events.extend(engine.step())
    raise AssertionError("work remains")


def tokens_of(events, request_id):
    return [e.token for e in events if isinstance(e, TokenEvent) and e.request_id == request_id]


def errors_of(events):
    return {e.request_id for e in events if isinstance(e, ErrorEvent)}


def break_scores(engine, monkeypatch):
    """Scores of BAD requests become NaN; their K/V stays finite (the step itself went wrong)."""
    forward = engine.runner.forward

    def broken(batch):
        logits = forward(batch).clone()
        for row, item in enumerate(batch.items):
            if BAD in item.seq.tokens:
                logits[row] = math.nan
        return logits

    monkeypatch.setattr(engine.runner, "forward", broken)


def break_keys(model, engine, monkeypatch):
    """BAD requests write NaN keys, the usual way broken scores arise."""
    backend, seen = model.backend.forward, {}
    forward = engine.runner.forward

    def spy(batch):
        seen["batch"] = batch
        return forward(batch)

    def broken(layer, q, k, v, cache, meta):
        k, start = k.clone(), 0
        for item, count in zip(seen["batch"].items, meta.query_lens, strict=True):
            if BAD in item.seq.tokens:
                k[start : start + count] = math.nan
            start += count
        return backend(layer, q, k, v, cache, meta)

    monkeypatch.setattr(engine.runner, "forward", spy)
    monkeypatch.setattr(model.backend, "forward", broken)


def prompt(start, length):
    return [(start + i) % 200 + 1 for i in range(length)]


def test_a_repeating_bad_request_does_not_slow_a_long_prompt(model, monkeypatch):
    def first_token_step(engine, poison_every):
        long = engine.submit(prompt(0, 200), SamplingParams(max_tokens=1))
        for step in range(1, 100):
            if poison_every and step % poison_every == 1:
                engine.submit([BAD, 1, 2, 3], SamplingParams(max_tokens=1))
            if tokens_of(engine.step(), long):
                return step
        raise AssertionError("the long prompt never finished")

    alone = first_token_step(make_engine(model), 0)
    engine = make_engine(model)
    break_scores(engine, monkeypatch)
    assert first_token_step(engine, 3) <= alone + 2
    assert engine.stats().preemptions == 0


def test_decoders_keep_their_cache_when_another_request_fails(model, monkeypatch):
    prompts = [prompt(10 * i, 40) for i in range(3)]
    healthy = make_engine(model)
    ids = [healthy.submit(p, SamplingParams(max_tokens=12)) for p in prompts]
    events = drain(healthy)
    want = [tokens_of(events, rid) for rid in ids]

    engine = make_engine(model)
    break_keys(model, engine, monkeypatch)
    ids = [engine.submit(p, SamplingParams(max_tokens=12)) for p in prompts]
    events = [*engine.step(), *engine.step(), *engine.step(), *engine.step(), *engine.step()]
    before = engine.stats().computed_prefill_tokens
    bad = engine.submit([BAD, 7, 8, 9, 10, 11], SamplingParams(max_tokens=3))
    events += drain(engine)
    assert errors_of(events) == {bad}
    assert [tokens_of(events, rid) for rid in ids] == want
    assert engine.stats().computed_prefill_tokens - before <= 6, "only the bad prompt ran"
    assert engine.stats().failed_requests == 1
    assert torch.isfinite(engine.runner.kv_cache).all(), "the bad request's writes are cleared"


def test_broken_stored_memory_is_dropped_only_where_it_is_used(model):
    shared, other = prompt(0, 8), prompt(100, 8)
    fresh = make_engine(model)
    reference = fresh.submit(shared + [77], SamplingParams(max_tokens=4))
    want = tokens_of(drain(fresh), reference)

    engine = make_engine(model)
    _, broken = engine.create_session(shared)
    _, untouched = engine.create_session(other)
    drain(engine)
    block = engine._sessions[broken].seq.block_table[0]
    keep = list(engine._sessions[untouched].seq.block_table)
    engine.runner.kv_cache[:, block, 0, 1] = math.nan  # corrupt one stored key

    failed = engine.submit(shared + [77], SamplingParams(max_tokens=4))
    events = drain(engine)
    assert errors_of(events) == {failed}
    assert engine.kv.peek_prefix(shared) == 0, "the broken prompt can no longer be matched"
    assert engine.session_info(broken).blocks == 0, "its session computes it again"
    assert engine._sessions[untouched].seq.block_table == keep, "unrelated memory is kept"
    assert torch.isfinite(engine.runner.kv_cache).all()

    again = engine.submit(shared + [77], SamplingParams(max_tokens=4))
    turn = engine.generate(broken, [77], SamplingParams(max_tokens=4))
    events = drain(engine)
    assert tokens_of(events, again) == tokens_of(events, turn) == want
    engine.check_invariants()


def test_a_failed_session_turn_leaves_the_session_usable(model, monkeypatch):
    start = prompt(0, 6)
    fresh = make_engine(model)
    reference = fresh.submit(start + [5, 6], SamplingParams(max_tokens=3))
    want = tokens_of(drain(fresh), reference)

    engine = make_engine(model)
    _, session = engine.create_session(start)
    drain(engine)
    break_keys(model, engine, monkeypatch)
    failed = engine.generate(session, [BAD], SamplingParams(max_tokens=3))
    assert errors_of(engine.step()) == {failed}
    assert engine.session_tokens(session) == start + [BAD], "appended tokens stay"
    engine.truncate(session, len(start))
    turn = engine.generate(session, [5, 6], SamplingParams(max_tokens=3))
    events = drain(engine)
    assert tokens_of(events, turn) == want
    engine.check_invariants()
