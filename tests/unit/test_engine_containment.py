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
    assert engine.stats().parks == 1, "losing its blocks counts as being parked"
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
    steps = engine.stats().steps
    assert errors_of(engine.step()) == {failed}
    assert engine.stats().steps == steps + 1, "a step in which every row failed still counts"
    assert engine.session_tokens(session) == start + [BAD], "appended tokens stay"
    engine.truncate(session, len(start))
    turn = engine.generate(session, [5, 6], SamplingParams(max_tokens=3))
    events = drain(engine)
    assert tokens_of(events, turn) == want
    engine.check_invariants()


def reference_tokens(model, tokens, count):
    fresh = make_engine(model)
    rid = fresh.submit(tokens, SamplingParams(max_tokens=count))
    return tokens_of(drain(fresh), rid)


def turn_results(engine, sessions, append, count):
    results = []
    for session in sessions:
        rid = engine.generate(session, append, SamplingParams(max_tokens=count))
        events = drain(engine)
        results.append(None if rid in errors_of(events) else tokens_of(events, rid))
    return results


def test_a_broken_tail_shared_by_a_fork_is_dropped_for_every_holder(model):
    """The first child to write copies the shared tail; the copy's source must go too."""
    start = prompt(0, 6)  # one full block and a 2-token tail, shared by everyone after the fork
    want = reference_tokens(model, start + [9], 2)
    engine = make_engine(model)
    _, parent = engine.create_session(start)
    drain(engine)
    children = engine.fork(parent, n=3)
    tail = engine._sessions[parent].seq.block_table[-1]
    engine.runner.kv_cache[:, tail, 0, 1] = math.nan
    results = turn_results(engine, [*children, parent], [9], 2)
    assert results[0] is None, "the first turn reads the broken tail"
    assert results[1:] == [want] * 3, "after that, everyone computes it again"
    assert torch.isfinite(engine.runner.kv_cache).all()
    engine.check_invariants()


def test_an_infinite_key_fails_the_request_that_writes_it(model, monkeypatch):
    """-inf in one key component can get zero weight from its writer's own query, so the writer's
    scores look fine. The written values themselves must be checked."""
    start = prompt(0, 5)
    want = reference_tokens(model, start + [42, 9], 2)
    engine = make_engine(model)
    _, session = engine.create_session(start)
    drain(engine)
    backend, armed = model.backend.forward, [False]

    def overflow(layer, q, k, v, cache, meta):
        if armed[0] and layer == 0:
            k = k.clone()
            groups = q.shape[1] // k.shape[1]
            for head in range(k.shape[1]):
                queries = q[-1, head * groups : (head + 1) * groups]
                same_sign = ((queries > 0).all(0) | (queries < 0).all(0)).nonzero()
                dim = int(same_sign[0])
                k[-1, head, dim] = -math.inf * float(torch.sign(queries[0, dim]))
        return backend(layer, q, k, v, cache, meta)

    monkeypatch.setattr(model.backend, "forward", overflow)
    armed[0] = True
    failed = engine.generate(session, [42], SamplingParams(max_tokens=1))
    assert errors_of(drain(engine)) == {failed}
    armed[0] = False
    assert torch.isfinite(engine.runner.kv_cache).all(), "nothing infinite was stored"
    children = engine.fork(session, n=2)
    assert turn_results(engine, children, [9], 2) == [want, want]


def test_failed_requests_get_their_error_even_if_cleanup_fails(model, monkeypatch):
    engine = make_engine(model)
    _, session = engine.create_session(prompt(0, 8))
    drain(engine)
    block = engine._sessions[session].seq.block_table[0]
    engine.runner.kv_cache[:, block, 0, 1] = math.nan

    def broken_discard(blocks):
        raise RuntimeError("simulated failure while dropping blocks")

    monkeypatch.setattr(engine.kv, "discard", broken_discard)
    failed = engine.submit(prompt(0, 8) + [3], SamplingParams(max_tokens=2))
    events = drain(engine)
    assert [e.request_id for e in events if isinstance(e, ErrorEvent)] == [failed]


def test_finding_a_broken_block_in_a_long_sequence_is_fast():
    """The safeguard runs only after a failure, but it must not stall every other request.

    Uses the cache layout of Qwen2.5-0.5B: 24 layers, 16-token blocks, 2 KV heads of 64.
    """
    import time
    from types import SimpleNamespace

    from forkserve.engine.containment import Containment
    from forkserve.engine.sequence import Sequence

    cache = torch.zeros(24, 260, 2, 16, 2, 64)
    engine = SimpleNamespace(
        runner=SimpleNamespace(kv_cache=cache, last_copies=[]),
        kv=SimpleNamespace(block_size=16),
    )
    seq = Sequence("long", list(range(4100)), 4100, list(range(257)), SamplingParams())
    cache[3, 100, 1, 7] = math.nan
    cache[0, 256, 0, 1] = math.inf  # in the partial last block
    start = time.perf_counter()
    assert Containment._broken_blocks(engine, [seq]) == {100, 256}
    assert time.perf_counter() - start < 0.5, "checking one block at a time takes seconds"


def test_large_finite_values_are_not_mistaken_for_broken_ones():
    """The fast check sums each block; a sum can overflow even when every value is finite."""
    from types import SimpleNamespace

    from forkserve.engine.containment import Containment
    from forkserve.engine.sequence import Sequence

    cache = torch.zeros(2, 4, 2, 16, 1, 4)
    cache[0, 1, 0, :2] = 3e38  # finite, but their sum is +inf in float32
    cache[1, 2, 0, 9] = math.nan  # in a slot of the last block that is not stored yet
    engine = SimpleNamespace(
        runner=SimpleNamespace(kv_cache=cache, last_copies=[]),
        kv=SimpleNamespace(block_size=16),
    )
    seq = Sequence("big", list(range(41)), 40, [0, 1, 2], SamplingParams())
    assert Containment._broken_blocks(engine, [seq]) == set()


def test_block_sums_do_not_overflow_in_half_precision():
    """Summing in float16 overflows for ordinary keys and turns every block into a suspect."""
    from forkserve.engine.containment import _block_sums

    cache = torch.full((24, 4, 2, 16, 2, 64), 60.0, dtype=torch.float16)
    cache[0, 2, 0, 0, 0, 0] = math.nan
    finite = torch.isfinite(_block_sums(cache, [0, 1, 2])).tolist()
    assert finite == [True, True, False]
