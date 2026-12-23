"""Random workloads in which some steps write NaN keys for one request.

Submits (with n > 1), sessions, forks, turns, truncations, deletions and cancellations run under
memory pressure. Now and then one scheduled request writes NaN keys, sometimes in two steps in a
row. Afterwards:
  - only the requests that wrote NaN get an error, exactly one each;
  - every other choice produces exactly what an engine without prefix caching produces, then
    exactly one final event;
  - cache invariants hold after every step, nothing leaks, and no NaN is left in the cache.

Ported from the review of the containment fix (finding A of the N1-N6 review).
"""

import contextlib
import math
import random
from collections import Counter

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from forkserve.attention.torch_ref import TorchRefBackend
from forkserve.engine.core import Engine
from forkserve.engine.errors import (
    CapacityError,
    InvalidRequestError,
    SessionBusyError,
    SessionNotFoundError,
)
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig, ErrorEvent, FinishedEvent, TokenEvent
from forkserve.model.config import load_config
from forkserve.model.loader import load_weights
from forkserve.model.qwen import QwenModel
from forkserve.sched.scheduler import SchedulerConfig

SEEDS = range(30)
POISONED: dict[int, int] = {}  # requests that wrote NaN, per seed
REJECTED = (CapacityError, InvalidRequestError, SessionBusyError, SessionNotFoundError)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    torch.set_num_threads(1)
    path = make_tiny_hf_checkpoint(tmp_path_factory.mktemp("nanfuzz"), 31, num_hidden_layers=1)
    config = load_config(path)
    return QwenModel(load_weights(path, config), config, TorchRefBackend())


class Glitch:
    """Wraps the attention backend; while `target` is set, that batch item writes NaN keys."""

    def __init__(self, model):
        self.inner, self.target, self.batch = model.backend.forward, None, None

    def forward(self, layer, q, k, v, cache, meta):
        if self.target is not None:
            start = sum(meta.query_lens[: self.target])
            k = k.clone()
            k[start : start + meta.query_lens[self.target]] = math.nan
        return self.inner(layer, q, k, v, cache, meta)


class Run:
    """One seed: drive an engine at random and record what comes out."""

    def __init__(self, model, glitch, seed, oracle):
        self.rng, self.glitch, self.oracle = random.Random(seed), glitch, oracle
        rng = self.rng
        size = rng.choice([2, 4])
        limits = SchedulerConfig(rng.choice([6, 24]), rng.choice([2, 6]), rng.choice([3, 8]))
        config = EngineConfig(
            40 // size + rng.randint(1, 10), size, limits, rng.random() < 0.9, 0.0, debug=True
        )
        self.engine = Engine(model, config)
        forward = self.engine.runner.forward

        def spy(batch):
            glitch.batch = batch
            return forward(batch)

        self.engine.runner.forward = spy
        self.prefixes = [[rng.randrange(256) for _ in range(rng.randint(5, 14))] for _ in "ab"]
        self.requests, self.sessions, self.poisoned = {}, [], set()
        self.outputs, self.finals, self.errors = {}, Counter(), Counter()

    def params(self):
        count = self.rng.randint(1, 8)
        if self.rng.random() < 0.3:
            return SamplingParams(max_tokens=count)
        return SamplingParams(max_tokens=count, temperature=1.0, seed=self.rng.randrange(1000))

    def act(self):
        rng, engine = self.rng, self.engine
        roll = rng.random()
        extra = [rng.randrange(256) for _ in range(rng.randint(0, 4))]
        if roll < 0.25:
            prompt = rng.choice(self.prefixes)[: rng.randint(3, 14)] + extra
            params, n = self.params(), rng.randint(1, 4)
            self.requests[engine.submit(prompt, params, n)] = (prompt, params, n)
        elif roll < 0.4:
            self.sessions.append(engine.create_session(rng.choice(self.prefixes) + extra)[1])
        elif self.sessions:
            self.act_on_session(roll, rng.choice(self.sessions), extra)

    def act_on_session(self, roll, session, extra):
        engine = self.engine
        if session not in engine._sessions:
            self.sessions.remove(session)
            return
        length, busy = len(engine.session_tokens(session)), session in engine._turns
        if roll < 0.65 and not busy and length < 26:
            params = self.params()
            full = engine.session_tokens(session) + extra
            self.requests[engine.generate(session, extra, params)] = (full, params, 1)
        elif roll < 0.8:
            self.sessions += engine.fork(session, self.rng.randint(1, length), 2)
        elif roll < 0.87 and not busy:
            engine.truncate(session, self.rng.randint(1, length))
        elif roll < 0.94:
            engine.delete_session(session)
            self.sessions.remove(session)
        elif self.requests:
            engine.cancel(self.rng.choice(list(self.requests)))

    def step(self, poison):
        events = self.poisoned_step() if poison else self.engine.step()
        self.glitch.target = None
        for event in events:
            self.record(event)

    def poisoned_step(self):
        """Pick the victim once the batch is known: the spy runs before the backend."""
        engine, rng, glitch = self.engine, self.rng, self.glitch
        forward = engine.runner.forward

        def choose(batch):
            glitch.target = rng.randrange(len(batch.items))
            turn = engine._turns[batch.items[glitch.target].seq.seq_id]
            self.poisoned.add(turn.request_id)
            return forward(batch)

        engine.runner.forward = choose
        try:
            return engine.step()
        finally:
            engine.runner.forward = forward

    def record(self, event):
        if isinstance(event, ErrorEvent):
            self.errors[event.request_id] += 1
            assert event.request_id in self.poisoned, "an error for a request that wrote no NaN"
        elif isinstance(event, FinishedEvent):
            self.finals[event.request_id, event.index] += 1
        elif isinstance(event, TokenEvent):
            key = (event.request_id, event.index)
            assert not self.finals[key] and not self.errors[event.request_id], "token after end"
            self.outputs.setdefault(key, []).append(event.token)
            if event.finish_reason is not None:
                self.finals[key] += 1

    def check(self):
        for request, (prompt, params, n) in self.requests.items():
            if self.errors[request]:
                assert self.errors[request] == 1
                continue
            for index in range(n):
                key = (request, index)
                assert self.finals[key] == 1, f"{key} ended {self.finals[key]} times"
                seed = None if params.seed is None else (params.seed + index) % 2**63
                expected = SamplingParams(params.max_tokens, params.temperature, seed=seed)
                want = self.oracle(prompt, expected)
                got = self.outputs.get(key, [])
                assert got == want[: len(got)], f"{key}: {got} != {want}"


def drain(engine, run):
    for _ in range(3000):
        if not engine.has_work():
            return
        run.step(False)
    raise AssertionError("work remains after 3000 steps")


@pytest.mark.parametrize("seed", SEEDS)
def test_nan_writes_fail_only_their_own_request(model, monkeypatch, seed):
    glitch = Glitch(model)
    monkeypatch.setattr(model.backend, "forward", glitch.forward)
    cache = {}

    def oracle(prompt, params):
        key = (tuple(prompt), params.max_tokens, params.temperature, params.seed)
        if key not in cache:
            reference = Engine(model, EngineConfig(256, 4, enable_prefix_cache=False))
            reference.submit(list(prompt), params)
            events = []
            while reference.has_work():
                events += reference.step()
            cache[key] = [e.token for e in events if isinstance(e, TokenEvent)]
        return cache[key]

    run = Run(model, glitch, 1000 + seed, oracle)
    for _ in range(80):
        for _ in range(run.rng.randint(0, 2)):
            with contextlib.suppress(REJECTED):
                run.act()
        poison = run.engine.scheduler.has_work() and run.rng.random() < 0.08
        run.step(poison)
        if poison and run.rng.random() < 0.3 and run.engine.scheduler.has_work():
            run.step(True)  # a second failure straight after the first
    drain(run.engine, run)
    POISONED[seed] = len(run.poisoned)
    run.check()
    for session in list(run.engine._sessions):
        run.engine.delete_session(session)
    stats = run.engine.stats()
    assert stats.referenced_blocks == 0 and not run.engine.kv.live and not run.engine._seqs
    assert torch.isfinite(run.engine.runner.kv_cache).all(), "a NaN was left in the cache"


def test_the_fuzz_really_wrote_nan():
    """Guards against a fuzzer that silently stops injecting anything."""
    if len(POISONED) < len(SEEDS):
        pytest.skip("run together with the seeded tests")
    assert sum(POISONED.values()) >= len(SEEDS)


class StoredRun(Run):
    """Stored K/V is also corrupted between steps, as a memory fault would do. Any request that
    reads it may fail, so outputs are not compared; every request must still end exactly once."""

    def record(self, event):
        if isinstance(event, ErrorEvent):
            assert event.message != "internal engine error", "an engine step raised"
            self.errors[event.request_id] += 1
        elif isinstance(event, FinishedEvent):
            self.finals[event.request_id, event.index] += 1
        elif isinstance(event, TokenEvent):
            key = (event.request_id, event.index)
            assert not self.finals[key] and not self.errors[event.request_id], "token after end"
            if event.finish_reason is not None:
                self.finals[key] += 1

    def corrupt(self):
        engine = self.engine
        held = [seq for seq in engine.kv.live.values() if seq.num_computed]
        if not held:
            return
        seq = self.rng.choice(held)
        pos = self.rng.randrange(seq.num_computed)
        block, offset = seq.block_table[pos // engine.kv.block_size], pos % engine.kv.block_size
        layer = self.rng.randrange(engine.runner.kv_cache.shape[0])
        value = self.rng.choice([math.nan, math.inf, -math.inf])
        engine.runner.kv_cache[layer, block, 0, offset, 0, 0] = value


@pytest.mark.parametrize("seed", range(20))
def test_corrupted_stored_memory_never_breaks_the_engine(model, monkeypatch, seed):
    glitch = Glitch(model)
    monkeypatch.setattr(model.backend, "forward", glitch.forward)
    run = StoredRun(model, glitch, 5000 + seed, None)
    for _ in range(80):
        for _ in range(run.rng.randint(0, 2)):
            with contextlib.suppress(REJECTED):
                run.act()
        if run.rng.random() < 0.1:
            run.corrupt()
        run.step(run.engine.scheduler.has_work() and run.rng.random() < 0.05)
    drain(run.engine, run)
    for request, (_, _, n) in run.requests.items():
        if run.errors[request]:
            assert run.errors[request] == 1
        else:
            assert all(run.finals[request, index] == 1 for index in range(n))
    for session in list(run.engine._sessions):
        run.engine.delete_session(session)
    assert run.engine.stats().referenced_blocks == 0 and not run.engine.kv.live
