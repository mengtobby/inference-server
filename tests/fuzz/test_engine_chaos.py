"""Everything that can interrupt a request, at random moments, on a tiny block pool.

Unlike test_engine_fuzz.py, operations hit sessions that are busy: forks, deletes and cancels in
mid-request, expiry, and steps that crash before or after the model ran. Every request that still
finishes must give exactly what a lone engine without any cache gives, and at the end nothing may
be left behind.
"""

import logging
import random
from contextlib import suppress
from dataclasses import replace

import pytest
import torch
from hf_oracle import make_tiny_hf_checkpoint

from forkserve.attention.torch_ref import TorchRefBackend
from forkserve.engine.core import Engine
from forkserve.engine.errors import InvalidRequestError
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig, ErrorEvent, FinishedEvent, TokenEvent
from forkserve.model.config import load_config
from forkserve.model.loader import load_weights
from forkserve.model.qwen import QwenModel
from forkserve.sched.scheduler import SchedulerConfig


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    torch.set_num_threads(1)
    path = make_tiny_hf_checkpoint(tmp_path_factory.mktemp("chaos"), 77, num_hidden_layers=2)
    config = load_config(path)
    return QwenModel(load_weights(path, config), config, TorchRefBackend())


class Chaos:
    def __init__(self, model, seed):
        self.rng = rng = random.Random(seed)
        self.model, self.now = model, 0.0
        block_size = rng.choice([1, 2, 4])
        limits = SchedulerConfig(
            rng.choice([6, 24]),
            rng.choice([2, 6]),
            rng.choice([3, 8]),
            rng.random() < 0.8,
            rng.choice([None, None, 1, 4]),
        )
        config = EngineConfig(
            40 // block_size + rng.randint(1, 8),
            block_size,
            limits,
            enable_prefix_cache=rng.random() < 0.85,
            watermark=0.0,
            debug=True,
        )
        self.engine = Engine(model, config, clock=lambda: self.now)
        self.prefixes = [self.tokens(5, 14) for _ in range(2)]
        self.requests = {}  # id -> (full prompt, params, n), dropped when interrupted
        self.outputs = {}
        self.sessions = []
        self.expected_failure = False

    def tokens(self, low, high):
        return [self.rng.randrange(256) for _ in range(self.rng.randint(low, high))]

    def params(self):
        count = self.rng.randint(1, 8)
        if self.rng.random() < 0.3:
            return SamplingParams(max_tokens=count)
        return SamplingParams(max_tokens=count, temperature=1.0, seed=self.rng.randrange(1000))

    def act(self):
        rng, engine, choice = self.rng, self.engine, self.rng.random()
        if choice < 0.25:
            prompt = rng.choice(self.prefixes)[: rng.randint(3, 14)] + self.tokens(0, 4)
            params, n = self.params(), rng.randint(1, 4)
            self.requests[engine.submit(prompt, params, n)] = prompt, params, n
        elif choice < 0.4:
            prompt = rng.choice(self.prefixes) + self.tokens(0, 4)
            ttl = rng.choice([20, 600])
            params = self.params() if rng.random() < 0.5 else None  # also start a turn
            rid, name = engine.create_session(prompt, ttl_seconds=ttl, params=params)
            if params is not None:
                self.requests[rid] = prompt, params, 1
            self.sessions.append(name)
        elif self.sessions:
            self.act_on_session(rng.choice(self.sessions), choice)

    def act_on_session(self, name, choice):
        rng, engine = self.rng, self.engine
        if name not in engine._sessions:  # it expired
            self.sessions.remove(name)
            return
        busy = name in engine._turns
        history = engine.session_tokens(name)
        if choice < 0.65 and not busy and len(history) < 26:
            append, params = self.tokens(0, 4), self.params()
            self.requests[engine.generate(name, append, params)] = history + append, params, 1
        elif choice < 0.8:
            self.sessions += engine.fork(name, rng.randint(1, len(history)), rng.randint(1, 3))
        elif choice < 0.87 and not busy:
            engine.truncate(name, rng.randint(1, len(history)))
        elif choice < 0.94:
            engine.delete_session(name)
            self.sessions.remove(name)
        elif self.requests:
            engine.cancel(rng.choice(list(self.requests)))

    def step(self, monkeypatch):
        forward = self.engine.runner.forward
        self.expected_failure = self.rng.random() < 0.02
        after = self.rng.random() < 0.5

        def crash(batch):
            if after:
                forward(batch)
            raise RuntimeError("injected failure")

        with monkeypatch.context() as patch:
            if self.expected_failure:
                patch.setattr(self.engine.runner, "forward", crash)
            for event in self.engine.step():
                self.record(event)

    def record(self, event):
        if isinstance(event, ErrorEvent):
            assert self.expected_failure, "an error nobody injected"
        if isinstance(event, (ErrorEvent, FinishedEvent)):
            self.requests.pop(event.request_id, None)
        elif isinstance(event, TokenEvent):
            assert event.num_cached_tokens <= event.num_prompt_tokens
            self.outputs.setdefault((event.request_id, event.index), []).append(event.token)

    def check_outputs(self):
        for name, (prompt, params, n) in self.requests.items():
            for index in range(n):
                seed = None if params.seed is None else params.seed + index
                lone = Engine(
                    self.model, EngineConfig(64, 4, enable_prefix_cache=False, debug=False)
                )
                lone.submit(prompt, replace(params, seed=seed))
                want = []
                while lone.has_work():
                    want += [e.token for e in lone.step() if isinstance(e, TokenEvent)]
                assert self.outputs[name, index] == want


@pytest.mark.parametrize("seed", range(12))
def test_interruptions_never_corrupt_anything(model, seed, monkeypatch, caplog):
    caplog.set_level(logging.CRITICAL)
    chaos = Chaos(model, seed)
    engine = chaos.engine
    for _ in range(80):
        chaos.now += chaos.rng.random() * 3
        for _ in range(chaos.rng.randint(0, 2)):
            with suppress(InvalidRequestError):  # too long for this tiny pool: a correct refusal
                chaos.act()
        chaos.step(monkeypatch)
    chaos.expected_failure = False
    for _ in range(3000):
        if not engine.has_work():
            break
        for event in engine.step():
            chaos.record(event)
    assert not engine.has_work(), "deadlock"
    chaos.check_outputs()
    chaos.now += 1000  # every session expires
    engine.step()
    stats = engine.stats()
    assert (stats.referenced_blocks, stats.sessions) == (0, 0)
    assert not engine.kv.live and not engine._seqs and not engine._turns
    assert not engine.kv.families and not engine.kv._sealed, "remembered after everything ended"
