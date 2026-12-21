"""Random agent workloads: a starved engine must produce exactly what a roomy one does.

Memory pressure may change *when* work happens (eviction, parking, preemption) but never *what*
comes out. So every operation goes to two engines, one with a tiny block pool and one with plenty,
and their outputs are compared after each round. Both check all cache invariants after every step.
"""

import random
from collections import Counter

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

MAX_SESSION_TOKENS = 28
SEEDS = range(8)
PRESSURE = Counter()  # what the starved engines went through, summed over all seeds


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    torch.set_num_threads(1)
    path = make_tiny_hf_checkpoint(tmp_path_factory.mktemp("fuzz"), 31, num_hidden_layers=2)
    config = load_config(path)
    return QwenModel(load_weights(path, config), config, TorchRefBackend())


class Pair:
    """Sends every operation to both engines and compares the results."""

    def __init__(self, model, tight_blocks, block_size):
        limits = SchedulerConfig(max_batch_tokens=24, max_num_seqs=6, prefill_chunk=8)
        self.engines = [
            Engine(model, EngineConfig(blocks, block_size, limits, watermark=0.0, debug=True))
            for blocks in (tight_blocks, 512)
        ]
        self.names = [{}, {}]  # our session number -> that engine's session id
        self.requests = [{}, {}]  # that engine's request id -> our request number
        self.outputs = [{}, {}]
        self.count = 0

    def number(self):
        self.count += 1
        return self.count

    def submit(self, prompt, params, n):
        key = self.number()
        for engine, requests in zip(self.engines, self.requests, strict=True):
            requests[engine.submit(prompt, params, n)] = key

    def create(self, prompt):
        key = self.number()
        for engine, names in zip(self.engines, self.names, strict=True):
            _, names[key] = engine.create_session(prompt)
        return key

    def generate(self, session, append, params):
        key = self.number()
        for engine, names, requests in zip(self.engines, self.names, self.requests, strict=True):
            requests[engine.generate(names[session], append, params)] = key

    def fork(self, session, at, n):
        keys = [self.number() for _ in range(n)]
        for engine, names in zip(self.engines, self.names, strict=True):
            names.update(zip(keys, engine.fork(names[session], at, n), strict=True))
        return keys

    def each_session(self, method, session, *args):
        return [
            getattr(engine, method)(names[session], *args)
            for engine, names in zip(self.engines, self.names, strict=True)
        ]

    def drain(self):
        for engine, requests, outputs in zip(
            self.engines, self.requests, self.outputs, strict=True
        ):
            for _ in range(3000):
                if not engine.has_work():
                    break
                for event in engine.step():
                    assert not isinstance(event, ErrorEvent), "the engine hit an internal error"
                    if isinstance(event, TokenEvent):
                        key = requests[event.request_id], event.index
                        outputs.setdefault(key, []).append((event.token, event.finish_reason))
            assert not engine.has_work(), "deadlock: work remains after 3000 steps"
        assert self.outputs[0] == self.outputs[1]


def random_params(rng):
    if rng.random() < 0.5:
        return SamplingParams(max_tokens=rng.randint(1, 8))
    return SamplingParams(max_tokens=rng.randint(1, 8), temperature=0.9, seed=rng.randrange(1000))


def random_round(rng, pair, sessions, prefixes):
    """Start several things at once so that they compete for blocks."""
    for _ in range(rng.randint(1, 3)):
        prompt = rng.choice(prefixes) + [rng.randrange(256) for _ in range(rng.randint(0, 4))]
        if rng.random() < 0.5:
            pair.submit(prompt, random_params(rng), rng.randint(1, 4))
        else:
            sessions.append(pair.create(prompt))
            pair.drain()
    for session in rng.sample(sessions, min(len(sessions), 5)):
        length = len(pair.each_session("session_tokens", session)[0])
        action = rng.random()
        if action < 0.5 and length <= MAX_SESSION_TOKENS - 12:
            append = [rng.randrange(256) for _ in range(rng.randint(0, 4))]
            pair.generate(session, append, random_params(rng))
        elif action < 0.75:
            sessions.extend(pair.fork(session, rng.randint(1, length), rng.randint(1, 4)))
        elif action < 0.85:
            pair.each_session("truncate", session, rng.randint(1, length))
        else:
            pair.each_session("delete_session", session)
            sessions.remove(session)


@pytest.mark.parametrize("seed", SEEDS)
def test_pressure_never_changes_output(model, seed):
    rng = random.Random(seed)
    block_size = rng.choice([2, 4])
    pair = Pair(
        model, tight_blocks=(MAX_SESSION_TOKENS + 8) // block_size + 2, block_size=block_size
    )
    prefixes = [[rng.randrange(256) for _ in range(rng.randint(5, 12))] for _ in range(2)]
    sessions = []
    for _ in range(8):
        random_round(rng, pair, sessions, prefixes)
        pair.drain()
        for session in sessions:
            tight, roomy = pair.each_session("session_tokens", session)
            assert tight == roomy
    stats = pair.engines[0].stats()
    PRESSURE.update(
        evictions=stats.evictions,
        parks=stats.parks,
        preemptions=stats.preemptions,
        cow_copies=stats.cow_copies,
    )


def test_the_fuzz_runs_really_caused_pressure(model):
    """Guards the test above: without real pressure it would prove nothing."""
    if not PRESSURE:
        pytest.skip("runs after the fuzz cases in the same process")
    assert min(PRESSURE[k] for k in ("evictions", "parks", "preemptions", "cow_copies")) > 0, (
        PRESSURE
    )
