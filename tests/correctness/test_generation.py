"""Generation remains stable across batching, chunking and preemption."""

from pathlib import Path

import pytest
import torch
from hf_oracle import hf_greedy, load_hf_reference, make_tiny_hf_checkpoint

from forkserve.engine.factory import build_engine
from forkserve.engine.sequence import SamplingParams
from forkserve.engine.types import EngineConfig, TokenEvent
from forkserve.sched.scheduler import SchedulerConfig


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.set_num_threads(1)
    return make_tiny_hf_checkpoint(tmp_path_factory.mktemp("generation"), 47)


def collect(engine):
    results = {}
    while engine.has_work():
        for event in engine.step():
            if isinstance(event, TokenEvent):
                results.setdefault(event.request_id, []).append(event.token)
    return results


@pytest.mark.parametrize("chunk", [1, 7, 64, 512])
def test_chunked_prefill(checkpoint: Path, chunk: int) -> None:
    config = EngineConfig(
        num_blocks=32, block_size=4, debug=True, scheduler=SchedulerConfig(prefill_chunk=chunk)
    )
    engine = build_engine(checkpoint, config)
    prompt = list(range(1, 19))
    rid = engine.submit(prompt, SamplingParams(max_tokens=3))
    assert collect(engine)[rid] == hf_greedy(load_hf_reference(checkpoint), prompt, 3)


def test_concurrent_and_seeded_preemption(checkpoint: Path) -> None:
    engine = build_engine(checkpoint, EngineConfig(num_blocks=64, block_size=4, debug=True))
    prompts = [[i + 1, i + 2, 12, 13, 14] for i in range(12)]
    params = SamplingParams(max_tokens=3, temperature=0.8, seed=91)
    request_ids = [engine.submit(prompt, params) for prompt in prompts]
    concurrent = collect(engine)
    for prompt, rid in zip(prompts, request_ids, strict=True):
        alone = engine.submit(prompt, params)
        assert concurrent[rid] == collect(engine)[alone]
    reference = engine.submit([20, 21, 22, 23, 24], params)
    expected = collect(engine)[reference]
    forced = engine.submit([20, 21, 22, 23, 24], params)
    first = engine.step()
    assert engine.scheduler.running
    engine.scheduler.preempt(engine.scheduler.running[0])
    actual = [e.token for e in first if isinstance(e, TokenEvent)]
    actual.extend(collect(engine)[forced])
    assert actual == expected
